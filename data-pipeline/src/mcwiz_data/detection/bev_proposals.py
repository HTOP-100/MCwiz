"""Write the predictions of a BEV model as proposal JSONL for in-game review.

The Paper plugin and the Fabric mod already stream and draw per-region proposal
files. Exporting model output in that format makes it possible to walk through
a world and look at what the model marks, with the tools built for reviewing
diff proposals.

The model is run exactly as it was trained and scored: non-overlapping tiles,
one Y window per tile height, no clean world. A prediction is a set of X/Z
columns per Y window, so it has to be given a 3D shape before it can be drawn.
Each predicted column is filled with every non-air block it holds inside the
predicted window. Nothing here knows which of those blocks were placed by a
player; the mask shows where the model fired, not what it thinks was built.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from scipy import ndimage

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_features import (
    AIR_BLOCKS,
    BEVFeatureExtractor,
    feature_config_for,
    feature_names_for_version,
    feature_version_of,
)
from mcwiz_data.detection.bev_scanner import REGION_SIZE, assemble_tile, load_region_sections
from mcwiz_data.detection.diff_proposals import DiffProposal, crop_mask
from mcwiz_data.detection.generated_structures import index_world_structures, pieces_by_region, structure_cover_planes
from mcwiz_data.detection.paired_bev import window_starts
from mcwiz_data.detection.seg_model import NORM_BATCH, BEVUNet
from mcwiz_data.detection.train_bev_pairs import normalize_region_name
from mcwiz_data.io.unified import BlockState
from mcwiz_data.io.anvil import overworld_region_dir


# Same bound as `MaskState.MAX_MASK_VOLUME` in the Paper plugin and the mod.
MAX_MASK_VOLUME = 8_388_608


def predict_region_columns(
    model: torch.nn.Module,
    chunks: dict,
    extractor: BEVFeatureExtractor,
    y_starts: list[int],
    tile_shape: tuple[int, int, int],
    air_id: int,
    device: str,
    batch_size: int = 64,
    structure_cover: np.ndarray | None = None,
    overlap: bool = False,
    overlap_gate: float = 0.1,
) -> np.ndarray:
    """Built-area probability of one region, one `(512, 512)` plane per Y window.

    Tiles without a single non-air block are left at 0: the training set never
    contained such a tile, so the model has no meaningful output for them.

    `structure_cover` is `(windows, 512, 512)` bool, the boxes of generated
    structure pieces. A model trained with the structure channel takes it as
    its last input channel.

    `overlap` predicts the region three more times, on tile grids shifted by
    half a tile in X, in Z, and in both, and gives every column the answer of
    the tile in which it lies farthest from the tile edge: at least a quarter
    of a tile, where without it the outermost row of every tile is answered
    with nothing known beyond it. The tiles keep the size the model was trained
    on. The model marks untouched columns 1.7 times as often in that outermost
    row as its share of the tile area, and 0.8 times in the inner half. The
    columns within a quarter of a tile of the region border keep the answer of
    the unshifted grid along that axis, since the tile that would centre them
    reaches into the next region.

    A shifted tile is only predicted where the unshifted grid gave one of the
    columns it answers at least `overlap_gate`; elsewhere the unshifted answer
    stands. Most of a world is empty, so with the gate the three extra grids
    cost about a tenth of a pass more instead of two and a half passes. What
    the gate gives up is a column that the unshifted grid puts under the gate
    and the centred tile would have put over the threshold, so keep the gate
    well under the threshold in use. 0 predicts every shifted tile.
    """
    tile_x, tile_y, tile_z = tile_shape
    probs = np.zeros((len(y_starts), REGION_SIZE, REGION_SIZE), dtype=np.float32)
    slab_shape = (REGION_SIZE, tile_y, REGION_SIZE)
    offsets = [(0, 0)]
    if overlap:
        offsets += [(tile_x // 2, 0), (0, tile_z // 2), (tile_x // 2, tile_z // 2)]
    shift_x = _centring_shift(tile_x) if overlap else np.zeros(REGION_SIZE, dtype=np.int64)
    shift_z = _centring_shift(tile_z) if overlap else np.zeros(REGION_SIZE, dtype=np.int64)

    for window_index, y_start in enumerate(y_starts):
        slab = assemble_tile(chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        if not np.any(slab != air_id):
            continue
        for offset_x, offset_z in offsets:
            shifted = (offset_x, offset_z) != (0, 0)
            # The columns a shifted grid answers are those it centres better than every other grid.
            # The unshifted grid answers all of them first, for the gate and for where no shifted tile is run.
            wanted = (shift_x == offset_x)[:, None] & (shift_z == offset_z)[None, :] if shifted else np.ones(
                (REGION_SIZE, REGION_SIZE), dtype=bool)
            pending: list[tuple[int, int, np.ndarray]] = []

            def flush() -> None:
                if not pending:
                    return
                batch = torch.from_numpy(np.stack([features for _, _, features in pending])).to(device)
                with torch.no_grad():
                    out = torch.sigmoid(model(batch)).squeeze(1).cpu().numpy()
                for (local_x, local_z, _), plane in zip(pending, out):
                    tile = np.s_[local_x:local_x + tile_x, local_z:local_z + tile_z]
                    probs[window_index][tile] = np.where(wanted[tile], plane, probs[window_index][tile])
                pending.clear()

            for local_x in range(offset_x, REGION_SIZE - tile_x + 1, tile_x):
                for local_z in range(offset_z, REGION_SIZE - tile_z + 1, tile_z):
                    tile = np.s_[local_x:local_x + tile_x, local_z:local_z + tile_z]
                    if shifted and overlap_gate > 0 and not np.any(probs[window_index][tile][wanted[tile]] >= overlap_gate):
                        continue
                    volume = slab[local_x:local_x + tile_x, :, local_z:local_z + tile_z]
                    if not np.any(volume != air_id):
                        continue
                    features = extractor.extract(volume, y_offset=y_start)
                    if structure_cover is not None:
                        cover = structure_cover[window_index, local_x:local_x + tile_x, local_z:local_z + tile_z]
                        features = np.concatenate([features, cover.astype(np.float32)[None]], axis=0)
                    pending.append((local_x, local_z, features))
                    if len(pending) >= batch_size:
                        flush()
            flush()
    return probs


def _centring_shift(tile: int) -> np.ndarray:
    """For every position along one side of a region: the grid offset, 0 or half a tile, that centres it better.

    A position in the inner half of its tile stays with the unshifted grid. One
    in an outer quarter goes to the grid shifted by half a tile, in which it
    lies in the inner half, unless that grid has no tile there, which is the
    case within half a tile of the region border.
    """
    position = np.arange(REGION_SIZE)
    within = position % tile
    outer = (within < tile // 4) | (within >= tile - tile // 4)
    covered = (position >= tile // 2) & (position < REGION_SIZE - tile // 2)
    return np.where(outer & covered, tile // 2, 0)


def non_air_lookup(palette: BlockPalette) -> np.ndarray:
    """Boolean table indexed by palette id: True for every block that is not air."""
    size = max(palette.id_to_block, default=0) + 1
    table = np.ones(size, dtype=bool)
    for block_id, raw in palette.id_to_block.items():
        name = str(raw).split("[", 1)[0].removeprefix("minecraft:")
        table[int(block_id)] = name not in AIR_BLOCKS
    return table


def proposals_from_predictions(
    predicted: np.ndarray,
    non_air: np.ndarray,
    scores: np.ndarray,
    region: tuple[int, int],
    y_starts: list[int],
    tile_y: int,
    id_prefix: str,
    min_area: int = 16,
    max_component_x: int = 128,
    max_component_z: int = 128,
    extra_stats: dict | None = None,
) -> tuple[list[DiffProposal], dict]:
    """Turn predicted columns of one region into proposals.

    Args:
        predicted: `(windows, 512, 512)` bool, predicted columns per Y window.
        non_air: `(512, height, 512)` bool in `(X, Y, Z)` order, where `height`
            covers the windows from `y_starts[0]` upwards.
        scores: `(windows, 512, 512)` probabilities, only used for the stats.

    A component is a 4-connected group of columns predicted in any window. It
    is cut into pieces of at most `max_component_x` by `max_component_z`
    columns so that a mask stays within what the plugin can send.
    """
    y_base = y_starts[0]
    footprint = predicted.any(axis=0)
    labeled, count = ndimage.label(footprint)
    stats = {
        "predicted_columns": int(footprint.sum()),
        "components": int(count),
        "dropped_small_components": 0,
        "dropped_small_columns": 0,
        "columns_without_blocks": 0,
        "proposals": 0,
        "proposal_columns": 0,
        "proposal_voxels": 0,
    }
    proposals: list[DiffProposal] = []
    if count == 0:
        return proposals, stats

    # Voxels a prediction stands for: the non-air blocks of a predicted column
    # inside the predicted window.
    voxels = np.zeros(non_air.shape, dtype=bool)
    for window_index, y_start in enumerate(y_starts):
        y0 = y_start - y_base
        voxels[:, y0:y0 + tile_y, :] |= non_air[:, y0:y0 + tile_y, :] & predicted[window_index][:, None, :]
    stats["columns_without_blocks"] = int((footprint & ~voxels.any(axis=1)).sum())

    world_x0 = region[0] * REGION_SIZE
    world_z0 = region[1] * REGION_SIZE
    slices = ndimage.find_objects(labeled)
    kept = 0
    for label_id, bounds in enumerate(slices, start=1):
        if bounds is None:
            continue
        xs, zs = bounds
        component = labeled[xs, zs] == label_id
        area = int(component.sum())
        if area < min_area:
            stats["dropped_small_components"] += 1
            stats["dropped_small_columns"] += area
            continue

        parts = []
        for part_x in range(xs.start, xs.stop, max_component_x):
            for part_z in range(zs.start, zs.stop, max_component_z):
                px = slice(part_x, min(part_x + max_component_x, xs.stop))
                pz = slice(part_z, min(part_z + max_component_z, zs.stop))
                part_columns = labeled[px, pz] == label_id
                if part_columns.any():
                    parts.append((px, pz, part_columns))

        parent_id = f"{id_prefix}-r{region[0]}.{region[1]}-c{kept:04d}"
        kept += 1
        for part_index, (px, pz, part_columns) in enumerate(parts):
            cropped, (off_x, off_y, off_z) = crop_mask(voxels[px, :, pz] & part_columns[:, None, :])
            if cropped is None:
                continue
            if cropped.size > MAX_MASK_VOLUME:
                raise ValueError(
                    f"Mask of {cropped.shape} exceeds the plugin limit of {MAX_MASK_VOLUME} voxels; "
                    "lower max_component_x / max_component_z"
                )
            origin = (world_x0 + px.start + off_x, y_base + off_y, world_z0 + pz.start + off_z)
            part_predicted = predicted[:, px, pz] & part_columns[None, :, :]
            part_scores = scores[:, px, pz][part_predicted]
            proposals.append(DiffProposal(
                id=parent_id if len(parts) == 1 else f"{parent_id}-p{part_index}",
                parent_id=None if len(parts) == 1 else parent_id,
                origin=origin,
                shape=cropped.shape,
                mask=cropped,
                stats={
                    "component_layer": "object",
                    "source": "bev_model",
                    "predicted_columns": int(part_columns.sum()),
                    "component_columns": area,
                    "mean_score": round(float(part_scores.mean()), 3),
                    "max_score": round(float(part_scores.max()), 3),
                    "y_windows": [
                        y_starts[i] for i in range(len(y_starts)) if part_predicted[i].any()
                    ],
                    "world_bounds": {
                        "min": list(origin),
                        "max": [origin[i] + cropped.shape[i] - 1 for i in range(3)],
                    },
                    "region": [region[0], region[1]],
                    **(extra_stats or {}),
                },
                category_hint="unknown_modified",
            ))
            stats["proposal_columns"] += int(cropped.any(axis=1).sum())
            stats["proposal_voxels"] += int(cropped.sum())
    stats["proposals"] = len(proposals)
    return proposals, stats


_WORKER: dict = {}


def load_target_world_model(model_dir: str | Path, device: str = "auto") -> tuple[BEVUNet, dict, str]:
    """Load a BEV model that needs nothing but the world it is run on.

    Returns the model in eval mode, its config, and the device it sits on. The
    config says how to build its input: `feature_version` for the block-group
    rules and `structure_channel` for the extra channel of structure boxes.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    in_channels = int(config.get("in_channels", len(config.get("feature_names", []))))
    expected = len(feature_names_for_version(feature_version_of(config))) + (1 if config.get("structure_channel") else 0)
    if in_channels != expected:
        raise ValueError(
            f"Only target-world models can be run without a clean world: {expected} input channels expected "
            f"for this config, but it declares {in_channels}"
        )
    model = BEVUNet(
        in_channels=in_channels,
        base_channels=int(config.get("base_channels", 32)),
        norm=config.get("norm", NORM_BATCH),
    )
    model.load_state_dict(torch.load(model_dir / "bev_unet.pt", map_location=device))
    model.to(device).eval()
    return model, config, device


def _load_worker(model_dir: str, palette_path: str, device: str) -> None:
    """Load the model and the palette once per process."""
    model, config, device = load_target_world_model(model_dir, device)
    palette = BlockPalette.load(palette_path)
    _WORKER.clear()
    _WORKER.update({
        "model": model,
        "config": config,
        "device": device,
        "palette": palette,
        "air_id": palette.get_or_add(BlockState("minecraft:air")),
    })


def _export_region(task: dict) -> tuple[str, dict]:
    """Scan one region and write its proposal file. Runs in a worker process."""
    model, device = _WORKER["model"], _WORKER["device"]
    palette, air_id = _WORKER["palette"], _WORKER["air_id"]
    region_path = Path(task["region_path"])
    out_path = Path(task["out_path"])
    region = tuple(task["region"])
    y_starts = list(task["y_starts"])
    tile_shape = tuple(task["tile_shape"])
    tile_y = tile_shape[1]

    chunks = load_region_sections(region_path, palette)
    # Loading can grow the palette, so the extractor is built afterwards.
    extractor = BEVFeatureExtractor.from_palette(palette, config=feature_config_for(_WORKER["config"]))
    structure_cover = None
    if _WORKER["config"].get("structure_channel"):
        structure_cover = structure_cover_planes(task["pieces"], region, y_starts, tile_y)[0] > 0
    scores = predict_region_columns(
        model, chunks, extractor, y_starts, tile_shape, air_id, device, structure_cover=structure_cover,
        overlap=task.get("overlap", False), overlap_gate=task.get("overlap_gate", 0.1),
    )
    predicted = scores >= task["threshold"]

    height = y_starts[-1] + tile_y - y_starts[0]
    non_air = np.zeros((REGION_SIZE, height, REGION_SIZE), dtype=bool)
    if predicted.any():
        lookup = non_air_lookup(palette)
        for window_index, y_start in enumerate(y_starts):
            if not predicted[window_index].any():
                continue
            slab = assemble_tile(chunks, 0, y_start, 0, (REGION_SIZE, tile_y, REGION_SIZE), air_id=air_id)
            y0 = y_start - y_starts[0]
            non_air[:, y0:y0 + tile_y, :] = lookup[slab]
    del chunks
    proposals, stats = proposals_from_predictions(
        predicted,
        non_air,
        scores,
        region,
        y_starts,
        tile_y,
        id_prefix=task["id_prefix"],
        min_area=task["min_area"],
        max_component_x=task["max_component_x"],
        max_component_z=task["max_component_z"],
        extra_stats={"model": task["model_name"], "threshold": task["threshold"], "held_out": task["held_out"]},
    )
    stats["held_out"] = bool(task["held_out"])

    # Every scanned region gets a file, also an empty one, so a missing file
    # means "not scanned" and never "nothing found".
    tags = ["bev_model"] if task["held_out"] else ["bev_model", "train_region"]
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with open(tmp_path, "w") as handle:
        for proposal in proposals:
            entry = proposal.to_json()
            entry["tags"] = tags
            handle.write(json.dumps(entry, separators=(",", ":")) + "\n")
    tmp_path.replace(out_path)
    return task["region_key"], stats


_TOTAL_KEYS = (
    "predicted_columns", "components", "dropped_small_components", "dropped_small_columns",
    "columns_without_blocks", "proposals", "proposal_columns", "proposal_voxels",
)


def export_bev_proposals(
    world_dir: str | Path,
    model_dir: str | Path,
    palette_path: str | Path,
    output_dir: str | Path,
    regions: Iterable[str] | None = None,
    held_out_only: bool = False,
    threshold: float = 0.5,
    min_area: int = 16,
    max_component_x: int = 128,
    max_component_z: int = 128,
    y_min: int = -64,
    y_max: int = 320,
    id_prefix: str | None = None,
    device: str = "auto",
    resume: bool = False,
    workers: int = 1,
    structures: list[dict] | None = None,
    overlap: bool = False,
    overlap_gate: float = 0.1,
) -> dict:
    """Run a BEV model over a world and write one proposal JSONL file per region.

    `overlap` predicts on four shifted tile grids and keeps for every column
    the answer of the tile that centres it best, see `predict_region_columns`:
    fewer false blobs along tile edges for four times the work.

    Regions the model trained on are exported too unless `held_out_only` is
    set. Their proposals carry the tag `train_region` and `"held_out": false`
    in `stats`; what the model marks there says little about how it behaves on
    terrain it has not seen.

    `workers` processes each load the model, so on a GPU every worker takes its
    own share of memory.

    A model trained with the structure channel needs the structure starts of
    the world; `structures` defaults to reading them from the world now.
    """
    world_dir = Path(world_dir)
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((model_dir / "config.json").read_text())
    tile_shape = tuple(int(v) for v in config.get("tile_shape", [64, 64, 64]))
    tile_x, tile_y, tile_z = tile_shape
    if REGION_SIZE % tile_x or REGION_SIZE % tile_z:
        raise ValueError(f"Tile shape {tile_shape} does not divide a region")
    y_starts = window_starts(y_min, y_max, tile_y, tile_y)
    if any(b - a != tile_y for a, b in zip(y_starts, y_starts[1:])):
        raise ValueError(f"Y range {y_min}..{y_max} is not a whole number of {tile_y}-block windows")

    region_pieces: dict = {}
    if config.get("structure_channel"):
        if structures is None:
            structures = index_world_structures(world_dir, workers=max(workers, 1))
        region_pieces = pieces_by_region(structures)

    held_out = {normalize_region_name(name) for name in config.get("val_regions") or []}
    if id_prefix is None:
        id_prefix = f"bev-{model_dir.name}"

    region_files = sorted((overworld_region_dir(world_dir)).glob("r.*.*.mca"))
    if regions is not None:
        wanted = {normalize_region_name(name) for name in regions}
        region_files = [path for path in region_files if normalize_region_name(path.name) in wanted]
    if held_out_only:
        region_files = [path for path in region_files if normalize_region_name(path.name) in held_out]
    if not region_files:
        raise ValueError(f"No matching region files under {world_dir / 'region'}")

    summary_path = output_dir / "bev_export.json"
    per_region: dict[str, dict] = {}
    if resume and summary_path.exists():
        per_region = dict(json.loads(summary_path.read_text()).get("per_region") or {})

    tasks = []
    resumed = 0
    for region_path in region_files:
        parts = region_path.stem.split(".")
        region = (int(parts[1]), int(parts[2]))
        region_key = normalize_region_name(region_path.name)
        out_path = output_dir / f"r.{region[0]}.{region[1]}.jsonl"
        if resume and region_key in per_region and out_path.exists():
            resumed += 1
            continue
        tasks.append({
            "region_path": str(region_path),
            "out_path": str(out_path),
            "region": region,
            "region_key": region_key,
            "held_out": region_key in held_out,
            "y_starts": y_starts,
            "tile_shape": tile_shape,
            "threshold": threshold,
            "min_area": min_area,
            "max_component_x": max_component_x,
            "max_component_z": max_component_z,
            "id_prefix": id_prefix,
            "model_name": model_dir.name,
            "pieces": region_pieces.get(region, []),
            "overlap": bool(overlap),
            "overlap_gate": float(overlap_gate),
        })
    wanted_keys = {normalize_region_name(path.name) for path in region_files}

    def build_summary() -> dict:
        done = {key: stats for key, stats in per_region.items() if key in wanted_keys}
        summary = {
            "format": "mcwiz_bev_proposal_export_v1",
            "model_dir": str(model_dir),
            "model": model_dir.name,
            "world_dir": str(world_dir),
            "threshold": threshold,
            "overlap": bool(overlap),
            "overlap_gate": float(overlap_gate) if overlap else None,
            "min_area": min_area,
            "max_component_x": max_component_x,
            "max_component_z": max_component_z,
            "tile_shape": list(tile_shape),
            "y_starts": y_starts,
            "id_prefix": id_prefix,
            "voxel_fill": "non_air_blocks_of_predicted_columns_in_predicted_windows",
            "regions": len(done),
            "held_out_regions": sum(1 for stats in done.values() if stats.get("held_out")),
            "regions_with_proposals": sum(1 for stats in done.values() if stats["proposals"] > 0),
            "resumed_regions": resumed,
        }
        for key in _TOTAL_KEYS:
            summary[key] = sum(int(stats[key]) for stats in done.values())
        # Keep the entries of regions outside this run, so a partial rerun does not forget them.
        summary["per_region"] = dict(sorted(per_region.items()))
        return summary

    print(
        f"Exporting BEV proposals for {len(tasks)} regions to {output_dir}"
        + (f" ({resumed} already done)" if resumed else ""),
        flush=True,
    )
    start_time = time.perf_counter()

    def record(done_count: int, region_key: str, stats: dict) -> None:
        per_region[region_key] = stats
        elapsed = time.perf_counter() - start_time
        print(
            f"  [{done_count}/{len(tasks)}] {region_key}{' (held out)' if stats['held_out'] else ''}: "
            f"{stats['proposals']} proposals, {stats['predicted_columns']} columns ({elapsed:.0f}s)",
            flush=True,
        )
        if done_count % 10 == 0:
            summary_path.write_text(json.dumps(build_summary(), indent=2))

    if workers <= 1 or len(tasks) <= 1:
        _load_worker(str(model_dir), str(palette_path), device)
        for index, task in enumerate(tasks, start=1):
            record(index, *_export_region(task))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            initializer=_load_worker,
            initargs=(str(model_dir), str(palette_path), device),
        ) as pool:
            futures = [pool.submit(_export_region, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), start=1):
                record(index, *future.result())

    summary = build_summary()
    summary_path.write_text(json.dumps(summary, indent=2))
    summary["output_dir"] = str(output_dir)
    print(
        f"Wrote {summary['proposals']} proposals covering {summary['proposal_columns']} columns "
        f"in {summary['regions_with_proposals']} of {summary['regions']} regions",
        flush=True,
    )
    return summary
