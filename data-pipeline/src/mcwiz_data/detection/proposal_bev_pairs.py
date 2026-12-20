"""Weakly labelled BEV pair dataset built from unreviewed diff proposals.

`build-reviewed-bev-pairs` needs human review records. This builder skips the
review step so a first BEV model can be trained straight from the output of
`componentize-raw-mask-cache`:

- positive columns: covered by a contextual diff proposal, and within
  `quiet_radius` columns of a change a player could have made;
- negative columns: identical in the clean and the target world;
- ignored columns: changed, but not positive (filtered generation noise,
  sub-threshold edits, removal-only edits). They get no loss.

The second condition for a positive column exists because the proposal filters
keep generation noise that lies next to a build block, and a generated mineshaft
or ancient city is full of build blocks. Without it the moss and clay of a lush
cave around a mineshaft, and the sculk of an ancient city, are labelled as built.

The output uses the same NPZ keys as the reviewed builder, so `train-bev-pairs`
consumes it unchanged. Three more masks are written per tile, each of which the
trainer can switch on by itself:

- `hard_negative_mask`: columns where an earlier model fired although nothing a
  player could have done differs from the clean world, read from the directory
  `filter-generated-structures --removed-dir` wrote. Tiles holding enough of
  them are added to the dataset with the kind `hard_negative`.
- `significant_mask`: columns holding a change that is not natural noise. A
  changed column outside it differs only in grass, leaves, ore blobs and the
  like, and can be trained as a negative instead of being ignored.
- `structure_mask`: columns inside the box of a generated structure piece, an
  input channel that needs no clean world.
"""

from __future__ import annotations

import base64
import json
import math
import time
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_features import (
    CURRENT_FEATURE_VERSION,
    FEATURE_VERSIONS,
    KIND_FEATURE_VERSION,
    BEVFeatureConfig,
    BEVFeatureExtractor,
    feature_names_for_version,
)
from mcwiz_data.detection.bev_scanner import REGION_SIZE, assemble_tile, load_region_sections
from mcwiz_data.detection.paired_bev import (
    TARGET_FEATURE_MODE,
    build_feature_tensor,
    feature_names_for_mode,
    validate_feature_mode,
    window_starts,
)
from mcwiz_data.detection.pregen_plan import read_present_local_chunks, tile_has_missing_clean_coverage
from mcwiz_data.io.unified import BlockState
from mcwiz_data.io.anvil import overworld_region_dir


LANDSCAPE_LAYER = "landscape"
SAMPLE_KIND_POSITIVE = "positive"
SAMPLE_KIND_BACKGROUND = "background"
SAMPLE_KIND_HARD_NEGATIVE = "hard_negative"
STRUCTURE_FEATURE_NAME = "generated_structure_cover"


def decode_mask_bits_fast(encoded: str, shape: tuple[int, int, int]) -> np.ndarray:
    """Vectorized equivalent of `diff_proposals.decode_mask_bits`.

    Bit `i` (LSB first within each byte) is voxel `i` of a
    `(width, height, length)` array flattened in C order, i.e.
    `((x * height) + y) * length + z`. That is what the Python encoder writes,
    regardless of the `mask_bit_order` string stored next to it.
    """
    total = int(np.prod(shape))
    raw = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder="little")
    if bits.size < total:
        bits = np.concatenate([bits, np.zeros(total - bits.size, dtype=np.uint8)])
    return bits[:total].astype(bool).reshape(shape)


def proposal_region_path(proposals_dir: str | Path, region: tuple[int, int]) -> Path:
    return Path(proposals_dir) / f"r.{region[0]}.{region[1]}.jsonl"


def list_proposal_regions(proposals_dir: str | Path) -> list[tuple[int, int]]:
    """Regions that have a proposal file, i.e. regions the componentizer processed."""
    regions = []
    for path in sorted(Path(proposals_dir).glob("r.*.*.jsonl")):
        parts = path.stem.split(".")
        try:
            regions.append((int(parts[1]), int(parts[2])))
        except (IndexError, ValueError):
            continue
    return regions


def iter_proposal_entries(path: str | Path) -> Iterator[dict]:
    path = Path(path)
    if not path.exists():
        return
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict):
                yield entry


def rasterize_region_proposal_columns(
    proposals_dir: str | Path,
    region: tuple[int, int],
    y_starts: list[int],
    tile_y: int,
    include_landscape: bool = False,
    min_proposal_voxels: int = 0,
) -> tuple[np.ndarray, dict]:
    """Positive column masks of one region, one `(512, 512)` plane per Y window."""
    sizes, stats = rasterize_region_proposal_sizes(
        proposals_dir,
        region,
        y_starts,
        tile_y,
        include_landscape=include_landscape,
        min_proposal_voxels=min_proposal_voxels,
    )
    return sizes > 0, stats


def rasterize_region_proposal_sizes(
    proposals_dir: str | Path,
    region: tuple[int, int],
    y_starts: list[int],
    tile_y: int,
    include_landscape: bool = False,
    min_proposal_voxels: int = 0,
) -> tuple[np.ndarray, dict]:
    """Per-column proposal size of one region, one `(512, 512)` plane per Y window.

    Each column holds the voxel count of the largest proposal that covers it in
    that window, and 0 where no proposal does. The count is the size of the
    whole proposal, not of the part inside the window or the region, so a small
    piece of a large build keeps the size of the build.

    A stitched proposal is stored only in the file of the region that owns it,
    so the 8 neighbouring files are read too and clipped to this region.
    """
    proposals_dir = Path(proposals_dir)
    region_x0 = region[0] * REGION_SIZE
    region_z0 = region[1] * REGION_SIZE
    sizes = np.zeros((len(y_starts), REGION_SIZE, REGION_SIZE), dtype=np.uint32)
    stats = {"proposals": 0, "proposal_voxels": 0, "skipped_landscape": 0, "skipped_small": 0}

    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            owner = (region[0] + dx, region[1] + dz)
            for entry in iter_proposal_entries(proposal_region_path(proposals_dir, owner)):
                origin = entry.get("origin") or {}
                dims = entry.get("dimensions") or {}
                try:
                    ox, oy, oz = int(origin["x"]), int(origin["y"]), int(origin["z"])
                    width, height, length = int(dims["width"]), int(dims["height"]), int(dims["length"])
                except (KeyError, TypeError, ValueError):
                    continue

                x0 = max(ox, region_x0)
                x1 = min(ox + width, region_x0 + REGION_SIZE)
                z0 = max(oz, region_z0)
                z1 = min(oz + length, region_z0 + REGION_SIZE)
                if x0 >= x1 or z0 >= z1:
                    continue

                layer = str((entry.get("stats") or {}).get("component_layer", "object"))
                if layer == LANDSCAPE_LAYER and not include_landscape:
                    stats["skipped_landscape"] += 1
                    continue
                declared = entry.get("included_blocks")
                if declared is not None and int(declared) < min_proposal_voxels:
                    stats["skipped_small"] += 1
                    continue

                mask = decode_mask_bits_fast(str(entry["mask_bits_base64"]), (width, height, length))
                voxels = int(declared) if declared is not None else int(mask.sum())
                if voxels < min_proposal_voxels:
                    stats["skipped_small"] += 1
                    continue
                clipped = mask[x0 - ox:x1 - ox, :, z0 - oz:z1 - oz]
                touched = False
                for window_index, y_start in enumerate(y_starts):
                    y0 = max(oy, y_start)
                    y1 = min(oy + height, y_start + tile_y)
                    if y0 >= y1:
                        continue
                    window_columns = clipped[:, y0 - oy:y1 - oy, :].any(axis=1)
                    if not window_columns.any():
                        continue
                    plane = sizes[
                        window_index,
                        x0 - region_x0:x1 - region_x0,
                        z0 - region_z0:z1 - region_z0,
                    ]
                    np.maximum(plane, np.where(window_columns, max(voxels, 1), 0).astype(np.uint32), out=plane)
                    touched = True
                if touched:
                    stats["proposals"] += 1
                    stats["proposal_voxels"] += int(clipped.sum())
    return sizes, stats


def build_proposal_bev_pair_dataset(
    clean_world_dir: str | Path,
    target_world_dir: str | Path,
    proposals_dir: str | Path,
    output_dir: str | Path,
    palette_path: str | Path,
    tile_shape: tuple[int, int, int] = (64, 64, 64),
    x_stride: int = 64,
    z_stride: int = 64,
    y_stride: int = 64,
    y_min: int = -64,
    y_max: int = 320,
    regions: Iterable[tuple[int, int]] | None = None,
    max_regions: int | None = None,
    max_samples: int | None = None,
    min_positive_columns: int = 4,
    negative_ratio: float = 1.0,
    min_background_per_region: int = 2,
    max_changed_column_ratio: float = 0.85,
    include_landscape: bool = False,
    min_proposal_voxels: int = 0,
    seed: int = 42,
    feature_mode: str = TARGET_FEATURE_MODE,
    require_clean_coverage: bool = True,
    structures: list[dict] | None = None,
    hard_negatives_dir: str | Path | None = None,
    min_hard_negative_columns: int = 8,
    quiet_radius: int = 4,
    workers: int = 1,
    feature_version: int = CURRENT_FEATURE_VERSION,
) -> dict:
    """Build BEV samples whose labels come from unreviewed diff proposals.

    Only regions with a proposal file are used: a region the componentizer never
    processed has no positives, so it could teach nothing but background.

    `structures` is the structure index of the target world (`index-structures`);
    without it `structure_mask` is all zero. `hard_negatives_dir` holds proposal
    files of confirmed false positives; a tile that is neither positive nor
    drawn as background becomes a `hard_negative` sample when it holds at least
    `min_hard_negative_columns` of their columns.

    A proposal column farther than `quiet_radius` columns from every change a
    player could have made is not positive; see `generated_structures.quiet_columns`.
    A negative radius keeps every proposal column.

    Regions are independent, so `workers` processes can build them side by side.
    The background tiles of a region are drawn from a generator seeded by `seed`
    and the region, so the result does not depend on the number of workers.
    """
    # Imported here: generated_structures imports this module.
    from mcwiz_data.detection.generated_structures import EXCHANGE_STRUCTURE_KINDS, SIGNIFICANCE_RULES, pieces_by_region

    clean_world_dir = Path(clean_world_dir)
    target_world_dir = Path(target_world_dir)
    proposals_dir = Path(proposals_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Arrays packed from an earlier build of this directory describe other samples.
    (output_dir / "packed" / "packed.json").unlink(missing_ok=True)
    feature_mode = validate_feature_mode(feature_mode)
    if feature_version not in FEATURE_VERSIONS:
        raise ValueError(f"Unknown feature_version {feature_version!r}; expected one of {FEATURE_VERSIONS}")
    if feature_version >= KIND_FEATURE_VERSION and feature_mode != TARGET_FEATURE_MODE:
        raise ValueError("feature version 3 is only available with feature_mode='target'")
    feature_names = (
        feature_names_for_version(feature_version) if feature_mode == TARGET_FEATURE_MODE
        else feature_names_for_mode(feature_mode)
    )
    if hard_negatives_dir is not None:
        hard_negatives_dir = Path(hard_negatives_dir)
        if not hard_negatives_dir.is_dir():
            raise ValueError(f"hard_negatives_dir {hard_negatives_dir} is not a directory")

    clean_region_dir = overworld_region_dir(clean_world_dir)
    target_region_dir = overworld_region_dir(target_world_dir)
    proposal_regions = list_proposal_regions(proposals_dir)
    if regions is not None:
        wanted = set(regions)
        proposal_regions = [region for region in proposal_regions if region in wanted]
    usable_regions = [
        region for region in proposal_regions
        if (clean_region_dir / f"r.{region[0]}.{region[1]}.mca").exists()
        and (target_region_dir / f"r.{region[0]}.{region[1]}.mca").exists()
    ]
    skipped_missing_worlds = len(proposal_regions) - len(usable_regions)
    if max_regions is not None:
        usable_regions = usable_regions[:max_regions]
    if not usable_regions:
        raise ValueError(f"No proposal regions with both clean and target region files under {proposals_dir}")

    tile_y = tile_shape[1]
    y_starts = window_starts(y_min, y_max, tile_y, y_stride)
    region_pieces = pieces_by_region(structures) if structures else {}
    tasks = [{
        "region": region,
        "clean_region_path": str(clean_region_dir / f"r.{region[0]}.{region[1]}.mca"),
        "target_region_path": str(target_region_dir / f"r.{region[0]}.{region[1]}.mca"),
        "proposals_dir": str(proposals_dir),
        "hard_negatives_dir": str(hard_negatives_dir) if hard_negatives_dir is not None else None,
        "pieces": region_pieces.get(region, []),
        "output_dir": str(output_dir),
        "tile_shape": tuple(tile_shape),
        "x_stride": x_stride,
        "z_stride": z_stride,
        "y_starts": y_starts,
        "min_positive_columns": min_positive_columns,
        "negative_ratio": negative_ratio,
        "min_background_per_region": min_background_per_region,
        "max_changed_column_ratio": max_changed_column_ratio,
        "min_hard_negative_columns": min_hard_negative_columns,
        "quiet_radius": quiet_radius,
        "include_landscape": include_landscape,
        "min_proposal_voxels": min_proposal_voxels,
        "seed": seed,
        "feature_mode": feature_mode,
        "feature_version": feature_version,
        "require_clean_coverage": require_clean_coverage,
        "max_samples": None,
    } for region in usable_regions]

    print(f"Building proposal BEV dataset from {len(usable_regions)} regions", flush=True)
    start_time = time.perf_counter()
    results: dict[tuple[int, int], dict] = {}
    written = 0

    def record(done: int, result: dict) -> None:
        nonlocal written
        results[tuple(result["region"])] = result
        written += len(result["manifest"])
        print(
            f"  [{done}/{len(tasks)}] r.{result['region'][0]}.{result['region'][1]}: "
            f"{result['totals']['proposals']} proposals, {len(result['manifest'])} samples "
            f"({written} total, {time.perf_counter() - start_time:.0f}s)",
            flush=True,
        )

    # A sample limit makes each region depend on the ones before it, so it is filled in order.
    if workers <= 1 or len(tasks) <= 1 or max_samples is not None:
        _load_worker(str(palette_path))
        for index, task in enumerate(tasks, start=1):
            if max_samples is not None:
                if written >= max_samples:
                    break
                task["max_samples"] = max_samples - written
            record(index, _build_region_samples(task))
        palette = _WORKER["palette"]
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)), initializer=_load_worker, initargs=(str(palette_path),),
        ) as pool:
            futures = [pool.submit(_build_region_samples, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), start=1):
                record(index, future.result())
        # Each worker extended its own copy of the palette; the samples hold features, not block
        # ids, so only the base palette is kept next to them.
        palette = BlockPalette.load(palette_path)

    manifest: list[dict] = []
    totals: dict[str, int] = {}
    for region in usable_regions:
        result = results.get(region)
        if result is None:
            continue
        manifest.extend(result["manifest"])
        for key, value in result["totals"].items():
            totals[key] = totals.get(key, 0) + int(value)

    # Proposal voxels are target blocks that differ from the clean world, so a
    # positive column that is unchanged means the masks are misaligned.
    positive_unchanged_ratio = (
        totals["positive_unchanged_columns"] / totals["positive_columns"] if totals["positive_columns"] else 0.0
    )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output_dir / "config.json").write_text(json.dumps({
        "feature_mode": feature_mode,
        "feature_version": feature_version,
        "feature_names": feature_names,
        "in_channels": len(feature_names),
        # Version 3 samples hold the sixteen channels as `features` and the blocks per kind as `kind_counts`.
        "kind_counts": feature_version >= KIND_FEATURE_VERSION,
        "tile_shape": list(tile_shape),
        "x_stride": x_stride,
        "z_stride": z_stride,
        "y_stride": y_stride,
        "y_min": y_min,
        "y_max": y_max,
        "source": "weak_proposal_pairs",
        "proposals_dir": str(proposals_dir),
        "clean_world_dir": str(clean_world_dir),
        "target_world_dir": str(target_world_dir),
        "loss_mask": True,
        "proposal_voxels": True,
        "significant_mask": True,
        "structure_mask": bool(structures),
        "structure_feature_name": STRUCTURE_FEATURE_NAME,
        "structure_starts": len(structures) if structures else 0,
        # Kinds whose own materials changing places inside a piece box count as no change.
        "structure_exchange_kinds": list(EXCHANGE_STRUCTURE_KINDS) if structures else [],
        "significance_rules": SIGNIFICANCE_RULES,
        "hard_negatives_dir": str(hard_negatives_dir) if hard_negatives_dir is not None else None,
        "min_hard_negative_columns": min_hard_negative_columns,
        "quiet_radius": quiet_radius,
        "min_positive_columns": min_positive_columns,
        "negative_ratio": negative_ratio,
        "min_background_per_region": min_background_per_region,
        "max_changed_column_ratio": max_changed_column_ratio,
        "include_landscape": include_landscape,
        "min_proposal_voxels": min_proposal_voxels,
        "seed": seed,
        "require_clean_coverage": require_clean_coverage,
        "regions": [f"r.{rx}.{rz}" for rx, rz in usable_regions],
        "positive_unchanged_ratio": positive_unchanged_ratio,
        **totals,
    }, indent=2))
    palette.save(output_dir / "palette.json")

    result = {
        "samples": len(manifest),
        "regions": len(usable_regions),
        "skipped_missing_world_regions": skipped_missing_worlds,
        "positive_unchanged_ratio": positive_unchanged_ratio,
        "output_dir": str(output_dir),
        **totals,
    }
    print(f"Saved {len(manifest)} samples to {output_dir}", flush=True)
    return result


_WORKER: dict = {}


def _load_worker(palette_path: str) -> None:
    palette = BlockPalette.load(palette_path)
    _WORKER.clear()
    _WORKER.update({"palette": palette, "air_id": palette.get_or_add(BlockState("minecraft:air"))})


def _build_region_samples(task: dict) -> dict:
    """Pick and write the samples of one region. Runs in a worker process, or inline."""
    # Imported here: generated_structures imports this module.
    from mcwiz_data.detection.generated_structures import (
        forest_ranges,
        quiet_columns,
        significant_changes,
        structure_cover_planes,
        structure_exchanges,
        wild_forest_ranges,
    )

    palette, air_id = _WORKER["palette"], _WORKER["air_id"]
    region = tuple(task["region"])
    region_name = f"r.{region[0]}.{region[1]}.mca"
    output_dir = Path(task["output_dir"])
    tile_shape = tuple(task["tile_shape"])
    tile_x, tile_y, tile_z = tile_shape
    y_starts = list(task["y_starts"])
    x_starts = list(range(0, REGION_SIZE - tile_x + 1, task["x_stride"]))
    z_starts = list(range(0, REGION_SIZE - tile_z + 1, task["z_stride"]))
    slab_shape = (REGION_SIZE, tile_y, REGION_SIZE)
    world_x0 = region[0] * REGION_SIZE
    world_z0 = region[1] * REGION_SIZE
    plane_shape = (len(y_starts), REGION_SIZE, REGION_SIZE)
    totals = {
        "positive_samples": 0,
        "background_samples": 0,
        "hard_negative_samples": 0,
        "skipped_empty": 0,
        "skipped_mismatched": 0,
        "skipped_missing_clean_chunks": 0,
        "positive_columns": 0,
        "positive_unchanged_columns": 0,
        "positive_insignificant_columns": 0,
        "quiet_proposal_columns": 0,
        "hard_negative_columns": 0,
        "noise_only_columns": 0,
        "structure_columns": 0,
        "proposals": 0,
        "skipped_landscape": 0,
        "skipped_small": 0,
    }

    proposal_sizes, proposal_stats = rasterize_region_proposal_sizes(
        task["proposals_dir"],
        region,
        y_starts,
        tile_y,
        include_landscape=task["include_landscape"],
        min_proposal_voxels=task["min_proposal_voxels"],
    )
    positive_columns = proposal_sizes > 0
    for key in ("proposals", "skipped_landscape", "skipped_small"):
        totals[key] += proposal_stats[key]
    if task["hard_negatives_dir"]:
        mined_sizes, _ = rasterize_region_proposal_sizes(
            task["hard_negatives_dir"], region, y_starts, tile_y, include_landscape=True
        )
        hard_negative_columns = mined_sizes > 0
        del mined_sizes
    else:
        hard_negative_columns = np.zeros(plane_shape, dtype=bool)
    structure_columns = structure_cover_planes(task["pieces"], region, y_starts, tile_y)[0] > 0

    target_local_chunks = read_present_local_chunks(task["target_region_path"])
    clean_local_chunks = read_present_local_chunks(task["clean_region_path"])
    clean_chunks = load_region_sections(task["clean_region_path"], palette)
    target_chunks = load_region_sections(task["target_region_path"], palette)
    # Loading can grow the palette, so the extractor is built afterwards.
    extractor = BEVFeatureExtractor.from_palette(
        palette, config=BEVFeatureConfig(feature_version=task["feature_version"])
    )

    forest = forest_ranges(clean_chunks, palette)
    target_forest = wild_forest_ranges(target_chunks, palette)
    # A wreck or a ruin that came out differently in the clean world is no change a player made.
    exchanges = structure_exchanges(task["pieces"], region, target_chunks, clean_chunks, palette, air_id)

    # Pass 1: cheap per-window column statistics, used to pick samples.
    changed_columns = np.zeros(plane_shape, dtype=bool)
    significant_columns = np.zeros(plane_shape, dtype=bool)
    positive_tiles: list[tuple[int, int, int]] = []
    background_tiles: list[tuple[int, int, int]] = []
    hard_negative_tiles: list[tuple[int, int, int]] = []
    for window_index, y_start in enumerate(y_starts):
        clean_slab = assemble_tile(clean_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        target_slab = assemble_tile(target_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        changed_columns[window_index] = (clean_slab != target_slab).any(axis=1)
        significant_columns[window_index] = significant_changes(
            target_slab, clean_slab, palette, forest, exchanges, y_start, target_forest=target_forest,
        ).any(axis=1)
        non_air_columns = (target_slab != air_id).any(axis=1)
        del clean_slab, target_slab
        if task["quiet_radius"] >= 0:
            # Generation noise the proposal filters kept next to a generated structure.
            quiet = quiet_columns(significant_columns[window_index][None], task["quiet_radius"])[0]
            quiet &= positive_columns[window_index]
            totals["quiet_proposal_columns"] += int(quiet.sum())
            proposal_sizes[window_index][quiet] = 0
            positive_columns[window_index][quiet] = False

        for local_x in x_starts:
            for local_z in z_starts:
                if task["require_clean_coverage"] and tile_has_missing_clean_coverage(
                    target_local_chunks,
                    clean_local_chunks,
                    local_x,
                    local_z,
                    tile_shape,
                ):
                    totals["skipped_missing_clean_chunks"] += 1
                    continue
                xs = slice(local_x, local_x + tile_x)
                zs = slice(local_z, local_z + tile_z)
                tile_key = (window_index, local_x, local_z)
                if int(positive_columns[window_index, xs, zs].sum()) >= task["min_positive_columns"]:
                    positive_tiles.append(tile_key)
                    continue
                if not non_air_columns[xs, zs].any():
                    totals["skipped_empty"] += 1
                    continue
                # Confirmed false positives are kept whatever else the tile holds: each of their
                # columns was checked against the clean world one by one.
                if int(hard_negative_columns[window_index, xs, zs].sum()) >= task["min_hard_negative_columns"]:
                    hard_negative_tiles.append(tile_key)
                    continue
                # A tile that differs almost everywhere is a clean-world
                # generation mismatch, not background worth learning from.
                if float(changed_columns[window_index, xs, zs].mean()) > task["max_changed_column_ratio"]:
                    totals["skipped_mismatched"] += 1
                    continue
                background_tiles.append(tile_key)

    rng = np.random.default_rng([int(task["seed"]), region[0] + (1 << 20), region[1] + (1 << 20)])
    background_count = max(
        task["min_background_per_region"], math.ceil(task["negative_ratio"] * len(positive_tiles))
    )
    background_count = min(background_count, len(background_tiles))
    if background_count > 0:
        picked = rng.choice(len(background_tiles), size=background_count, replace=False)
        background_tiles = [background_tiles[int(i)] for i in sorted(picked)]
    else:
        background_tiles = []

    # Pass 2: extract features only for the tiles that were kept.
    selected = (
        [(key, SAMPLE_KIND_POSITIVE) for key in positive_tiles]
        + [(key, SAMPLE_KIND_BACKGROUND) for key in background_tiles]
        + [(key, SAMPLE_KIND_HARD_NEGATIVE) for key in hard_negative_tiles]
    )
    if task["max_samples"] is not None:
        selected = selected[:task["max_samples"]]
    by_window: dict[int, list[tuple[int, int, str]]] = {}
    for (window_index, local_x, local_z), kind in selected:
        by_window.setdefault(window_index, []).append((local_x, local_z, kind))

    manifest: list[dict] = []
    for window_index in sorted(by_window):
        y_start = y_starts[window_index]
        clean_slab = assemble_tile(clean_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        target_slab = assemble_tile(target_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        for local_x, local_z, kind in by_window[window_index]:
            xs = slice(local_x, local_x + tile_x)
            zs = slice(local_z, local_z + tile_z)
            positive = positive_columns[window_index, xs, zs]
            changed = changed_columns[window_index, xs, zs]
            significant = significant_columns[window_index, xs, zs]
            hard_negative = hard_negative_columns[window_index, xs, zs]
            structure = structure_columns[window_index, xs, zs]
            loss_mask = positive | ~changed
            extra = {}
            if task["feature_version"] >= KIND_FEATURE_VERSION:
                # The counts stay bytes; the trainer makes the channels from them.
                features, extra["kind_counts"] = extractor.extract_parts(target_slab[xs, :, zs], y_offset=y_start)
            else:
                features = build_feature_tensor(
                    clean_slab[xs, :, zs],
                    target_slab[xs, :, zs],
                    extractor,
                    y_offset=y_start,
                    feature_mode=task["feature_mode"],
                )

            fname = f"proposal_r.{region[0]}.{region[1]}_{len(manifest):04d}.npz"
            np.savez_compressed(
                output_dir / fname,
                features=features.astype(np.float32),
                weak_mask=changed.astype(np.uint8),
                label_mask=positive.astype(np.uint8),
                accepted_mask=positive.astype(np.uint8),
                hard_negative_mask=hard_negative.astype(np.uint8),
                loss_mask=loss_mask.astype(np.uint8),
                category_mask=np.zeros(positive.shape, dtype=np.int16),
                # Size of the proposal behind each positive column, so a minimum
                # proposal size can be applied at training time without a rebuild.
                proposal_voxels=proposal_sizes[window_index, xs, zs],
                significant_mask=significant.astype(np.uint8),
                structure_mask=structure.astype(np.uint8),
                **extra,
            )
            positive_count = int(positive.sum())
            noise_only = int((changed & ~significant & ~positive).sum())
            manifest.append({
                "file": fname,
                "kind": kind,
                "region": region_name,
                "world_x": world_x0 + local_x,
                "world_y": y_start,
                "world_z": world_z0 + local_z,
                "shape": list(tile_shape),
                "positive_columns": positive_count,
                "changed_columns": int(changed.sum()),
                "loss_columns": int(loss_mask.sum()),
                "ignored_columns": int((~loss_mask).sum()),
                "hard_negative_columns": int(hard_negative.sum()),
                "noise_only_columns": noise_only,
                "structure_columns": int(structure.sum()),
            })
            totals["positive_columns"] += positive_count
            totals["positive_unchanged_columns"] += int((positive & ~changed).sum())
            totals["positive_insignificant_columns"] += int((positive & ~significant).sum())
            totals["hard_negative_columns"] += int(hard_negative.sum())
            totals["noise_only_columns"] += noise_only
            totals["structure_columns"] += int(structure.sum())
            totals[f"{kind}_samples"] += 1
        del clean_slab, target_slab

    return {"region": list(region), "manifest": manifest, "totals": totals}
