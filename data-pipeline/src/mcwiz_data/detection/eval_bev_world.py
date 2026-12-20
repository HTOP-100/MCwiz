"""Score a BEV model on whole regions of a world, against its clean regeneration.

`eval-bev-pairs` scores the tiles of a dataset. Those are a fifth of a world,
they were picked with the help of the labels, and they hold the features of one
feature version. This module scores every column of the chosen regions instead
and builds the model input from the world itself, so models trained on
different datasets, feature versions, or input channels are compared on equal
terms.

Each column of a Y window falls into one class:

- positive: covered by a diff proposal of at least `min_proposal_voxels`;
- small proposal: covered only by smaller proposals;
- quiet proposal: covered by a proposal, but farther than `quiet_radius`
  columns from every change a player could have made. The proposal filters keep
  generation noise next to the build blocks of a generated mineshaft or ancient
  city; such a column is no build and counts as a negative;
- unchanged: identical to the clean world;
- noise only: changed, in no proposal, and nothing in it a player could have
  done (`generated_structures.significant_changes`);
- significant, unlabelled: holds such a change but lies in no proposal.

Precision, recall, and IoU count the positives against the unchanged, the
noise-only, and the quiet proposal columns; the other two classes have no
trustworthy label. The
positives are still weak labels: the score measures agreement with the proposal
filters. The negatives share the blind spot of `significant_changes`: a build
made only of sand, gravel, ice, snow, plants, or fluids counts as noise.

A blob is a 4-connected group of predicted columns, as `export-bev-proposals`
would write it. A blob without a single significant change under it is a false
alarm by construction; their number is what a reviewer would have to wade
through.

Everything is counted at several thresholds. Two models are only compared
fairly at thresholds where they find the same share of what matters, for
example of the small builds; at one fixed threshold a model that is merely more
cautious looks more precise.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import ndimage

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_features import BEVFeatureExtractor, feature_config_for
from mcwiz_data.detection.bev_proposals import load_target_world_model, predict_region_columns
from mcwiz_data.detection.bev_scanner import REGION_SIZE, assemble_tile, load_region_sections
from mcwiz_data.detection.eval_bev_pairs import PROPOSAL_VOXEL_BUCKETS
from mcwiz_data.detection.generated_structures import (
    QUIET_PROTECT_RADIUS,
    forest_ranges,
    index_world_structures,
    pieces_by_region,
    quiet_columns,
    significant_changes,
    structure_cover_planes,
    structure_exchanges,
    wild_forest_ranges,
)
from mcwiz_data.detection.paired_bev import window_starts
from mcwiz_data.detection.proposal_bev_pairs import rasterize_region_proposal_sizes
from mcwiz_data.detection.train_bev_pairs import normalize_region_name
from mcwiz_data.io.unified import BlockState
from mcwiz_data.io.anvil import overworld_region_dir


# v2: `significant_changes` treats sculk patches and lush cave pools as noise.
# v3: and the own materials of a shipwreck, ocean ruin, ruined portal, or trail ruins changing
# places inside the piece box (`structure_exchanges`).
# v4: and what lava turns into, and the surroundings of budding amethyst and of spawners
# (`SIGNIFICANCE_RULES` 3).
# v5: and foliage and mushroom blocks outside their habitat count as a player's, dripstone beside
# dripstone does not, mineshaft pieces are exchange boxes (`SIGNIFICANCE_RULES` 4).
# v6: and coral outside reefs and gradient blocks (gravel, sand, snow_block, packed/blue ice)
# appearing in air outside their clean-world habitat count as a player's (`SIGNIFICANCE_RULES` 5).
# v7: coral/mushroom on any change outside clean habitat, exotic biome-specific terrain swaps,
# excavated-cavern wall swaps, and underground logs under surface forests (`SIGNIFICANCE_RULES` 6).
# v8: crafted *_wood/*_hyphae and target-forest/embedded-log tree fix, plus exotic & attached
# decorative blocks (`SIGNIFICANCE_RULES` 7).
REFERENCE_FORMAT = "mcwiz_bev_world_reference_v8"
COLUMN_CLASSES = (
    "positive", "small_proposal", "quiet_proposal", "unchanged", "noise_only", "significant_unlabelled",
)
# The threshold the headline numbers are reported at; always among the scored ones.
MAIN_THRESHOLD = 0.5
DEFAULT_THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def build_region_reference(
    target_chunks: dict,
    clean_chunks: dict,
    palette: BlockPalette,
    air_id: int,
    proposals_dir: str | Path,
    region: tuple[int, int],
    pieces: list[tuple[str, list[int]]],
    y_starts: list[int],
    tile_y: int,
) -> dict:
    """What is known about each column of a region without asking any model.

    All planes are `(windows, 512, 512)`: `proposal_sizes` holds the voxel count
    of the largest diff proposal on a column (landscape proposals left out, as
    in training), `changed` and `significant` compare the two worlds, and
    `structure_kinds` indexes into `kinds`, 0 meaning no structure piece.
    """
    proposal_sizes, _ = rasterize_region_proposal_sizes(proposals_dir, region, y_starts, tile_y)
    changed = np.zeros(proposal_sizes.shape, dtype=bool)
    significant = np.zeros(proposal_sizes.shape, dtype=bool)
    slab_shape = (REGION_SIZE, tile_y, REGION_SIZE)
    forest = forest_ranges(clean_chunks, palette)
    target_forest = wild_forest_ranges(target_chunks, palette)
    exchanges = structure_exchanges(pieces, region, target_chunks, clean_chunks, palette, air_id)
    for window_index, y_start in enumerate(y_starts):
        target = assemble_tile(target_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        clean = assemble_tile(clean_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        changed[window_index] = (target != clean).any(axis=1)
        significant[window_index] = significant_changes(
            target, clean, palette, forest, exchanges, y_start, target_forest=target_forest,
        ).any(axis=1)
    structure_kinds, kinds = structure_cover_planes(pieces, region, y_starts, tile_y)
    return {
        "proposal_sizes": proposal_sizes,
        "changed": changed,
        "significant": significant,
        "structure_kinds": structure_kinds,
        "kinds": kinds,
    }


def score_region(
    probs: np.ndarray,
    reference: dict,
    thresholds: list[float],
    min_proposal_voxels: int,
    min_blob_columns: int = 16,
    quiet_radius: int = QUIET_PROTECT_RADIUS,
) -> dict:
    """Counts of one region at each threshold, as plain lists so that regions can be added up.

    A negative `quiet_radius` leaves every proposal column a positive.

    Returns `{"<threshold>": counts}` with these counts:
        confusion: `[window] -> [tp, fp, fn]`.
        classes: `[window][class] -> [columns, predicted]`, classes in the
            order of `COLUMN_CLASSES`.
        sizes: `[bucket] -> [columns, predicted]` over every proposal column,
            buckets as in `PROPOSAL_VOXEL_BUCKETS`.
        blobs: `[blobs, columns, false blobs, their columns, false blobs that
            touch a positive column]`.
        structures: `kind -> [negative columns in piece boxes, predicted,
            positive columns in piece boxes, predicted]`.
    """
    sizes = reference["proposal_sizes"]
    changed = reference["changed"]
    significant = reference["significant"]
    quiet_proposal = np.zeros(sizes.shape, dtype=bool)
    if quiet_radius >= 0:
        quiet_proposal = (sizes > 0) & quiet_columns(significant, quiet_radius)
    in_proposal = (sizes > 0) & ~quiet_proposal
    positive = in_proposal & (sizes >= max(min_proposal_voxels, 1))
    planes = {
        "positive": positive,
        "small": in_proposal & ~positive,
        "quiet_proposal": quiet_proposal,
        "unchanged": ~changed & ~in_proposal & ~quiet_proposal,
        "noise_only": changed & ~significant & ~in_proposal & ~quiet_proposal,
        "significant_unlabelled": significant & ~in_proposal,
        "in_proposal": in_proposal,
        "significant": significant,
    }
    planes["negative"] = planes["unchanged"] | planes["noise_only"] | quiet_proposal
    bucket_of = np.searchsorted(PROPOSAL_VOXEL_BUCKETS, sizes, side="right") - 1
    buckets = [in_proposal & (bucket_of == index) for index in range(len(PROPOSAL_VOXEL_BUCKETS))]
    covers = {
        kind: reference["structure_kinds"] == kind_id
        for kind_id, kind in enumerate(reference["kinds"], start=1)
    }
    return {
        f"{threshold:g}": _score_at(probs >= threshold, planes, buckets, covers, min_blob_columns)
        for threshold in thresholds
    }


def _score_at(
    predicted: np.ndarray,
    planes: dict[str, np.ndarray],
    buckets: list[np.ndarray],
    covers: dict[str, np.ndarray],
    min_blob_columns: int,
) -> dict:
    positive, negative = planes["positive"], planes["negative"]
    windows = predicted.shape[0]
    confusion = [
        [
            int((predicted[w] & positive[w]).sum()),
            int((predicted[w] & negative[w]).sum()),
            int((~predicted[w] & positive[w]).sum()),
        ]
        for w in range(windows)
    ]
    class_planes = (
        positive, planes["small"], planes["quiet_proposal"], planes["unchanged"], planes["noise_only"],
        planes["significant_unlabelled"],
    )
    classes = [
        [[int(plane[w].sum()), int((plane[w] & predicted[w]).sum())] for plane in class_planes]
        for w in range(windows)
    ]
    size_counts = [[int(bucket.sum()), int((bucket & predicted).sum())] for bucket in buckets]

    blobs = [0, 0, 0, 0, 0]
    footprint = predicted.any(axis=0)
    labeled, count = ndimage.label(footprint)
    if count:
        index = np.arange(1, count + 1)
        areas = ndimage.sum(footprint, labeled, index)
        significant_hits = ndimage.sum((predicted & planes["significant"]).any(axis=0), labeled, index)
        positive_hits = ndimage.sum((predicted & positive).any(axis=0), labeled, index)
        big = areas >= min_blob_columns
        false = big & (significant_hits == 0)
        blobs = [
            int(big.sum()),
            int(areas[big].sum()),
            int(false.sum()),
            int(areas[false].sum()),
            int((false & (positive_hits > 0)).sum()),
        ]

    structures = {
        kind: [
            int((cover & negative).sum()),
            int((cover & negative & predicted).sum()),
            int((cover & positive).sum()),
            int((cover & positive & predicted).sum()),
        ]
        for kind, cover in covers.items()
    }
    return {
        "confusion": confusion,
        "classes": classes,
        "sizes": size_counts,
        "blobs": blobs,
        "structures": structures,
        "predicted_columns": int(predicted.sum()),
    }


def save_reference(path: Path, reference: dict) -> None:
    tmp_path = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_path,
        proposal_sizes=reference["proposal_sizes"],
        changed=reference["changed"],
        significant=reference["significant"],
        structure_kinds=reference["structure_kinds"],
        kinds=np.array(reference["kinds"], dtype=str),
    )
    tmp_path.replace(path)


def load_reference(path: Path) -> dict:
    data = np.load(path)
    return {
        "proposal_sizes": data["proposal_sizes"],
        "changed": data["changed"],
        "significant": data["significant"],
        "structure_kinds": data["structure_kinds"],
        "kinds": [str(kind) for kind in data["kinds"]],
    }


_WORKER: dict = {}


def _load_worker(model_dir: str, palette_path: str, device: str) -> None:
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


def _score_region(task: dict) -> tuple[str, dict]:
    """Predict and score one region. Runs in a worker process."""
    model, config, device = _WORKER["model"], _WORKER["config"], _WORKER["device"]
    palette, air_id = _WORKER["palette"], _WORKER["air_id"]
    region = tuple(task["region"])
    y_starts = list(task["y_starts"])
    tile_shape = tuple(task["tile_shape"])

    target_chunks = load_region_sections(task["target_region"], palette)
    reference_path = Path(task["reference_path"]) if task["reference_path"] else None
    if reference_path is not None and reference_path.exists():
        reference = load_reference(reference_path)
    else:
        clean_chunks = load_region_sections(task["clean_region"], palette)
        reference = build_region_reference(
            target_chunks, clean_chunks, palette, air_id, task["proposals_dir"], region,
            task["pieces"], y_starts, tile_shape[1],
        )
        del clean_chunks
        if reference_path is not None:
            save_reference(reference_path, reference)

    # Loading can grow the palette, so the extractor is built afterwards.
    extractor = BEVFeatureExtractor.from_palette(palette, config=feature_config_for(config))
    structure_cover = reference["structure_kinds"] > 0 if config.get("structure_channel") else None
    probs = predict_region_columns(
        model, target_chunks, extractor, y_starts, tile_shape, air_id, device, structure_cover=structure_cover,
        overlap=task.get("overlap", False), overlap_gate=task.get("overlap_gate", 0.1),
    )
    return task["region_key"], score_region(
        probs, reference, task["thresholds"], task["min_proposal_voxels"], task["min_blob_columns"],
        task["quiet_radius"],
    )


def evaluate_bev_world(
    target_world_dir: str | Path,
    clean_world_dir: str | Path,
    proposals_dir: str | Path,
    model_dir: str | Path,
    palette_path: str | Path,
    regions: Iterable[str] | None = None,
    structures: list[dict] | None = None,
    reference_dir: str | Path | None = None,
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
    min_proposal_voxels: int | None = None,
    min_blob_columns: int = 16,
    quiet_radius: int = QUIET_PROTECT_RADIUS,
    y_min: int = -64,
    y_max: int = 320,
    output_path: str | Path | None = None,
    device: str = "auto",
    workers: int = 1,
    overlap: bool = False,
    overlap_gate: float = 0.1,
) -> dict:
    """Score a model on every column of the chosen regions.

    The regions default to the ones the model held out. `min_proposal_voxels`
    defaults to the limit the model was trained with; set it explicitly to
    compare models on the same labels. `structures` defaults to the structure
    starts of the target world.

    `reference_dir` caches what does not depend on the model (proposal sizes,
    the comparison with the clean world, structure boxes), one file per region.
    A later run on the same regions then only has to run the model. The cache
    is bound to the worlds, the proposals, and the Y windows it was made for.

    `overlap` predicts on four shifted tile grids and keeps for every column
    the answer of the tile that centres it best, see `predict_region_columns`.
    """
    target_world_dir = Path(target_world_dir)
    clean_world_dir = Path(clean_world_dir)
    proposals_dir = Path(proposals_dir)
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    thresholds = sorted({float(value) for value in thresholds} | {MAIN_THRESHOLD})
    if min_proposal_voxels is None:
        min_proposal_voxels = int(config.get("min_proposal_voxels", 0))

    tile_shape = tuple(int(v) for v in config.get("tile_shape", [64, 64, 64]))
    tile_x, tile_y, tile_z = tile_shape
    if REGION_SIZE % tile_x or REGION_SIZE % tile_z:
        raise ValueError(f"Tile shape {tile_shape} does not divide a region")
    y_starts = window_starts(y_min, y_max, tile_y, tile_y)
    if any(b - a != tile_y for a, b in zip(y_starts, y_starts[1:])):
        raise ValueError(f"Y range {y_min}..{y_max} is not a whole number of {tile_y}-block windows")

    held_out = {normalize_region_name(name) for name in config.get("val_regions") or []}
    wanted = {normalize_region_name(name) for name in regions} if regions is not None else held_out
    if not wanted:
        raise ValueError("The model config lists no held-out regions; name the regions to score")

    if structures is None:
        structures = index_world_structures(target_world_dir, workers=max(workers, 1))
    region_pieces = pieces_by_region(structures)

    if reference_dir is not None:
        reference_dir = Path(reference_dir)
        reference_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": REFERENCE_FORMAT,
            "target_world_dir": str(target_world_dir),
            "clean_world_dir": str(clean_world_dir),
            "proposals_dir": str(proposals_dir),
            "y_starts": y_starts,
            "tile_y": tile_y,
            "structure_starts": len(structures),
        }
        meta_path = reference_dir / "reference.json"
        if meta_path.exists():
            if json.loads(meta_path.read_text()) != meta:
                raise ValueError(
                    f"{reference_dir} holds a reference made for other worlds, proposals, Y windows, or "
                    "noise rules; use another directory"
                )
        else:
            meta_path.write_text(json.dumps(meta, indent=2))

    tasks = []
    missing = []
    for region_key in sorted(wanted):
        parts = region_key.split(".")
        region = (int(parts[1]), int(parts[2]))
        target_region = overworld_region_dir(target_world_dir) / f"{region_key}.mca"
        clean_region = overworld_region_dir(clean_world_dir) / f"{region_key}.mca"
        if not target_region.exists() or not clean_region.exists():
            missing.append(region_key)
            continue
        tasks.append({
            "region": region,
            "region_key": region_key,
            "target_region": str(target_region),
            "clean_region": str(clean_region),
            "proposals_dir": str(proposals_dir),
            "reference_path": str(reference_dir / f"{region_key}.npz") if reference_dir is not None else None,
            "pieces": region_pieces.get(region, []),
            "y_starts": y_starts,
            "tile_shape": tile_shape,
            "thresholds": thresholds,
            "min_proposal_voxels": min_proposal_voxels,
            "min_blob_columns": min_blob_columns,
            "quiet_radius": quiet_radius,
            "overlap": bool(overlap),
            "overlap_gate": float(overlap_gate),
        })
    if not tasks:
        raise ValueError("None of the requested regions exists in both worlds")

    print(f"Scoring {model_dir.name} on {len(tasks)} regions", flush=True)
    start_time = time.perf_counter()
    per_region: dict[str, dict] = {}

    def record(done: int, region_key: str, counts: dict) -> None:
        per_region[region_key] = counts
        if done % 10 == 0 or done == len(tasks):
            print(f"  [{done}/{len(tasks)}] ({time.perf_counter() - start_time:.0f}s)", flush=True)

    if workers <= 1 or len(tasks) <= 1:
        _load_worker(str(model_dir), str(palette_path), device)
        for index, task in enumerate(tasks, start=1):
            record(index, *_score_region(task))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            initializer=_load_worker,
            initargs=(str(model_dir), str(palette_path), device),
        ) as pool:
            futures = [pool.submit(_score_region, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), start=1):
                record(index, *future.result())

    result = summarize_world_scores(per_region, thresholds, y_starts)
    result.update({
        "model_dir": str(model_dir),
        "model": model_dir.name,
        "target_world_dir": str(target_world_dir),
        "clean_world_dir": str(clean_world_dir),
        "proposals_dir": str(proposals_dir),
        "regions": sorted(per_region),
        "regions_missing": missing,
        "held_out": set(per_region) <= held_out,
        "min_proposal_voxels": int(min_proposal_voxels),
        "min_blob_columns": int(min_blob_columns),
        "quiet_radius": int(quiet_radius),
        "overlap": bool(overlap),
        "overlap_gate": float(overlap_gate) if overlap else None,
        "reference_format": REFERENCE_FORMAT,
    })
    if output_path is None:
        output_path = model_dir / "eval_world.json"
    Path(output_path).write_text(json.dumps(result, indent=2))
    result["output_path"] = str(output_path)
    return result


def summarize_world_scores(per_region: dict[str, dict], thresholds: list[float], y_starts: list[int]) -> dict:
    """Add up the counts of `score_region` over regions and turn them into rates.

    The top level describes `MAIN_THRESHOLD`; `by_threshold` holds the same
    summary for every scored threshold, and `metrics` their headline rates.
    """
    by_threshold = {
        f"{threshold:g}": _summarize_threshold(
            [counts[f"{threshold:g}"] for counts in per_region.values()], y_starts
        )
        for threshold in thresholds
    }
    main = dict(by_threshold[f"{MAIN_THRESHOLD:g}"])
    main["metrics"] = {f"model@{key}": summary["rates"] for key, summary in by_threshold.items()}
    main["by_threshold"] = by_threshold
    return main


def _summarize_threshold(counts: list[dict], y_starts: list[int]) -> dict:
    confusion = np.sum([np.array(c["confusion"], dtype=np.int64) for c in counts], axis=0)
    classes = np.sum([np.array(c["classes"], dtype=np.int64) for c in counts], axis=0)
    sizes = np.sum([np.array(c["sizes"], dtype=np.int64) for c in counts], axis=0)
    blobs = np.sum([np.array(c["blobs"], dtype=np.int64) for c in counts], axis=0)
    structures: dict[str, np.ndarray] = {}
    for c in counts:
        for kind, values in c["structures"].items():
            structures[kind] = structures.get(kind, np.zeros(4, dtype=np.int64)) + np.array(values, dtype=np.int64)

    class_totals = classes.sum(axis=0)
    return {
        "rates": _rates(*confusion.sum(axis=0)),
        "by_y_window": [
            {
                "y_min": y_start,
                **_rates(*confusion[window]),
                **{
                    f"{name}_columns": int(classes[window][position][0])
                    for position, name in enumerate(COLUMN_CLASSES)
                },
            }
            for window, y_start in enumerate(y_starts)
        ],
        "columns": {
            name: {
                "columns": int(class_totals[position][0]),
                "predicted": int(class_totals[position][1]),
                "predicted_ratio": _ratio(class_totals[position][1], class_totals[position][0]),
            }
            for position, name in enumerate(COLUMN_CLASSES)
        },
        "predicted_columns": int(sum(c["predicted_columns"] for c in counts)),
        "recall_by_proposal_voxels": [
            {
                "min_voxels": lower,
                "max_voxels": PROPOSAL_VOXEL_BUCKETS[position + 1] - 1
                if position + 1 < len(PROPOSAL_VOXEL_BUCKETS) else None,
                "columns": int(values[0]),
                "recall": _ratio(values[1], values[0]),
            }
            for position, (lower, values) in enumerate(zip(PROPOSAL_VOXEL_BUCKETS, sizes))
            if values[0]
        ],
        "blobs": {
            "blobs": int(blobs[0]),
            "columns": int(blobs[1]),
            "false_blobs": int(blobs[2]),
            "false_blob_columns": int(blobs[3]),
            "false_blobs_on_positive_columns": int(blobs[4]),
        },
        "structures": {
            kind: {
                "negative_columns": int(values[0]),
                "negative_predicted": int(values[1]),
                "negative_predicted_ratio": _ratio(values[1], values[0]),
                "positive_columns": int(values[2]),
                "positive_predicted": int(values[3]),
                "positive_recall": _ratio(values[3], values[2]),
            }
            for kind, values in sorted(structures.items(), key=lambda item: -item[1][0])
        },
    }


def _ratio(part: int, whole: int) -> float | None:
    return float(part / whole) if whole else None


def _rates(tp: int, fp: int, fn: int) -> dict:
    tp, fp, fn = int(tp), int(fp), int(fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
    }
