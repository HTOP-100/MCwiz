from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.dataset.voxel_dataset import CATEGORY_TO_IDX
from mcwiz_data.detection.bev_features import BEV_FEATURE_NAMES, CURRENT_FEATURE_VERSION, BEVFeatureExtractor
from mcwiz_data.detection.bev_scanner import (
    REGION_SIZE,
    assemble_tile,
    load_region_sections,
)
from mcwiz_data.detection.pregen_plan import read_present_local_chunks, tile_has_missing_clean_coverage
from mcwiz_data.io.unified import BlockState
from mcwiz_data.io.anvil import overworld_region_dir


PAIRED_FEATURE_MODE = "paired"
TARGET_FEATURE_MODE = "target"
FEATURE_MODES = {TARGET_FEATURE_MODE, PAIRED_FEATURE_MODE}

PAIRED_FEATURE_NAMES = (
    [f"target:{name}" for name in BEV_FEATURE_NAMES]
    + [f"clean:{name}" for name in BEV_FEATURE_NAMES]
    + [f"delta:{name}" for name in BEV_FEATURE_NAMES]
)


@dataclass(frozen=True)
class LabelBox:
    category: str
    min_x: int
    min_y: int
    min_z: int
    max_x: int
    max_y: int
    max_z: int
    source: str = ""
    column_runs: tuple[tuple[int, int, int], ...] | None = None


def build_paired_bev_dataset(
    clean_world_dir: str | Path,
    target_world_dir: str | Path,
    output_dir: str | Path,
    palette_path: str | Path,
    labels_path: str | Path | None = None,
    tile_shape: tuple[int, int, int] = (64, 64, 64),
    x_stride: int = 64,
    z_stride: int = 64,
    y_stride: int = 64,
    y_min: int = -64,
    y_max: int = 320,
    max_regions: int | None = None,
    max_samples: int | None = None,
    min_changed_columns: int = 8,
    min_changed_blocks_per_column: int = 1,
    max_changed_column_ratio: float = 0.85,
    negative_keep_probability: float = 0.02,
    seed: int = 42,
    feature_mode: str = TARGET_FEATURE_MODE,
    require_clean_coverage: bool = True,
) -> dict:
    """Build paired clean-vs-target BEV samples and masks.

    The weak mask is a column-level "changed from clean seed world" label.
    Optional label boxes from the Fabric label mod become strong masks.
    """
    clean_world_dir = Path(clean_world_dir)
    target_world_dir = Path(target_world_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_mode = validate_feature_mode(feature_mode)

    palette = BlockPalette.load(palette_path)
    air_id = palette.get_or_add(BlockState("minecraft:air"))
    labels = load_label_boxes(labels_path) if labels_path else []
    rng = np.random.default_rng(seed)

    clean_region_dir = overworld_region_dir(clean_world_dir)
    target_region_dir = overworld_region_dir(target_world_dir)
    target_regions = sorted(target_region_dir.glob("*.mca"))
    common_regions = [r for r in target_regions if (clean_region_dir / r.name).exists()]
    if max_regions is not None:
        common_regions = common_regions[:max_regions]

    manifest: list[dict] = []
    sample_idx = 0
    skipped_empty = 0
    skipped_mismatched = 0
    skipped_missing_clean_chunks = 0
    skipped_missing_clean = len(target_regions) - len(common_regions)
    tile_x, tile_y, tile_z = tile_shape
    y_starts = window_starts(y_min, y_max, tile_y, y_stride)

    print(f"Building paired BEV dataset from {len(common_regions)} common regions")

    for region_i, target_region_path in enumerate(common_regions):
        if max_samples is not None and sample_idx >= max_samples:
            break

        clean_region_path = clean_region_dir / target_region_path.name
        region_x, region_z = region_coords(target_region_path)
        print(f"  [{region_i + 1}/{len(common_regions)}] {target_region_path.name}...", flush=True)

        target_local_chunks = read_present_local_chunks(target_region_path)
        clean_local_chunks = read_present_local_chunks(clean_region_path)
        clean_chunks = load_region_sections(clean_region_path, palette)
        target_chunks = load_region_sections(target_region_path, palette)
        extractor = BEVFeatureExtractor.from_palette(palette)

        for local_x in range(0, REGION_SIZE - tile_x + 1, x_stride):
            if max_samples is not None and sample_idx >= max_samples:
                break
            for local_z in range(0, REGION_SIZE - tile_z + 1, z_stride):
                if max_samples is not None and sample_idx >= max_samples:
                    break

                world_x = region_x * REGION_SIZE + local_x
                world_z = region_z * REGION_SIZE + local_z

                for y_start in y_starts:
                    if max_samples is not None and sample_idx >= max_samples:
                        break
                    if require_clean_coverage and tile_has_missing_clean_coverage(
                        target_local_chunks,
                        clean_local_chunks,
                        local_x,
                        local_z,
                        tile_shape,
                    ):
                        skipped_missing_clean_chunks += 1
                        continue

                    clean_volume = assemble_tile(
                        clean_chunks, local_x, y_start, local_z, tile_shape, air_id=air_id
                    )
                    target_volume = assemble_tile(
                        target_chunks, local_x, y_start, local_z, tile_shape, air_id=air_id
                    )

                    strong = rasterize_label_boxes(labels, world_x, y_start, world_z, tile_shape)
                    weak = weak_modification_mask(
                        clean_volume,
                        target_volume,
                        min_changed_blocks_per_column=min_changed_blocks_per_column,
                    )

                    weak_columns = int(weak.sum())
                    strong_columns = int(strong["label_mask"].sum())
                    changed_ratio = weak_columns / float(tile_x * tile_z)

                    # If the clean seed/worldgen does not match the target, raw
                    # diffs can mark almost the whole tile as changed. Keep
                    # hand-labeled tiles, but skip suspicious unlabeled ones so
                    # the weak mask does not become poison.
                    if is_suspicious_unlabeled_mismatch(
                        changed_ratio=changed_ratio,
                        strong_columns=strong_columns,
                        max_changed_column_ratio=max_changed_column_ratio,
                    ):
                        skipped_mismatched += 1
                        continue

                    keep = (
                        strong_columns > 0
                        or weak_columns >= min_changed_columns
                        or rng.random() < negative_keep_probability
                    )
                    if not keep:
                        skipped_empty += 1
                        continue

                    features = build_feature_tensor(
                        clean_volume,
                        target_volume,
                        extractor,
                        y_offset=y_start,
                        feature_mode=feature_mode,
                    )
                    fname = f"paired_{sample_idx:06d}.npz"
                    np.savez_compressed(
                        output_dir / fname,
                        features=features.astype(np.float32),
                        weak_mask=weak.astype(np.uint8),
                        label_mask=strong["label_mask"].astype(np.uint8),
                        category_mask=strong["category_mask"].astype(np.int16),
                    )

                    entry = {
                        "file": fname,
                        "region": target_region_path.name,
                        "world_x": world_x,
                        "world_y": y_start,
                        "world_z": world_z,
                        "shape": list(tile_shape),
                        "weak_columns": weak_columns,
                        "changed_ratio": round(changed_ratio, 4),
                        "label_columns": strong_columns,
                        "categories": strong["categories"],
                    }
                    manifest.append(entry)
                    sample_idx += 1

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output_dir / "config.json").write_text(json.dumps({
        "feature_mode": feature_mode,
        "feature_version": CURRENT_FEATURE_VERSION,
        "feature_names": feature_names_for_mode(feature_mode),
        "in_channels": len(feature_names_for_mode(feature_mode)),
        "tile_shape": list(tile_shape),
        "x_stride": x_stride,
        "z_stride": z_stride,
        "y_stride": y_stride,
        "y_min": y_min,
        "y_max": y_max,
        "min_changed_columns": min_changed_columns,
        "min_changed_blocks_per_column": min_changed_blocks_per_column,
        "max_changed_column_ratio": max_changed_column_ratio,
        "negative_keep_probability": negative_keep_probability,
        "labels_path": str(labels_path) if labels_path else None,
        "require_clean_coverage": require_clean_coverage,
        "skipped_missing_clean_chunks": skipped_missing_clean_chunks,
    }, indent=2))
    palette.save(output_dir / "palette.json")

    result = {
        "samples": len(manifest),
        "regions": len(common_regions),
        "skipped_empty": skipped_empty,
        "skipped_mismatched": skipped_mismatched,
        "skipped_missing_clean_chunks": skipped_missing_clean_chunks,
        "skipped_missing_clean_regions": skipped_missing_clean,
        "output_dir": str(output_dir),
    }
    print(f"Saved {len(manifest)} samples to {output_dir}")
    return result


def paired_features(
    clean_volume: np.ndarray,
    target_volume: np.ndarray,
    extractor: BEVFeatureExtractor,
    y_offset: int,
) -> np.ndarray:
    clean = extractor.extract(clean_volume, y_offset=y_offset)
    target = extractor.extract(target_volume, y_offset=y_offset)
    delta = target - clean
    return np.concatenate([target, clean, delta], axis=0)


def build_feature_tensor(
    clean_volume: np.ndarray,
    target_volume: np.ndarray,
    extractor: BEVFeatureExtractor,
    y_offset: int,
    feature_mode: str = TARGET_FEATURE_MODE,
) -> np.ndarray:
    feature_mode = validate_feature_mode(feature_mode)
    if feature_mode == TARGET_FEATURE_MODE:
        return extractor.extract(target_volume, y_offset=y_offset)
    return paired_features(clean_volume, target_volume, extractor, y_offset=y_offset)


def feature_names_for_mode(feature_mode: str) -> list[str]:
    feature_mode = validate_feature_mode(feature_mode)
    if feature_mode == TARGET_FEATURE_MODE:
        return list(BEV_FEATURE_NAMES)
    return list(PAIRED_FEATURE_NAMES)


def validate_feature_mode(feature_mode: str) -> str:
    feature_mode = str(feature_mode).strip().lower()
    if feature_mode not in FEATURE_MODES:
        choices = ", ".join(sorted(FEATURE_MODES))
        raise ValueError(f"Unknown paired BEV feature_mode: {feature_mode!r}. Expected one of: {choices}")
    return feature_mode


def is_suspicious_unlabeled_mismatch(
    changed_ratio: float,
    strong_columns: int,
    max_changed_column_ratio: float,
) -> bool:
    """Return true when a weak tile probably reflects worldgen mismatch.

    Labeled tiles are kept even if the clean-vs-target delta is huge because
    manual labels are stronger evidence than seed-world agreement.
    """
    return (
        strong_columns == 0
        and max_changed_column_ratio < 1.0
        and changed_ratio > max_changed_column_ratio
    )


def weak_modification_mask(
    clean_volume: np.ndarray,
    target_volume: np.ndarray,
    min_changed_blocks_per_column: int = 1,
) -> np.ndarray:
    """Column mask for blocks that differ between clean and target volumes."""
    if clean_volume.shape != target_volume.shape:
        raise ValueError(f"Volume shapes differ: {clean_volume.shape} vs {target_volume.shape}")
    changed_count = (clean_volume != target_volume).sum(axis=1)
    return changed_count >= min_changed_blocks_per_column


def rasterize_label_boxes(
    labels: list[LabelBox],
    world_x: int,
    y_start: int,
    world_z: int,
    tile_shape: tuple[int, int, int],
) -> dict:
    """Rasterize label boxes onto the tile's X/Z plane."""
    tile_x, tile_y, tile_z = tile_shape
    world_y_end = y_start + tile_y - 1
    world_x_end = world_x + tile_x - 1
    world_z_end = world_z + tile_z - 1

    label_mask = np.zeros((tile_x, tile_z), dtype=bool)
    category_mask = np.zeros((tile_x, tile_z), dtype=np.int16)
    categories: set[str] = set()

    for box in labels:
        if box.max_x < world_x or box.min_x > world_x_end:
            continue
        if box.max_z < world_z or box.min_z > world_z_end:
            continue
        if box.max_y < y_start or box.min_y > world_y_end:
            continue

        category_id = CATEGORY_TO_IDX.get(box.category, -1) + 1
        if box.column_runs is not None:
            touched = False
            for local_z, run_x0, run_x1 in box.column_runs:
                column_world_z = box.min_z + local_z
                if column_world_z < world_z or column_world_z > world_z_end:
                    continue

                run_world_x0 = box.min_x + run_x0
                run_world_x1 = box.min_x + run_x1
                if run_world_x1 < world_x or run_world_x0 > world_x_end:
                    continue

                x0 = max(run_world_x0, world_x) - world_x
                x1 = min(run_world_x1, world_x_end) - world_x
                z = column_world_z - world_z
                label_mask[x0:x1 + 1, z] = True
                if category_id > 0:
                    category_mask[x0:x1 + 1, z] = category_id
                touched = True

            if touched:
                categories.add(box.category)
            continue

        x0 = max(box.min_x, world_x) - world_x
        x1 = min(box.max_x, world_x_end) - world_x
        z0 = max(box.min_z, world_z) - world_z
        z1 = min(box.max_z, world_z_end) - world_z
        label_mask[x0:x1 + 1, z0:z1 + 1] = True
        if category_id > 0:
            category_mask[x0:x1 + 1, z0:z1 + 1] = category_id
        categories.add(box.category)

    return {
        "label_mask": label_mask,
        "category_mask": category_mask,
        "categories": sorted(categories),
    }


def load_label_boxes(labels_path: str | Path | None) -> list[LabelBox]:
    if labels_path is None:
        return []
    labels_path = Path(labels_path)
    entries = json.loads(labels_path.read_text())
    boxes = []
    for entry in entries:
        origin = entry["origin"]
        dims = entry["dimensions"]
        min_x = int(origin["x"])
        min_y = int(origin["y"])
        min_z = int(origin["z"])
        width = int(dims["width"])
        height = int(dims["height"])
        length = int(dims["length"])
        column_runs = parse_column_runs(entry, width, length)
        boxes.append(LabelBox(
            category=str(entry.get("category", "unknown")),
            min_x=min_x,
            min_y=min_y,
            min_z=min_z,
            max_x=min_x + width - 1,
            max_y=min_y + height - 1,
            max_z=min_z + length - 1,
            source=str(entry.get("file", "")),
            column_runs=column_runs,
        ))
    return boxes


def parse_column_runs(
    entry: dict,
    width: int,
    length: int,
) -> tuple[tuple[int, int, int], ...] | None:
    column_mask = entry.get("column_mask")
    if not isinstance(column_mask, dict):
        return None
    if column_mask.get("encoding") != "xz_runs_v1":
        return None
    if int(column_mask.get("width", -1)) != width:
        return None
    if int(column_mask.get("length", -1)) != length:
        return None

    runs = []
    for raw_run in column_mask.get("runs", []):
        if not isinstance(raw_run, list) or len(raw_run) != 3:
            continue
        z, x0, x1 = (int(raw_run[0]), int(raw_run[1]), int(raw_run[2]))
        if z < 0 or z >= length:
            continue
        x0 = max(0, min(width - 1, x0))
        x1 = max(0, min(width - 1, x1))
        if x0 <= x1:
            runs.append((z, x0, x1))
    return tuple(runs)


def region_coords(region_path: Path) -> tuple[int, int]:
    parts = region_path.stem.split(".")
    return int(parts[1]), int(parts[2])


def window_starts(y_min: int, y_max: int, window: int, stride: int) -> list[int]:
    if window <= 0 or stride <= 0:
        raise ValueError("window and stride must be positive")
    y_min = floor_to_section(y_min)
    y_max = ceil_to_section(y_max)
    if y_max <= y_min + window:
        return [y_min]
    starts = list(range(y_min, y_max - window + 1, stride))
    final = y_max - window
    if starts[-1] != final:
        starts.append(final)
    return sorted(set(starts))


def floor_to_section(value: int) -> int:
    return (value // 16) * 16


def ceil_to_section(value: int) -> int:
    return ((value + 15) // 16) * 16
