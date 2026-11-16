"""Weakly labelled BEV pair dataset built from unreviewed diff proposals.

`build-reviewed-bev-pairs` needs human review records. This builder skips the
review step so a first BEV model can be trained straight from the output of
`componentize-raw-mask-cache`:

- positive columns: covered by a contextual diff proposal;
- negative columns: identical in the clean and the target world;
- ignored columns: changed, but not part of a proposal (filtered generation
  noise, sub-threshold edits, removal-only edits). They get no loss.

The output uses the same NPZ keys as the reviewed builder, so `train-bev-pairs`
consumes it unchanged.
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
from mcwiz_data.detection.bev_features import BEVFeatureExtractor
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


LANDSCAPE_LAYER = "landscape"
SAMPLE_KIND_POSITIVE = "positive"
SAMPLE_KIND_BACKGROUND = "background"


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
) -> dict:
    """Build BEV samples whose labels come from unreviewed diff proposals.

    Only regions with a proposal file are used: a region the componentizer never
    processed has no positives, so it could teach nothing but background.
    """
    clean_world_dir = Path(clean_world_dir)
    target_world_dir = Path(target_world_dir)
    proposals_dir = Path(proposals_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_mode = validate_feature_mode(feature_mode)

    palette = BlockPalette.load(palette_path)
    air_id = palette.get_or_add(BlockState("minecraft:air"))
    rng = np.random.default_rng(seed)

    clean_region_dir = clean_world_dir / "region"
    target_region_dir = target_world_dir / "region"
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

    tile_x, tile_y, tile_z = tile_shape
    y_starts = window_starts(y_min, y_max, tile_y, y_stride)
    x_starts = list(range(0, REGION_SIZE - tile_x + 1, x_stride))
    z_starts = list(range(0, REGION_SIZE - tile_z + 1, z_stride))
    slab_shape = (REGION_SIZE, tile_y, REGION_SIZE)

    manifest: list[dict] = []
    totals = {
        "positive_samples": 0,
        "background_samples": 0,
        "skipped_empty": 0,
        "skipped_mismatched": 0,
        "skipped_missing_clean_chunks": 0,
        "positive_columns": 0,
        "positive_unchanged_columns": 0,
        "proposals": 0,
        "skipped_landscape": 0,
        "skipped_small": 0,
    }
    print(f"Building proposal BEV dataset from {len(usable_regions)} regions", flush=True)
    start_time = time.perf_counter()

    for region_index, region in enumerate(usable_regions, start=1):
        if max_samples is not None and len(manifest) >= max_samples:
            break
        region_name = f"r.{region[0]}.{region[1]}.mca"
        clean_region_path = clean_region_dir / region_name
        target_region_path = target_region_dir / region_name
        world_x0 = region[0] * REGION_SIZE
        world_z0 = region[1] * REGION_SIZE

        proposal_sizes, proposal_stats = rasterize_region_proposal_sizes(
            proposals_dir,
            region,
            y_starts,
            tile_y,
            include_landscape=include_landscape,
            min_proposal_voxels=min_proposal_voxels,
        )
        positive_columns = proposal_sizes > 0
        for key in ("proposals", "skipped_landscape", "skipped_small"):
            totals[key] += proposal_stats[key]

        target_local_chunks = read_present_local_chunks(target_region_path)
        clean_local_chunks = read_present_local_chunks(clean_region_path)
        clean_chunks = load_region_sections(clean_region_path, palette)
        target_chunks = load_region_sections(target_region_path, palette)
        # Loading can grow the palette, so the extractor is built afterwards.
        extractor = BEVFeatureExtractor.from_palette(palette)

        # Pass 1: cheap per-window column statistics, used to pick samples.
        changed_columns = np.zeros((len(y_starts), REGION_SIZE, REGION_SIZE), dtype=bool)
        positive_tiles: list[tuple[int, int, int]] = []
        background_tiles: list[tuple[int, int, int]] = []
        for window_index, y_start in enumerate(y_starts):
            clean_slab = assemble_tile(clean_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
            target_slab = assemble_tile(target_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
            changed_columns[window_index] = (clean_slab != target_slab).any(axis=1)
            non_air_columns = (target_slab != air_id).any(axis=1)
            del clean_slab, target_slab

            for local_x in x_starts:
                for local_z in z_starts:
                    if require_clean_coverage and tile_has_missing_clean_coverage(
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
                    if int(positive_columns[window_index, xs, zs].sum()) >= min_positive_columns:
                        positive_tiles.append(tile_key)
                        continue
                    if not non_air_columns[xs, zs].any():
                        totals["skipped_empty"] += 1
                        continue
                    # A tile that differs almost everywhere is a clean-world
                    # generation mismatch, not background worth learning from.
                    if float(changed_columns[window_index, xs, zs].mean()) > max_changed_column_ratio:
                        totals["skipped_mismatched"] += 1
                        continue
                    background_tiles.append(tile_key)

        background_count = max(min_background_per_region, math.ceil(negative_ratio * len(positive_tiles)))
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
        )
        by_window: dict[int, list[tuple[int, int, str]]] = {}
        for (window_index, local_x, local_z), kind in selected:
            by_window.setdefault(window_index, []).append((local_x, local_z, kind))

        region_samples = 0
        for window_index in sorted(by_window):
            if max_samples is not None and len(manifest) >= max_samples:
                break
            y_start = y_starts[window_index]
            clean_slab = assemble_tile(clean_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
            target_slab = assemble_tile(target_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
            for local_x, local_z, kind in by_window[window_index]:
                if max_samples is not None and len(manifest) >= max_samples:
                    break
                xs = slice(local_x, local_x + tile_x)
                zs = slice(local_z, local_z + tile_z)
                positive = positive_columns[window_index, xs, zs]
                changed = changed_columns[window_index, xs, zs]
                loss_mask = positive | ~changed
                features = build_feature_tensor(
                    clean_slab[xs, :, zs],
                    target_slab[xs, :, zs],
                    extractor,
                    y_offset=y_start,
                    feature_mode=feature_mode,
                )

                fname = f"proposal_{len(manifest):06d}.npz"
                np.savez_compressed(
                    output_dir / fname,
                    features=features.astype(np.float32),
                    weak_mask=changed.astype(np.uint8),
                    label_mask=positive.astype(np.uint8),
                    accepted_mask=positive.astype(np.uint8),
                    hard_negative_mask=np.zeros(positive.shape, dtype=np.uint8),
                    loss_mask=loss_mask.astype(np.uint8),
                    category_mask=np.zeros(positive.shape, dtype=np.int16),
                    # Size of the proposal behind each positive column, so a minimum
                    # proposal size can be applied at training time without a rebuild.
                    proposal_voxels=proposal_sizes[window_index, xs, zs],
                )
                positive_count = int(positive.sum())
                unchanged_positive = int((positive & ~changed).sum())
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
                })
                totals["positive_columns"] += positive_count
                totals["positive_unchanged_columns"] += unchanged_positive
                totals[f"{kind}_samples"] += 1
                region_samples += 1
            del clean_slab, target_slab

        elapsed = time.perf_counter() - start_time
        print(
            f"  [{region_index}/{len(usable_regions)}] {region_name}: "
            f"{proposal_stats['proposals']} proposals, {region_samples} samples "
            f"({len(manifest)} total, {elapsed:.0f}s)",
            flush=True,
        )

    # Proposal voxels are target blocks that differ from the clean world, so a
    # positive column that is unchanged means the masks are misaligned.
    positive_unchanged_ratio = (
        totals["positive_unchanged_columns"] / totals["positive_columns"] if totals["positive_columns"] else 0.0
    )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output_dir / "config.json").write_text(json.dumps({
        "feature_mode": feature_mode,
        "feature_names": feature_names_for_mode(feature_mode),
        "in_channels": len(feature_names_for_mode(feature_mode)),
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
