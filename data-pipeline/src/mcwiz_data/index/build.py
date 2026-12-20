"""Run the detector over a world and write what it finds into the index.

Both stages run the way `export-bev-proposals` and `export-voxel-proposals` run
them. What differs is what is kept: every voxel the second stage calls a
player's is stored per tile, and objects are built from the voxels afterwards
(`grouping.regroup`), across the borders of regions, where the exports cut.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from scipy import ndimage

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_features import BEVFeatureExtractor, feature_config_for
from mcwiz_data.detection.bev_proposals import load_target_world_model, non_air_lookup, predict_region_columns
from mcwiz_data.detection.bev_scanner import REGION_SIZE, assemble_tile, load_region_sections
from mcwiz_data.detection.train_voxel import load_voxel_model
from mcwiz_data.detection.voxel_proposals import (
    RARE_SEED_KINDS,
    _serving_config,
    predict_player_voxels,
    rare_seed_tiles,
)
from mcwiz_data.detection.voxel_tiles import (
    WINDOW_HEIGHT,
    WINDOWS,
    Y_MAX,
    Y_MIN,
    kind_lookup,
    outside_kind_index,
    rasterize_marked_columns,
)
from mcwiz_data.index.grouping import regroup
from mcwiz_data.index.store import (
    TILE,
    bundle_id,
    encode_bits,
    encode_kinds,
    material_ids,
    open_index,
    world_id,
)
from mcwiz_data.io.anvil import overworld_region_dir
from mcwiz_data.io.unified import BlockState


TILES_PER_REGION = REGION_SIZE // TILE


def write_tile(
    conn: sqlite3.Connection,
    world: int,
    key: tuple[int, int, int],
    player: np.ndarray | None = None,
    marked: np.ndarray | None = None,
    kinds: np.ndarray | None = None,
    rare: np.ndarray | None = None,
    judged: bool = True,
) -> None:
    """Write one tile, replacing what the index held for it.

    `player` and `rare` are `(64, 64, 64)` bool in X, Y, Z, `marked` `(64, 64)`
    bool in X, Z, and `kinds` the material id of every set voxel of `player` in
    C order. An array without a set bit is stored as NULL.
    """
    voxels = 0 if player is None else int(np.count_nonzero(player))
    conn.execute(
        "INSERT OR REPLACE INTO tile (world_id, tx, ty, tz, judged, player_voxels, marked, player, kinds, rare)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            world, *key, 1 if judged else 0, voxels,
            encode_bits(marked) if marked is not None and marked.any() else None,
            encode_bits(player) if voxels else None,
            encode_kinds(kinds) if voxels and kinds is not None else None,
            encode_bits(rare) if rare is not None and rare.any() else None,
        ),
    )


def stage1_marks(
    scores: np.ndarray,
    non_air: np.ndarray,
    threshold: float,
    min_area: int,
) -> np.ndarray:
    """`(windows, 512, 512)` bool: the columns the first stage marks, as `export-bev-proposals` would write them.

    `scores` are the probabilities per window and `non_air` says, per window,
    which columns hold a block there. A column counts when it is over the
    threshold in a window where it holds a block, and its blob (4-connected,
    columns over the threshold in any window) has at least `min_area` columns.
    """
    predicted = scores >= threshold
    labelled, count = ndimage.label(predicted.any(axis=0))
    if count == 0:
        return np.zeros_like(predicted)
    areas = np.bincount(labelled.ravel())
    kept = (areas >= min_area)[labelled] & (labelled > 0)
    return predicted & kept[None] & non_air


def _region_files(world_dir: Path, regions: Iterable[str] | None) -> list[tuple[tuple[int, int], Path]]:
    wanted = None if regions is None else {str(name).removesuffix(".mca") for name in regions}
    found = []
    for path in sorted(overworld_region_dir(world_dir).glob("r.*.*.mca")):
        parts = path.stem.split(".")
        try:
            region = (int(parts[1]), int(parts[2]))
        except (IndexError, ValueError):
            continue
        if wanted is None or path.stem in wanted:
            found.append((region, path))
    return found


def build_index(
    world_dir: str | Path,
    index_path: str | Path,
    bev_model_dir: str | Path,
    voxel_model_dir: str | Path,
    palette_path: str | Path,
    world_name: str = "world",
    marks_dir: str | Path | None = None,
    regions: Iterable[str] | None = None,
    threshold: float = 0.2,
    min_area: int = 4,
    overlap: bool = True,
    overlap_gate: float = 0.1,
    spillover_rounds: int = 4,
    batch_size: int = 4,
    device: str = "auto",
    resume: bool = False,
    group: bool = True,
) -> dict:
    """Scan the regions of a world with both stages and write tiles and objects into the index.

    `marks_dir`, a directory written by `export-bev-proposals` with the same
    model and settings, saves running the first stage again. `resume` passes
    over the regions whose column stacks the index already holds for this
    bundle. Returns counts.
    """
    world_dir = Path(world_dir)
    bev_model_dir, voxel_model_dir = Path(bev_model_dir), Path(voxel_model_dir)
    marks_dir = Path(marks_dir) if marks_dir is not None else None
    files = _region_files(world_dir, regions)
    if not files:
        raise ValueError(f"No region files under {overworld_region_dir(world_dir)}")

    voxel_model, voxel_config, device = load_voxel_model(voxel_model_dir, device=device)
    vocab, margin = _serving_config(voxel_config, voxel_model_dir)
    aliases = dict(voxel_config.get("kind_aliases") or {})
    bev_model = bev_config = None
    if marks_dir is None:
        bev_model, bev_config, _ = load_target_world_model(bev_model_dir, device)
    if str(device).startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    y_starts = [Y_MIN + w * WINDOW_HEIGHT for w in range(WINDOWS)]
    rare_kind_ids = np.array([i for i, name in enumerate(vocab) if name in RARE_SEED_KINDS], dtype=np.uint16)

    conn = open_index(index_path)
    world = world_id(conn, world_name, Y_MIN, Y_MAX)
    bundle_name = f"{bev_model_dir.name}@{threshold:g}+{voxel_model_dir.name}"
    bundle = bundle_id(conn, bundle_name, {
        "bev_model": bev_model_dir.name, "voxel_model": voxel_model_dir.name, "threshold": threshold,
        "min_area": min_area, "overlap": bool(overlap), "overlap_gate": overlap_gate,
        "spillover_rounds": spillover_rounds, "kind_aliases": aliases,
    })
    material_of = material_ids(conn, vocab)
    material_of_kind = np.array([material_of[name] for name in vocab], dtype=np.uint16)
    conn.commit()

    totals = {"regions": 0, "resumed": 0, "tiles": 0, "judged_tiles": 0, "marked_columns": 0, "player_voxels": 0}
    started = time.perf_counter()
    for number, (region, path) in enumerate(files, start=1):
        rx, rz = region
        if resume:
            done = conn.execute(
                "SELECT COUNT(*) FROM scan_column WHERE world_id = ? AND bundle_id = ? AND tx BETWEEN ? AND ?"
                " AND tz BETWEEN ? AND ?",
                (world, bundle, rx * TILES_PER_REGION, rx * TILES_PER_REGION + TILES_PER_REGION - 1,
                 rz * TILES_PER_REGION, rz * TILES_PER_REGION + TILES_PER_REGION - 1),
            ).fetchone()[0]
            if done:
                totals["resumed"] += 1
                continue
        region_started = time.perf_counter()
        scanned_at = int(time.time())
        palette = BlockPalette.load(palette_path)
        air_id = palette.get_or_add(BlockState("minecraft:air"))
        chunks = load_region_sections(path, palette)

        if marks_dir is not None:
            marks_path = marks_dir / f"{path.stem}.jsonl"
            marks = rasterize_marked_columns(marks_path, region) if marks_path.exists() else np.zeros(
                (WINDOWS, REGION_SIZE, REGION_SIZE), dtype=bool)
        else:
            extractor = BEVFeatureExtractor.from_palette(palette, config=feature_config_for(bev_config))
            scores = predict_region_columns(
                bev_model, chunks, extractor, y_starts, (TILE, WINDOW_HEIGHT, TILE), air_id, device,
                overlap=overlap, overlap_gate=overlap_gate,
            )
            lookup = non_air_lookup(palette)
            non_air = np.zeros((WINDOWS, REGION_SIZE, REGION_SIZE), dtype=bool)
            for w, y_start in enumerate(y_starts):
                if (scores[w] >= threshold).any():
                    slab = assemble_tile(chunks, 0, y_start, 0, (REGION_SIZE, WINDOW_HEIGHT, REGION_SIZE), air_id=air_id)
                    non_air[w] = lookup[slab].any(axis=1)
            marks = stage1_marks(scores, non_air, threshold, min_area)

        kind_of = kind_lookup(palette, vocab, aliases)
        per_tile = marks.reshape(WINDOWS, TILES_PER_REGION, TILE, TILES_PER_REGION, TILE).any(axis=(2, 4))
        seeds = {(int(w), int(ix) * TILE, int(iz) * TILE) for w, ix, iz in np.argwhere(per_tile)}
        initial = seeds | (rare_seed_tiles(chunks, kind_of, rare_kind_ids) if rare_kind_ids.size else set())
        player: dict[int, np.ndarray] = {}
        evaluated: set[tuple[int, int, int]] = set()
        lazy = None
        if initial:
            player, _, lazy = predict_player_voxels(
                voxel_model, chunks, kind_of, air_id, sorted(initial), margin, device,
                batch_size=batch_size, outside_index=outside_kind_index(vocab), spillover_rounds=spillover_rounds,
                region_dir=path.parent, region=region, palette=palette, vocab=vocab, aliases=aliases,
                evaluated_out=evaluated,
            )

        # A column stack is rewritten whole: what an earlier scan found there no longer counts.
        tx0, tz0 = rx * TILES_PER_REGION, rz * TILES_PER_REGION
        conn.execute(
            "DELETE FROM tile WHERE world_id = ? AND tx BETWEEN ? AND ? AND tz BETWEEN ? AND ?",
            (world, tx0, tx0 + TILES_PER_REGION - 1, tz0, tz0 + TILES_PER_REGION - 1),
        )
        region_voxels = 0
        for w, lx, lz in sorted(evaluated | seeds):
            key = (tx0 + lx // TILE, w, tz0 + lz // TILE)
            tile_marks = marks[w, lx:lx + TILE, lz:lz + TILE]
            volume = player.get(w)
            mask = None if volume is None else volume[lx:lx + TILE, :, lz:lz + TILE]
            kinds = rare = None
            if not tile_marks.any() and (mask is None or not mask.any()):
                # Nothing marked and nothing found: an absent tile of a scanned stack says the same.
                continue
            if mask is not None and mask.any():
                tile_kinds = lazy.window(w)[lx:lx + TILE, :, lz:lz + TILE]
                kinds = material_of_kind[tile_kinds[mask]]
                rare = mask & np.isin(tile_kinds, rare_kind_ids)
                region_voxels += int(mask.sum())
            write_tile(conn, world, key, player=mask, marked=tile_marks, kinds=kinds, rare=rare,
                       judged=(w, lx, lz) in evaluated)
            totals["tiles"] += 1
        present = {(cx // (TILE // 16), cz // (TILE // 16)) for cx, cz in chunks if 0 <= cx < 32 and 0 <= cz < 32}
        conn.executemany(
            "INSERT OR REPLACE INTO scan_column (world_id, tx, tz, scanned_at, bundle_id) VALUES (?, ?, ?, ?, ?)",
            [(world, tx0 + ix, tz0 + iz, scanned_at, bundle) for ix, iz in sorted(present)],
        )
        conn.execute(
            "DELETE FROM dirty_column WHERE world_id = ? AND tx BETWEEN ? AND ? AND tz BETWEEN ? AND ? AND last_at <= ?",
            (world, tx0, tx0 + TILES_PER_REGION - 1, tz0, tz0 + TILES_PER_REGION - 1, scanned_at),
        )
        conn.commit()
        totals["regions"] += 1
        totals["judged_tiles"] += len(evaluated)
        totals["marked_columns"] += int(marks.sum())
        totals["player_voxels"] += region_voxels
        print(
            f"  [{number}/{len(files)}] {path.stem}: {int(marks.sum())} marked columns, {len(evaluated)} tiles judged, "
            f"{region_voxels} player voxels ({time.perf_counter() - region_started:.1f}s)",
            flush=True,
        )
        del chunks, lazy, player

    totals["scan_seconds"] = round(time.perf_counter() - started, 1)
    if group:
        group_started = time.perf_counter()
        totals["grouping"] = regroup(conn, world)
        conn.commit()
        totals["group_seconds"] = round(time.perf_counter() - group_started, 1)
    totals["objects"] = int(conn.execute("SELECT COUNT(*) FROM object WHERE world_id = ?", (world,)).fetchone()[0])
    totals["bundle"] = bundle_name
    conn.close()
    return totals


def index_summary(index_path: str | Path) -> dict:
    """Counts of an index, per world."""
    conn = open_index(index_path, create=False)
    worlds = []
    for row in conn.execute("SELECT id, name FROM world ORDER BY id"):
        wid = int(row["id"])
        sizes = [int(r[0]) for r in conn.execute("SELECT voxels FROM object WHERE world_id = ?", (wid,))]
        worlds.append({
            "world": row["name"],
            "scanned_columns": int(conn.execute("SELECT COUNT(*) FROM scan_column WHERE world_id = ?", (wid,)).fetchone()[0]),
            "dirty_columns": int(conn.execute("SELECT COUNT(*) FROM dirty_column WHERE world_id = ?", (wid,)).fetchone()[0]),
            "tiles": int(conn.execute("SELECT COUNT(*) FROM tile WHERE world_id = ?", (wid,)).fetchone()[0]),
            "player_voxels": int(conn.execute(
                "SELECT COALESCE(SUM(player_voxels), 0) FROM tile WHERE world_id = ?", (wid,)).fetchone()[0]),
            "objects": len(sizes),
            "object_voxels": int(sum(sizes)),
            "objects_32_plus": sum(1 for size in sizes if size >= 32),
            "largest": max(sizes, default=0),
        })
    bundles = [row["name"] for row in conn.execute("SELECT name FROM bundle ORDER BY id")]
    conn.close()
    return {"worlds": worlds, "bundles": bundles}
