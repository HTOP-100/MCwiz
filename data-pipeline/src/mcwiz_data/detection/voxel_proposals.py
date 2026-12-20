"""Run the voxel model over first-stage proposals and export 3D player structures.

The first stage marks 2D columns per 64-block Y window from above. The second
stage, `voxel_model.VoxelUNet`, labels every block of a 64^3 tile (with its
context margin) as natural, generated, or placed by a player.

Rather than clipping the voxel model back to the first stage's 2D column and
Y-window masks, this module builds 26-connected 3D components directly from the
voxel model's player predictions:

- Every 64^3 tile holding a first-stage marked column is seeded, plus (by
  default) every tile containing a never-generated Overworld block
  (`RARE_SEED_KINDS`, e.g. `beacon`, `emerald_block`, `shulker_box`).
- Whenever the voxel model predicts player blocks touching a face or edge of a
  tile, neighboring 64^3 tiles (including across Y-window boundaries like Y=128)
  are evaluated in subsequent BFS spillover rounds.
- By default (`anchor=True`), a 3D component is kept when it holds at least
  `min_player_voxels` voxels and either touches (within 1 voxel, 26-connected)
  a first-stage proposal or contains a `RARE_SEED_KINDS` block. That recovers
  clipped walls, roofs, bridges, tree crowns, and Y-boundary tops while
  preventing untouched generated structures that the first stage suppressed via
  its structure channel from leaking back in.
- First-stage proposals whose masks hold fewer than `min_player_voxels`
  predicted player voxels are written to `rejected_dir`, unchanged except for
  the tag `voxel_rejected` and the `voxel_model` stats note.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from scipy import ndimage

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_proposals import MAX_MASK_VOLUME
from mcwiz_data.detection.bev_scanner import (
    REGION_SIZE,
    assemble_tile,
    load_region_chunk_subset,
    load_region_sections,
)
from mcwiz_data.detection.diff_proposals import DiffProposal, crop_mask
from mcwiz_data.detection.generated_structures import _with_mask, _write_entries
from mcwiz_data.detection.proposal_bev_pairs import decode_mask_bits_fast, iter_proposal_entries
from mcwiz_data.detection.train_bev_pairs import normalize_region_name
from mcwiz_data.detection.train_voxel import load_voxel_model
from mcwiz_data.detection.voxel_model import CLASS_PLAYER, VOXEL_CLASSES, core_view
from mcwiz_data.detection.voxel_tiles import (
    AIR_INDEX,
    CORE_SIZE,
    WINDOW_HEIGHT,
    Y_MAX,
    Y_MIN,
    check_kind_vocabulary,
    kind_lookup,
    load_kind_vocabulary,
    marked_tiles,
    outside_kind_index,
    rasterize_marked_columns,
)
from mcwiz_data.io.unified import BlockState
from mcwiz_data.io.anvil import overworld_region_dir


VOXEL_EXPORT_FORMAT = "mcwiz_voxel_proposal_export_v2"
SUMMARY_FILE = "voxel_export.json"
KEPT_TAG = "voxel_model"
RARE_SEED_TAG = "rare_block_seed"
REJECTED_TAG = "voxel_rejected"
NOTE_KEY = "voxel_model"
MIN_MARKED_COLUMNS = 1
NUM_WINDOWS = (Y_MAX - Y_MIN) // WINDOW_HEIGHT

# Block kinds (in the voxel kind vocabulary) with 0 occurrences across all 5,470 clean PepeLand 9
# tiles and all 556 PreGenMC Overworld structure tiles. Seeding a tile only asks the voxel model
# to evaluate it; the model still decides every voxel.
RARE_SEED_KINDS: frozenset[str] = frozenset({
    "beacon", "emerald_block", "diamond_block", "netherite_block", "iron_block",
    "shulker_box", "ender_chest", "enchanting_table", "respawn_anchor", "conduit",
    "lodestone", "jukebox", "crafter", "anvil", "chipped_anvil",
    "dragon_egg", "dragon_head", "player_head", "end_rod",
    "purpur_block", "purpur_pillar", "purpur_stairs", "purpur_slab",
    "end_stone", "end_stone_bricks",
    "nether_bricks", "red_nether_bricks", "nether_brick_fence",
    "quartz_block", "quartz_pillar", "smooth_quartz", "quartz_bricks",
    "scaffolding", "honey_block", "slime_block",
    "ochre_froglight", "verdant_froglight", "pearlescent_froglight",
    "shroomlight", "glowstone",
})

_COUNT_KEYS = (
    "proposals", "kept", "rejected", "voxels_before", "voxels_after", "rejected_voxels",
    "unjudged_voxels", "tiles", "seed_tiles", "rare_seed_tiles", "spillover_tiles",
    "marked_columns", "predicted_player_voxels",
)


def export_voxel_proposals(
    world_dir: str | Path,
    marks_dir: str | Path,
    model_dir: str | Path,
    palette_path: str | Path,
    output_dir: str | Path,
    regions: Iterable[str] | None = None,
    min_player_voxels: int = 4,
    rejected_dir: str | Path | None = None,
    batch_size: int = 4,
    device: str = "auto",
    resume: bool = False,
    spillover_rounds: int = 4,
    seed_rare_blocks: bool = True,
    anchor: bool = True,
    max_component_x: int = 128,
    max_component_z: int = 128,
) -> dict:
    """Run the voxel model over a world seeded by `marks_dir` and write per-region proposal files.

    Every region file in `marks_dir` (or the named `regions`) gets an output
    file, an empty one when nothing is kept, and likewise in `rejected_dir`. A
    region whose world `.mca` file is missing while its marks file is non-empty
    is passed over and gets no output file, so a missing file always means "not
    judged". `resume` keeps regions listed in `voxel_export.json` whose output
    files exist. Returns the summary written to `output_dir/voxel_export.json`.
    """
    world_dir = Path(world_dir)
    marks_dir = Path(marks_dir)
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    rejected_dir = Path(rejected_dir) if rejected_dir is not None else None
    min_player_voxels = int(min_player_voxels)
    spillover_rounds = int(spillover_rounds)
    if min_player_voxels < 1:
        raise ValueError("min_player_voxels must be at least 1")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be at least 1")
    if spillover_rounds < 0:
        raise ValueError("spillover_rounds must be non-negative")
    if output_dir.resolve() == marks_dir.resolve():
        raise ValueError("output_dir must differ from marks_dir")
    if rejected_dir is not None and rejected_dir.resolve() in {marks_dir.resolve(), output_dir.resolve()}:
        raise ValueError("rejected_dir must differ from marks_dir and output_dir")

    files, without_marks = _marks_files(marks_dir, regions)
    if not files:
        raise ValueError(f"No marks files under {marks_dir}")

    model, config, device = load_voxel_model(model_dir, device=device)
    model.eval()
    vocab, margin = _serving_config(config, model_dir)
    aliases = dict(config.get("kind_aliases") or {})
    if str(device).startswith("cuda"):
        # Every full batch has the same shape, so the fastest convolution algorithm is picked once.
        torch.backends.cudnn.benchmark = True
    palette = BlockPalette.load(palette_path)
    air_id = palette.get_or_add(BlockState("minecraft:air"))
    model_name = model_dir.name

    output_dir.mkdir(parents=True, exist_ok=True)
    if rejected_dir is not None:
        rejected_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / SUMMARY_FILE
    per_region: dict[str, dict] = {}
    if resume and summary_path.exists():
        per_region = dict(json.loads(summary_path.read_text()).get("per_region") or {})

    tasks = []
    resumed = 0
    without_world: list[str] = []
    for name, path in files.items():
        out_path = output_dir / path.name
        rejected_path = rejected_dir / path.name if rejected_dir is not None else None
        if resume and name in per_region and out_path.exists() and (rejected_path is None or rejected_path.exists()):
            resumed += 1
            continue
        region_path = overworld_region_dir(world_dir) / f"{name}.mca"
        if path.stat().st_size > 0 and not region_path.exists():
            without_world.append(name)
            continue
        parts = name.split(".")
        tasks.append({
            "name": name,
            "region": (int(parts[1]), int(parts[2])),
            "marks_path": path,
            "region_path": region_path,
            "out_path": out_path,
            "rejected_path": rejected_path,
        })

    def build_summary() -> dict:
        done = {name: stats for name, stats in per_region.items() if name in files}
        summary = {
            "format": VOXEL_EXPORT_FORMAT,
            "model_dir": str(model_dir),
            "model": model_name,
            "world_dir": str(world_dir),
            "marks_dir": str(marks_dir),
            "palette_path": str(palette_path),
            "rejected_dir": str(rejected_dir) if rejected_dir is not None else None,
            "verdict": "argmax_player_on_non_air",
            "min_player_voxels": min_player_voxels,
            "min_marked_columns": MIN_MARKED_COLUMNS,
            "spillover_rounds": spillover_rounds,
            "seed_rare_blocks": bool(seed_rare_blocks),
            "anchor": bool(anchor),
            "margin": margin,
            "core_shape": [CORE_SIZE] * 3,
            "device": str(device),
            "batch_size": int(batch_size),
            "regions": len(done),
            "regions_with_proposals": sum(1 for stats in done.values() if stats["kept"] > 0),
            "resumed_regions": resumed,
            "regions_without_world": sorted(without_world),
            "regions_without_marks": sorted(without_marks),
        }
        for key in _COUNT_KEYS:
            summary[key] = sum(int(stats.get(key, 0)) for stats in done.values())
        summary["seconds"] = round(sum(float(stats["seconds"]) for stats in done.values()), 2)
        # Keep entries of regions outside this run so a partial rerun does not forget them.
        summary["per_region"] = dict(sorted(per_region.items()))
        return summary

    print(
        f"Exporting {len(tasks)} regions with {model_name} on {device} "
        f"(spillover={spillover_rounds}, rare_seeds={seed_rare_blocks}, anchor={anchor})"
        + (f" ({resumed} already done)" if resumed else "")
        + (f"; {len(without_world)} without a world region passed over" if without_world else ""),
        flush=True,
    )
    for index, task in enumerate(tasks, start=1):
        stats = _export_region(
            task, model, device, palette, air_id, vocab, margin, aliases,
            batch_size=int(batch_size), min_player_voxels=min_player_voxels,
            model_name=model_name, spillover_rounds=spillover_rounds,
            seed_rare_blocks=seed_rare_blocks, anchor=anchor,
            max_component_x=int(max_component_x), max_component_z=int(max_component_z),
        )
        per_region[task["name"]] = stats
        summary_path.write_text(json.dumps(build_summary(), indent=2))
        print(
            f"  [{index}/{len(tasks)}] {task['name']}: kept {stats['kept']} (from {stats['proposals']} S1, "
            f"{stats['rejected']} rejected), {stats['voxels_after']} voxels "
            f"(S1 had {stats['voxels_before']}), {stats['tiles']} tiles "
            f"(+{stats['rare_seed_tiles']} rare, +{stats['spillover_tiles']} spill) ({stats['seconds']:.1f}s)",
            flush=True,
        )

    summary = build_summary()
    summary_path.write_text(json.dumps(summary, indent=2))
    summary["output_dir"] = str(output_dir)
    print(
        f"Kept {summary['kept']} proposals (from {summary['proposals']} S1) with {summary['voxels_after']} voxels "
        f"(S1 had {summary['voxels_before']}) across {summary['tiles']} tiles in {summary['regions']} regions",
        flush=True,
    )
    return summary


def _marks_files(marks_dir: Path, regions: Iterable[str] | None) -> tuple[dict[str, Path], list[str]]:
    """The marks files by region name (`r.X.Z`), sorted, and the named regions that have none."""
    files: dict[str, Path] = {}
    for path in sorted(marks_dir.glob("r.*.*.jsonl")):
        parts = path.stem.split(".")
        if len(parts) != 3:
            continue
        try:
            int(parts[1]), int(parts[2])
        except ValueError:
            continue
        files[path.stem] = path
    if regions is None:
        return files, []
    wanted = {normalize_region_name(str(name).removesuffix(".jsonl")) for name in regions}
    return {name: path for name, path in files.items() if name in wanted}, sorted(wanted - set(files))


def _serving_config(config: dict, model_dir: Path) -> tuple[list[str], int]:
    """The kind vocabulary and the margin a model must be served with, checked against what this module cuts."""
    if tuple(config.get("classes") or ()) != VOXEL_CLASSES:
        raise ValueError(f"{model_dir} predicts the classes {config.get('classes')}, expected {list(VOXEL_CLASSES)}")
    vocab = config.get("vocab")
    if vocab is None:
        raise ValueError(f"{model_dir} names no kind vocabulary; a voxel model must be served with the one it learned")
    vocab = load_kind_vocabulary(vocab) if isinstance(vocab, str) else check_kind_vocabulary(vocab)
    core_shape = [int(side) for side in config.get("core_shape") or ()]
    if core_shape != [CORE_SIZE] * 3:
        raise ValueError(
            f"{model_dir} was trained on cores of {core_shape}; the first stage marks tiles of {[CORE_SIZE] * 3}"
        )
    margin = int(config["margin"])
    if margin < 0:
        raise ValueError(f"{model_dir} has a negative margin {margin}")
    return vocab, margin


def _export_region(
    task: dict,
    model: torch.nn.Module,
    device: str,
    palette: BlockPalette,
    air_id: int,
    vocab: Sequence[str],
    margin: int,
    aliases: dict[str, str],
    batch_size: int,
    min_player_voxels: int,
    model_name: str,
    spillover_rounds: int,
    seed_rare_blocks: bool,
    anchor: bool,
    max_component_x: int,
    max_component_z: int,
) -> dict:
    """Predict player voxels for one region, grow 3D proposals, and write output files."""
    started = time.perf_counter()
    region = tuple(task["region"])
    entries = list(iter_proposal_entries(task["marks_path"]))
    marks = rasterize_marked_columns(task["marks_path"], region)
    seed_tiles = [(int(t[0]), int(t[1]), int(t[2])) for t in marked_tiles(marks, MIN_MARKED_COLUMNS)]
    seed_set = set(seed_tiles)
    rare_tiles: set[tuple[int, int, int]] = set()
    extra_rare_tiles: set[tuple[int, int, int]] = set()
    spillover_tiles = 0
    total_tiles = 0
    player: dict[int, np.ndarray] = {}
    rare_by_window: dict[int, np.ndarray] | None = None

    need_chunks = bool(seed_set) or (seed_rare_blocks and Path(task["region_path"]).exists())
    if need_chunks:
        chunks = load_region_sections(task["region_path"], palette)
        # Loading can grow the palette, so the lookup table is built afterwards.
        kind_of = kind_lookup(palette, vocab, aliases)
        rare_kind_ids = _rare_kind_indices(vocab) if seed_rare_blocks else np.empty(0, dtype=np.uint16)
        if seed_rare_blocks and rare_kind_ids.size > 0:
            rare_tiles = rare_seed_tiles(chunks, kind_of, rare_kind_ids)
            extra_rare_tiles = rare_tiles - seed_set
        initial_tiles = sorted(seed_set | rare_tiles) if extra_rare_tiles else seed_tiles
        if initial_tiles:
            player, total_tiles, lazy_kinds = predict_player_voxels(
                model, chunks, kind_of, air_id, initial_tiles, margin, device,
                batch_size=batch_size, outside_index=outside_kind_index(vocab),
                spillover_rounds=spillover_rounds,
                region_dir=Path(task["region_path"]).parent,
                region=region,
                palette=palette,
                vocab=vocab,
                aliases=aliases,
            )
            spillover_tiles = total_tiles - len(initial_tiles)
            if seed_rare_blocks and rare_kind_ids.size > 0:
                rare_by_window = {
                    window: np.isin(lazy_kinds.window(window), rare_kind_ids)
                    for window, vol in player.items()
                    if vol.any()
                }
            del lazy_kinds
        del chunks

    kept, rejected, stats = grow_proposals(
        entries, region, player,
        rare_by_window=rare_by_window,
        min_player_voxels=min_player_voxels,
        anchor=anchor,
        max_component_x=max_component_x,
        max_component_z=max_component_z,
        id_prefix=f"voxel-{model_name}",
        model_name=model_name,
        extra_tags=_region_split_tags(entries),
    )
    _write_entries(Path(task["out_path"]), kept)
    if task["rejected_path"] is not None:
        _write_entries(Path(task["rejected_path"]), rejected)
    stats["tiles"] = total_tiles
    stats["seed_tiles"] = len(seed_set)
    stats["rare_seed_tiles"] = len(extra_rare_tiles)
    stats["spillover_tiles"] = spillover_tiles
    stats["marked_columns"] = int(marks.sum())
    stats["predicted_player_voxels"] = sum(int(volume.sum()) for volume in player.values())
    stats["seconds"] = round(time.perf_counter() - started, 2)
    return stats


def _rare_kind_indices(vocab: Sequence[str], rare_kinds: frozenset[str] = RARE_SEED_KINDS) -> np.ndarray:
    return np.array([index for index, name in enumerate(vocab) if name in rare_kinds], dtype=np.uint16)


def rare_seed_tiles(
    chunks: dict,
    kind_of: np.ndarray,
    rare_kind_ids: np.ndarray,
) -> set[tuple[int, int, int]]:
    """Every `(window, local_x, local_z)` 64^3 tile containing at least one rare player-only block."""
    if rare_kind_ids.size == 0 or not chunks:
        return set()
    is_rare_block = np.isin(kind_of, rare_kind_ids)
    if not is_rare_block.any():
        return set()
    tiles: set[tuple[int, int, int]] = set()
    min_sy = Y_MIN // 16
    max_sy = Y_MAX // 16
    chunks_per_tile = CORE_SIZE // 16
    sections_per_window = WINDOW_HEIGHT // 16
    for (cx, cz), sections in chunks.items():
        if not (0 <= cx < 32 and 0 <= cz < 32):
            continue
        local_x = (cx // chunks_per_tile) * CORE_SIZE
        local_z = (cz // chunks_per_tile) * CORE_SIZE
        for sy, section in sections.items():
            if not (min_sy <= sy < max_sy):
                continue
            window = (sy - min_sy) // sections_per_window
            key = (window, local_x, local_z)
            if key not in tiles and is_rare_block[section].any():
                tiles.add(key)
    return tiles


class _LazyRegionKinds:
    """Assembles each 64-row Y window of a region into `uint16` kind indices on first use.

    When `region_dir`, `region`, `palette`, and `vocab` are supplied, tile margins
    that cross an X/Z region boundary are populated lazily from the adjacent `.mca`
    region's border chunks instead of `<outside>`, preventing region-edge slicing of
    dungeons, cliffs, and structures. Missing neighbour regions/chunks keep `outside_index`.
    """

    def __init__(
        self,
        chunks: dict,
        kind_of: np.ndarray,
        air_id: int,
        *,
        region_dir: Path | None = None,
        region: tuple[int, int] | None = None,
        palette: BlockPalette | None = None,
        vocab: Sequence[str] | None = None,
        aliases: Mapping[str, str] | None = None,
    ) -> None:
        self._chunks = chunks
        self._kind_of = kind_of
        self._air_id = air_id
        self._windows: dict[int, np.ndarray] = {}
        self._region_dir = Path(region_dir) if region_dir is not None else None
        self._region = region
        self._palette = palette
        self._vocab = vocab
        self._aliases = aliases
        self._neighbor_chunks: dict[tuple[int, int], dict[int, np.ndarray] | None] = {}

    def window(self, window: int) -> np.ndarray:
        if window not in self._windows:
            ids = assemble_tile(
                self._chunks, 0, Y_MIN + window * WINDOW_HEIGHT, 0,
                (REGION_SIZE, WINDOW_HEIGHT, REGION_SIZE), air_id=self._air_id,
            )
            self._windows[window] = self._kind_of[ids]
        return self._windows[window]

    def _fill_neighbor_margin(
        self,
        tile: np.ndarray,
        local_x0: int,
        world_y0: int,
        local_z0: int,
        side: int,
    ) -> None:
        if self._region_dir is None or self._region is None or self._palette is None or self._vocab is None:
            return
        rx, rz = self._region
        local_x1 = local_x0 + side
        local_z1 = local_z0 + side
        cx0, cx1 = local_x0 // 16, (local_x1 - 1) // 16
        cz0, cz1 = local_z0 // 16, (local_z1 - 1) // 16

        needed_by_region: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        outside_coords: list[tuple[int, int]] = []
        for lcx in range(cx0, cx1 + 1):
            for lcz in range(cz0, cz1 + 1):
                if 0 <= lcx < 32 and 0 <= lcz < 32:
                    continue
                outside_coords.append((lcx, lcz))
                if (lcx, lcz) not in self._neighbor_chunks:
                    nrx = rx + (lcx // 32)
                    nrz = rz + (lcz // 32)
                    needed_by_region.setdefault((nrx, nrz), []).append((lcx, lcz, lcx % 32, lcz % 32))

        if needed_by_region:
            before_size = len(self._palette.id_to_block)
            for (nrx, nrz), entries in needed_by_region.items():
                mca = self._region_dir / f"r.{nrx}.{nrz}.mca"
                loaded = load_region_chunk_subset(mca, self._palette, [(ncx, ncz) for _, _, ncx, ncz in entries])
                for lcx, lcz, ncx, ncz in entries:
                    self._neighbor_chunks[(lcx, lcz)] = loaded.get((ncx, ncz))
            if len(self._palette.id_to_block) > before_size:
                self._kind_of = kind_lookup(self._palette, self._vocab, self._aliases)

        y_lo = max(world_y0, Y_MIN)
        y_hi = min(world_y0 + side, Y_MAX)
        if y_lo >= y_hi:
            return
        sy0 = y_lo // 16
        sy1 = (y_hi - 1) // 16

        for lcx, lcz in outside_coords:
            sections = self._neighbor_chunks.get((lcx, lcz))
            if sections is None:
                continue
            bx0 = lcx * 16
            bz0 = lcz * 16
            sx0 = max(local_x0, bx0)
            sx1 = min(local_x1, bx0 + 16)
            sz0 = max(local_z0, bz0)
            sz1 = min(local_z1, bz0 + 16)
            tx0, tx1 = sx0 - local_x0, sx1 - local_x0
            tz0, tz1 = sz0 - local_z0, sz1 - local_z0
            for sy in range(sy0, sy1 + 1):
                by0 = sy * 16
                wy0 = max(y_lo, by0)
                wy1 = min(y_hi, by0 + 16)
                ty0, ty1 = wy0 - world_y0, wy1 - world_y0
                sec = sections.get(sy)
                if sec is None:
                    tile[tx0:tx1, ty0:ty1, tz0:tz1] = AIR_INDEX
                else:
                    tile[tx0:tx1, ty0:ty1, tz0:tz1] = self._kind_of[
                        sec[sx0 - bx0 : sx1 - bx0, wy0 - by0 : wy1 - by0, sz0 - bz0 : sz1 - bz0]
                    ]

    def cut(
        self,
        window: int,
        local_x: int,
        local_z: int,
        margin: int,
        outside_index: int = AIR_INDEX,
    ) -> np.ndarray:
        """Cut one tile with its margin, reading neighbour region border chunks when available."""
        side = CORE_SIZE + 2 * margin
        tile = np.full((side,) * 3, outside_index, dtype=np.uint16)
        local_x0 = local_x - margin
        local_z0 = local_z - margin
        x0, x1 = max(local_x0, 0), min(local_x + CORE_SIZE + margin, REGION_SIZE)
        z0, z1 = max(local_z0, 0), min(local_z + CORE_SIZE + margin, REGION_SIZE)
        dx, dz = x0 - local_x0, z0 - local_z0
        tile_row0 = window * WINDOW_HEIGHT - margin
        tile_row1 = tile_row0 + side
        first_w = max(0, tile_row0 // WINDOW_HEIGHT)
        last_w = min(NUM_WINDOWS, (tile_row1 - 1) // WINDOW_HEIGHT + 1)
        for ww in range(first_w, last_w):
            w0 = ww * WINDOW_HEIGHT
            w1 = w0 + WINDOW_HEIGHT
            lo = max(tile_row0, w0)
            hi = min(tile_row1, w1)
            if lo < hi:
                tile[dx:dx + x1 - x0, lo - tile_row0:hi - tile_row0, dz:dz + z1 - z0] = self.window(ww)[
                    x0:x1, lo - w0:hi - w0, z0:z1
                ]
        if local_x0 < 0 or local_x0 + side > REGION_SIZE or local_z0 < 0 or local_z0 + side > REGION_SIZE:
            self._fill_neighbor_margin(tile, local_x0, Y_MIN + tile_row0, local_z0, side)
        return tile


def predict_player_voxels(
    model: torch.nn.Module,
    chunks: dict,
    kind_of: np.ndarray,
    air_id: int,
    tiles: Sequence[tuple[int, ...]],
    margin: int,
    device: str,
    batch_size: int = 4,
    outside_index: int = AIR_INDEX,
    spillover_rounds: int = 4,
    region_dir: Path | None = None,
    region: tuple[int, int] | None = None,
    palette: BlockPalette | None = None,
    vocab: Sequence[str] | None = None,
    aliases: Mapping[str, str] | None = None,
    evaluated_out: set[tuple[int, int, int]] | None = None,
) -> tuple[dict[int, np.ndarray], int, _LazyRegionKinds]:
    """Predict player voxels on `tiles` and BFS-spill across faces/edges into adjacent 64^3 tiles.

    Air is never called a player's. Returns `(player_by_window, total_tiles_evaluated, lazy_kinds)`.
    `evaluated_out`, when given, receives the `(window, local_x, local_z)` of every tile the model
    looked at, for a caller that records which tiles were judged.
    """
    lazy = _LazyRegionKinds(
        chunks, kind_of, air_id,
        region_dir=region_dir, region=region, palette=palette, vocab=vocab, aliases=aliases,
    )
    player: dict[int, np.ndarray] = {}
    evaluated: set[tuple[int, int, int]] = set()
    device_type = torch.device(device).type
    use_amp = device_type == "cuda"
    use_world_y = bool(getattr(model, "use_world_y", False))
    core = (slice(margin, margin + CORE_SIZE),) * 3

    def run_batch(tile_keys: list[tuple[int, int, int]]) -> list[tuple[tuple[int, int, int], np.ndarray]]:
        results: list[tuple[tuple[int, int, int], np.ndarray]] = []
        pending: list[tuple[int, int, int, np.ndarray]] = []

        def flush() -> None:
            if not pending:
                return
            # The model reads kinds as int64 itself; int32 halves what goes to the device.
            batch = torch.from_numpy(np.stack([kinds for *_, kinds in pending]).astype(np.int32)).to(device)
            world_y = (
                torch.tensor([Y_MIN + window * WINDOW_HEIGHT - margin for window, *_ in pending], dtype=torch.float32, device=device)
                if use_world_y
                else None
            )
            with torch.no_grad(), torch.autocast(device_type=device_type, enabled=use_amp):
                logits = model(batch, world_y) if world_y is not None else model(batch)
            called = (core_view(logits, margin).argmax(dim=1) == CLASS_PLAYER).cpu().numpy()
            for (window, local_x, local_z, kinds), tile_called in zip(pending, called):
                mask = tile_called & (kinds[core] != AIR_INDEX)
                vol = player.get(window)
                if vol is None:
                    vol = np.zeros((REGION_SIZE, WINDOW_HEIGHT, REGION_SIZE), dtype=bool)
                    player[window] = vol
                vol[local_x:local_x + CORE_SIZE, :, local_z:local_z + CORE_SIZE] = mask
                results.append(((window, local_x, local_z), mask))
            pending.clear()

        for window, local_x, local_z in tile_keys:
            evaluated.add((window, local_x, local_z))
            pending.append((window, local_x, local_z, lazy.cut(window, local_x, local_z, margin, outside_index=outside_index)))
            if len(pending) >= batch_size:
                flush()
        flush()
        return results

    frontier = sorted({(int(tile[0]), int(tile[1]), int(tile[2])) for tile in tiles})
    if not frontier:
        return player, 0, lazy
    last_results = run_batch(frontier)

    for _round in range(spillover_rounds):
        next_frontier: set[tuple[int, int, int]] = set()
        for (window, local_x, local_z), mask in last_results:
            if not mask.any():
                continue
            for dw in (-1, 0, 1):
                sy = 0 if dw == -1 else (CORE_SIZE - 1 if dw == 1 else slice(None))
                for dx in (-1, 0, 1):
                    sx = 0 if dx == -1 else (CORE_SIZE - 1 if dx == 1 else slice(None))
                    for dz in (-1, 0, 1):
                        if (dw == 0 and dx == 0 and dz == 0) or (abs(dw) + abs(dx) + abs(dz) > 2):
                            continue
                        sz = 0 if dz == -1 else (CORE_SIZE - 1 if dz == 1 else slice(None))
                        nw = window + dw
                        ntx = local_x + dx * CORE_SIZE
                        ntz = local_z + dz * CORE_SIZE
                        if 0 <= nw < NUM_WINDOWS and 0 <= ntx < REGION_SIZE and 0 <= ntz < REGION_SIZE:
                            key = (nw, ntx, ntz)
                            if key not in evaluated and mask[sx, sy, sz].any():
                                next_frontier.add(key)
        if not next_frontier:
            break
        last_results = run_batch(sorted(next_frontier))

    if evaluated_out is not None:
        evaluated_out.update(evaluated)
    return player, len(evaluated), lazy


def _kept_unjudged_entry(entry: dict, mask: np.ndarray, entry_id: str, note: dict) -> dict:
    result = _with_mask(entry, mask, entry_id=entry_id, tags=[KEPT_TAG], note=note)
    stats = dict(result["stats"])
    previous = entry.get("stats") or {}
    if "structure_filter" in previous:
        stats["structure_filter"] = previous["structure_filter"]
    else:
        stats.pop("structure_filter", None)
    stats[NOTE_KEY] = note
    result["stats"] = stats
    return result


def _rejected_entry(entry: dict, note: dict) -> dict:
    """The first-stage proposal unchanged except for the tag `voxel_rejected` and the stats note."""
    result = dict(entry)
    result["tags"] = list(entry.get("tags") or []) + [REJECTED_TAG]
    stats = dict(entry.get("stats") or {})
    stats[NOTE_KEY] = note
    result["stats"] = stats
    return result


def _region_split_tags(entries: Sequence[dict]) -> list[str]:
    """Preserve region-level split tags (`held_out` / `train_region`) carried by Stage-1 entries."""
    tags: list[str] = []
    for candidate in ("held_out", "train_region"):
        if any(candidate in (entry.get("tags") or ()) for entry in entries):
            tags.append(candidate)
    return tags


def _dilate_26(mask: np.ndarray) -> np.ndarray:
    """1-voxel 26-connected dilation via three separable 1D passes."""
    out = mask.copy()
    if out.shape[0] > 1:
        tmp = out.copy()
        out[1:, :, :] |= tmp[:-1, :, :]
        out[:-1, :, :] |= tmp[1:, :, :]
    if out.shape[1] > 1:
        tmp = out.copy()
        out[:, 1:, :] |= tmp[:, :-1, :]
        out[:, :-1, :] |= tmp[:, 1:, :]
    if out.shape[2] > 1:
        tmp = out.copy()
        out[:, :, 1:] |= tmp[:, :, :-1]
        out[:, :, :-1] |= tmp[:, :, 1:]
    return out


def grow_proposals(
    entries: Iterable[dict],
    region: tuple[int, int],
    player: dict[int, np.ndarray],
    rare_by_window: dict[int, np.ndarray] | None = None,
    min_player_voxels: int = 4,
    anchor: bool = True,
    max_component_x: int = 128,
    max_component_z: int = 128,
    id_prefix: str = "voxel",
    model_name: str = "",
    extra_tags: Sequence[str] = (),
) -> tuple[list[dict], list[dict], dict]:
    """Build 3D connected proposals directly from `player` without clipping to Stage-1's 2D mask.

    Every 26-connected 3D component of `player` with at least `min_player_voxels`
    voxels is kept when `anchor=False`, or when `anchor=True` and the component
    either touches (within 1 voxel, 26-connected) a Stage-1 proposal mask inside
    the region or contains at least one rare player-only block (`rare_by_window`).

    Stage-1 entries whose mask holds fewer than `min_player_voxels` player (plus
    unjudged outside-region) voxels are returned in `rejected`. Any unjudged
    voxels outside the region from kept Stage-1 entries are preserved.
    """
    world_x0, world_z0 = region[0] * REGION_SIZE, region[1] * REGION_SIZE
    height = Y_MAX - Y_MIN
    kept: list[dict] = []
    rejected: list[dict] = []
    stats = {key: 0 for key in ("proposals", "kept", "rejected", "voxels_before", "voxels_after",
                                 "rejected_voxels", "unjudged_voxels")}

    active_windows = sorted(w for w, vol in player.items() if vol.any())
    s1_by_window = {w: np.zeros((REGION_SIZE, WINDOW_HEIGHT, REGION_SIZE), dtype=bool) for w in active_windows}

    for entry in entries:
        origin, dims = entry["origin"], entry["dimensions"]
        width, mask_height, length = int(dims["width"]), int(dims["height"]), int(dims["length"])
        mask = decode_mask_bits_fast(str(entry["mask_bits_base64"]), (width, mask_height, length))
        local_x = int(origin["x"]) - world_x0
        local_y = int(origin["y"]) - Y_MIN
        local_z = int(origin["z"]) - world_z0
        a0, a1 = max(-local_x, 0), min(REGION_SIZE - local_x, width)
        b0, b1 = max(-local_z, 0), min(REGION_SIZE - local_z, length)
        c0, c1 = max(-local_y, 0), min(height - local_y, mask_height)

        inside = np.zeros(mask.shape, dtype=bool)
        called_count = 0
        if a0 < a1 and b0 < b1 and c0 < c1:
            inside[a0:a1, c0:c1, b0:b1] = mask[a0:a1, c0:c1, b0:b1]
            for window in range((local_y + c0) // WINDOW_HEIGHT, (local_y + c1 - 1) // WINDOW_HEIGHT + 1):
                r0 = max(window * WINDOW_HEIGHT - local_y, c0)
                r1 = min((window + 1) * WINDOW_HEIGHT - local_y, c1)
                if r0 >= r1:
                    continue
                y0 = local_y + r0 - window * WINDOW_HEIGHT
                sub_mask = mask[a0:a1, r0:r1, b0:b1]
                s1_vol = s1_by_window.get(window)
                if s1_vol is not None:
                    s1_vol[local_x + a0:local_x + a1, y0:y0 + r1 - r0, local_z + b0:local_z + b1] |= sub_mask
                volume = player.get(window)
                if volume is not None:
                    called_count += int(
                        (sub_mask & volume[local_x + a0:local_x + a1, y0:y0 + r1 - r0, local_z + b0:local_z + b1]).sum()
                    )

        outside = mask & ~inside
        before = int(mask.sum())
        outside_count = int(outside.sum())
        after = called_count + outside_count
        note = {
            "model": model_name,
            "voxels_before": before,
            "voxels_after": after,
            "player_voxels": called_count,
            "unjudged_voxels": outside_count,
            "min_player_voxels": int(min_player_voxels),
        }
        stats["proposals"] += 1
        stats["voxels_before"] += before
        stats["unjudged_voxels"] += outside_count
        if after < min_player_voxels:
            rejected.append(_rejected_entry(entry, note))
            stats["rejected"] += 1
            stats["rejected_voxels"] += before
        elif outside_count > 0:
            kept.append(_kept_unjudged_entry(entry, outside, f"{entry['id']}-unjudged", note))
            stats["kept"] += 1
            stats["voxels_after"] += outside_count

    if not active_windows:
        return kept, rejected, stats

    w0, w1 = active_windows[0], active_windows[-1]
    span_y = (w1 - w0 + 1) * WINDOW_HEIGHT
    y_base = Y_MIN + w0 * WINDOW_HEIGHT
    full = np.zeros((REGION_SIZE, span_y, REGION_SIZE), dtype=bool)
    for w in active_windows:
        full[:, (w - w0) * WINDOW_HEIGHT:(w - w0 + 1) * WINDOW_HEIGHT, :] = player[w]

    xs = np.where(full.any(axis=(1, 2)))[0]
    ys = np.where(full.any(axis=(0, 2)))[0]
    zs = np.where(full.any(axis=(0, 1)))[0]
    if xs.size == 0 or ys.size == 0 or zs.size == 0:
        return kept, rejected, stats

    x_lo, x_hi = int(xs[0]), int(xs[-1]) + 1
    y_lo, y_hi = int(ys[0]), int(ys[-1]) + 1
    z_lo, z_hi = int(zs[0]), int(zs[-1]) + 1
    sub_player = full[x_lo:x_hi, y_lo:y_hi, z_lo:z_hi]
    del full

    labeled, count = ndimage.label(sub_player, structure=np.ones((3, 3, 3), dtype=np.int8))
    if count == 0:
        return kept, rejected, stats

    counts = np.bincount(labeled.ravel())

    px0, px1 = max(x_lo - 1, 0), min(x_hi + 1, REGION_SIZE)
    py0, py1 = max(y_lo - 1, 0), min(y_hi + 1, span_y)
    pz0, pz1 = max(z_lo - 1, 0), min(z_hi + 1, REGION_SIZE)
    s1_padded = np.zeros((px1 - px0, py1 - py0, pz1 - pz0), dtype=bool)
    for w in active_windows:
        wy0, wy1 = (w - w0) * WINDOW_HEIGHT, (w - w0 + 1) * WINDOW_HEIGHT
        lo, hi = max(py0, wy0), min(py1, wy1)
        if lo < hi:
            s1_padded[:, lo - py0:hi - py0, :] = s1_by_window[w][px0:px1, lo - wy0:hi - wy0, pz0:pz1]
    s1_dilated = _dilate_26(s1_padded)
    s1_anchor_sub = s1_dilated[
        x_lo - px0:x_hi - px0,
        y_lo - py0:y_hi - py0,
        z_lo - pz0:z_hi - pz0,
    ]
    del s1_padded, s1_dilated

    s1_hit = np.zeros(count + 1, dtype=bool)
    s1_hit[np.unique(labeled[s1_anchor_sub & sub_player])] = True
    s1_hit[0] = False

    rare_hit = np.zeros(count + 1, dtype=bool)
    if rare_by_window:
        rare_sub = np.zeros_like(sub_player)
        for w in active_windows:
            rare_vol = rare_by_window.get(w)
            if rare_vol is None:
                continue
            wy0, wy1 = (w - w0) * WINDOW_HEIGHT, (w - w0 + 1) * WINDOW_HEIGHT
            lo, hi = max(y_lo, wy0), min(y_hi, wy1)
            if lo < hi:
                rare_sub[:, lo - y_lo:hi - y_lo, :] = rare_vol[x_lo:x_hi, lo - wy0:hi - wy0, z_lo:z_hi]
        rare_hit[np.unique(labeled[rare_sub & sub_player])] = True
        rare_hit[0] = False
        del rare_sub

    slices = ndimage.find_objects(labeled)
    comp_index = 0
    for label_id, comp_slices in enumerate(slices, start=1):
        if comp_slices is None:
            continue
        comp_voxels = int(counts[label_id])
        if comp_voxels < min_player_voxels:
            continue
        hit_s1 = bool(s1_hit[label_id])
        hit_rare = bool(rare_hit[label_id])
        if anchor and not (hit_s1 or hit_rare):
            continue

        xs_c, ys_c, zs_c = comp_slices
        comp_mask = labeled[xs_c, ys_c, zs_c] == label_id
        comp_x0 = x_lo + xs_c.start
        comp_y0 = y_base + y_lo + ys_c.start
        comp_z0 = z_lo + zs_c.start

        if hit_s1 and hit_rare:
            seeded_by = "stage1+rare_block"
        elif hit_s1:
            seeded_by = "stage1"
        elif hit_rare:
            seeded_by = "rare_block"
        else:
            seeded_by = "unanchored"

        parts: list[tuple[int, int, np.ndarray]] = []
        if comp_mask.size <= MAX_MASK_VOLUME:
            parts.append((0, 0, comp_mask))
        else:
            cw, _ch, cl = comp_mask.shape
            for px in range(0, cw, max_component_x):
                for pz in range(0, cl, max_component_z):
                    sub = comp_mask[px:min(px + max_component_x, cw), :, pz:min(pz + max_component_z, cl)]
                    if sub.any():
                        parts.append((px, pz, sub))

        parent_id = f"{id_prefix}-r{region[0]}.{region[1]}-v{comp_index:04d}"
        comp_index += 1
        tags = list(extra_tags) + [KEPT_TAG]
        if hit_rare and not hit_s1:
            tags.append(RARE_SEED_TAG)

        for part_index, (px, pz, part_mask) in enumerate(parts):
            cropped, (ox, oy, oz) = crop_mask(part_mask)
            if cropped is None:
                continue
            if cropped.size > MAX_MASK_VOLUME:
                raise ValueError(
                    f"Mask of {cropped.shape} exceeds the plugin limit of {MAX_MASK_VOLUME} voxels; "
                    "lower max_component_x / max_component_z"
                )
            origin = (world_x0 + comp_x0 + px + ox, comp_y0 + oy, world_z0 + comp_z0 + pz + oz)
            part_voxels = int(cropped.sum())
            y_win_lo = (origin[1] - Y_MIN) // WINDOW_HEIGHT
            y_win_hi = (origin[1] + cropped.shape[1] - 1 - Y_MIN) // WINDOW_HEIGHT
            note = {
                "model": model_name,
                "voxels_after": part_voxels,
                "player_voxels": part_voxels,
                "component_voxels": comp_voxels,
                "unjudged_voxels": 0,
                "min_player_voxels": int(min_player_voxels),
                "seeded_by": seeded_by,
            }
            proposal = DiffProposal(
                id=parent_id if len(parts) == 1 else f"{parent_id}-p{part_index}",
                parent_id=None if len(parts) == 1 else parent_id,
                origin=origin,
                shape=cropped.shape,
                mask=cropped,
                stats={
                    "component_layer": "object",
                    "source": "voxel_model",
                    "y_windows": [Y_MIN + w * WINDOW_HEIGHT for w in range(y_win_lo, y_win_hi + 1)],
                    "world_bounds": {
                        "min": list(origin),
                        "max": [origin[i] + cropped.shape[i] - 1 for i in range(3)],
                    },
                    "region": [region[0], region[1]],
                    NOTE_KEY: note,
                },
                category_hint="unknown_modified",
            )
            entry = proposal.to_json()
            entry["tags"] = list(tags)
            kept.append(entry)
            stats["kept"] += 1
            stats["voxels_after"] += part_voxels

    return kept, rejected, stats
