"""Voxel tiles for the second detection stage: per block, natural, generated, or placed by a player.

The first stage, the BEV detector, marks columns of 64 x 64 x 64 tiles. The
second stage looks only at the tiles it marked, as voxels, and labels every
block. This module builds its dataset from a model export (the per-region
proposal files `export-bev-proposals` writes), the target world, and the clean
world.

A dataset directory holds one compressed `.npz` per tile with three arrays:

- `kinds`: `uint16 (80, 80, 80)`, axes `(X, Y, Z)`: the index of each block's
  kind in the vocabulary, for the 64-block core and a margin of 8 blocks on
  every side; the core is `kinds[8:72, 8:72, 8:72]`;
- `labels`: `uint8`, same shape: 0 natural (air and fluids included),
  1 generated, 2 placed by a player; 255 is reserved for "ignore";
- `marked`: `uint8 (64, 64)`, axes `(X, Z)`: 1 where the first stage marked the
  column of the core in the tile's Y window;

and, when the builder is given a directory of diff proposals, a fourth:

- `instances`: `uint16`, same shape and axes as `kinds`: 0 where no diff
  proposal holds the voxel, otherwise 1 + the index of the proposal's entry in
  the proposal file of the tile's region. It is there for a later head that
  separates objects, so that the tiles need not be built twice.

`manifest.json` lists the tiles and `config.json` the vocabulary, the classes,
and where the data came from. Palette ids are never stored: loading a region
adds the blocks the palette lacks, in an order that differs from process to
process, so blocks go through their names into the vocabulary.

The labels (`LABEL_RULES`) follow `significant_changes`, the rule for which
differences from the clean world a player could have made:

- player: such a change lies at the voxel and the target block is not empty
  (`EMPTY_BLOCKS`: air, fluids, bubble columns). Water that flowed onto a
  dug-out spot is not a player's block;
- generated: not a player's, not natural noise, and either inside the box of a
  piece of a generated structure, widened by `EXCHANGE_BOX_MARGIN`, or one of
  `SPAWNER_ROOM_MATERIALS` within reach of a spawner (`structure_exchanges`
  finds them). Dungeons are not in the structure index; this is how their
  cobblestone becomes generated;
- natural: everything else. Bedrock, sandstone, logs, terracotta, magma, and
  obsidian outside a piece box are terrain, and so is a geode.

Without a structure index only spawner rooms give class 1. A significant change
where the target world holds air is something a player took away; it is
labelled natural, as the block is gone, and only counted.

The margin outside the region in X and Z, and outside Y -64..319, is air with
label 0 and no instance. Reading the neighbouring regions for it is left for a
later version, so a tile at the region border sees less context than one inside.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from scipy import ndimage

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_scanner import REGION_SIZE, assemble_tile, load_region_sections
from mcwiz_data.detection.diff_proposals import AIR_BLOCKS
from mcwiz_data.detection.generated_structures import (
    EMPTY_BLOCKS,
    EXCHANGE_BOX_MARGIN,
    EXCHANGE_STRUCTURE_KINDS,
    GRADIENT_PLACED_BLOCKS,
    RUINED_PORTAL_SPREAD_MARGIN,
    RUINED_PORTAL_SPREAD_MATERIALS,
    SIGNIFICANCE_RULES,
    SPAWNER_ROOM_ABOVE,
    SPAWNER_ROOM_BELOW,
    SPAWNER_ROOM_MATERIALS,
    _base_id_lookup,
    forest_ranges,
    is_placed_foliage,
    is_stable_terrain,
    load_structure_index,
    material_kind,
    natural_noise_lookup,
    pieces_by_region,
    significant_changes,
    structure_exchanges,
    structure_kind,
    wild_forest_ranges,
)
from mcwiz_data.detection.kind_vocabulary import (  # noqa: F401  (re-exported: callers import them from here)
    AIR_INDEX,
    AIR_KIND,
    OTHER_INDEX,
    KIND_ALIASES,
    OTHER_KIND,
    OUTSIDE_KIND,
    alias_table,
    check_kind_vocabulary,
    compatible_vocabularies,
    extend_kind_vocabulary,
)
from mcwiz_data.detection.pregen_plan import read_present_local_chunks, tile_has_missing_clean_coverage
from mcwiz_data.detection.proposal_bev_pairs import LANDSCAPE_LAYER, decode_mask_bits_fast, iter_proposal_entries
from mcwiz_data.io.unified import BlockState
from mcwiz_data.io.anvil import overworld_region_dir


VOXEL_TILES_FORMAT = "mcwiz_voxel_tiles_v1"
CORE_SIZE = 64
MARGIN = 8
TILE_SIZE = CORE_SIZE + 2 * MARGIN
# The Y windows of the first stage: -64..-1, 0..63, ..., 256..319.
Y_MIN = -64
Y_MAX = 320
WINDOW_HEIGHT = CORE_SIZE
WINDOWS = (Y_MAX - Y_MIN) // WINDOW_HEIGHT
CLASSES = ("natural", "generated", "player")
LABEL_NATURAL, LABEL_GENERATED, LABEL_PLAYER = 0, 1, 2
LABEL_IGNORE = 255
# Radius (blocks) around a player voxel within which ambiguous natural-to-natural swaps
# (e.g. a stone floor laid into dirt, or snow/gravel inside a snowy/gravel biome build)
# receive LABEL_IGNORE instead of LABEL_NATURAL, so the model is not trained to punch holes
# in natural-material floors and roofs.
AMBIGUOUS_PLAYER_RADIUS = 2
# Village surface paths and farm plots are natural_noise by name (so they stay ignored in wild
# terrain), yet players build them outside villages. Labelling them LABEL_GENERATED inside
# village piece boxes teaches the voxel model to recognize village road networks as generated
# rather than flooding across them as player builds.
VILLAGE_SURFACE_GENERATED = frozenset({"dirt_path", "farmland"})
# Written to config.json, so that datasets labelled under other rules can be told apart.
LABEL_RULES = (
    "player: significant and not empty; generated: not natural noise (plus village dirt_path/"
    "farmland) inside a piece box (margin 1, 3, 1), ruined-portal apron netherrack/magma, or a "
    "spawner room (with clean-piece fallback on unchanged blocks); ignore (255): non-significant "
    "changed stable/gradient natural blocks within 2 blocks of a player block; natural: the rest"
)
# What `significant` means is `SIGNIFICANCE_RULES` of generated_structures.py, recorded beside this
# string as `significance_rules`: from 5 on, placed foliage, mushroom/coral/gradient blocks outside
# their clean-world habitat are a player's, and dripstone/mineshaft differences are noise.
INSTANCE_IDS = "1 + index of the entry in the region's proposal file, 0 for none"
INSTANCE_LIMIT = int(np.iinfo(np.uint16).max)
# Held in the label arrays of a region while tiles are cut, for a significant change where the
# target world holds air. It is counted and turned into LABEL_NATURAL before a tile is written.
_REMOVED_MARK = 3
# Counted per region and summed into the totals of a dataset.
_REGION_STATS = (
    "tiles", "marked_tiles", "skipped_missing_clean_chunks", "marked_columns", "solid_voxels",
    "natural_voxels", "generated_voxels", "player_voxels", "ignored_voxels", "removed_voxels",
    "instance_voxels", "skipped_landscape_proposals",
)
# Structure kinds targeted by `build_structure_voxel_tiles` by default (rare and easily confused
# vanilla structures; plain mineshafts are already abundant in target-world marks).
DEFAULT_STRUCTURE_TILE_KINDS = (
    "mansion", "monument", "village", "igloo", "pillager_outpost", "desert_pyramid",
    "jungle_pyramid", "swamp_hut", "shipwreck", "ocean_ruin", "ruined_portal",
    "trail_ruins", "ancient_city", "trial_chambers", "stronghold",
)


# Appended to the kind of leaves that were set by hand, so that the model can tell a hedge from a
# tree by what the game itself records (`is_placed_foliage`), on any world and without a clean copy.
PLACED_SUFFIX = "_placed"
HORIZONTAL_SUFFIX = "_horizontal"
STRIPPED_PREFIX = "stripped_"
_AXIS_LOG_KINDS = frozenset({"wood_log", "wood_stem", "stripped_wood_log", "stripped_wood_stem"})


def vocabulary_kind(name: str) -> str:
    """The vocabulary entry a block name falls under.

    Built on `material_kind` (wood species dropped, air merged), while keeping
    rotation-invariant architectural signals that the game itself records:
    - hand-placed leaves (`persistent=true`) -> `<kind>_placed`;
    - stripped wood (`stripped_*`) -> `stripped_<kind>` instead of collapsing into natural bark;
    - horizontal logs/stems (`axis=x` or `axis=z`) -> `<kind>_horizontal` (vertical trunks stay plain);
    - mushroom stem with exposed top/bottom (`up=true` or `down=true`) -> `mushroom_stem_placed`.
    """
    kind = material_kind(name)
    if kind in AIR_BLOCKS:
        return AIR_KIND
    base = name.split("[", 1)[0].removeprefix("minecraft:")
    if base.startswith(STRIPPED_PREFIX) and not kind.startswith(STRIPPED_PREFIX):
        kind = STRIPPED_PREFIX + kind
    if is_placed_foliage(name):
        return kind + PLACED_SUFFIX
    if kind in _AXIS_LOG_KINDS and ("axis=x" in name or "axis=z" in name):
        return kind + HORIZONTAL_SUFFIX
    if kind == "mushroom_stem" and ("up=true" in name or "down=true" in name):
        return kind + PLACED_SUFFIX
    return kind


def build_kind_vocabulary(palette_paths: Iterable[str | Path]) -> list[str]:
    """The kinds of every block of one or more palette files: `air`, `<other>`, `<outside>`, then sorted.

    Every dataset built for one model must use the same list, so build it once
    from the most complete palette at hand and save it with `save_kind_vocabulary`.
    """
    kinds: set[str] = set()
    for path in palette_paths:
        palette = BlockPalette.load(path)
        kinds.update(vocabulary_kind(str(raw)) for raw in palette.id_to_block.values())
    kinds -= {AIR_KIND, OTHER_KIND, OUTSIDE_KIND, ""}
    return [AIR_KIND, OTHER_KIND, OUTSIDE_KIND, *sorted(kinds)]


def outside_kind_index(vocab: Sequence[str]) -> int:
    """Index of `<outside>` in `vocab`, falling back to `AIR_INDEX` for older vocabularies without it."""
    try:
        return list(vocab).index(OUTSIDE_KIND)
    except ValueError:
        return AIR_INDEX


def save_kind_vocabulary(vocab: Sequence[str], path: str | Path) -> None:
    Path(path).write_text(json.dumps(check_kind_vocabulary(vocab), indent=1))


def load_kind_vocabulary(path: str | Path) -> list[str]:
    return check_kind_vocabulary(json.loads(Path(path).read_text()))


def kind_lookup(
    palette: BlockPalette,
    vocab: Sequence[str],
    aliases: Mapping[str, str] | None = None,
) -> np.ndarray:
    """`uint16` table by palette id: the index of the block's kind in `vocab`, `OTHER_INDEX` if it is not there.

    Build it after the regions of a task are loaded, since loading adds blocks to the palette.
    `aliases` are those of the model being served (`kind_aliases` of its config): a kind listed
    there is read as the kind it names. The builders of tile datasets pass none, so a tile keeps
    the kinds of the world it was cut from and the trainer decides what to alias.
    """
    index = {kind: i for i, kind in enumerate(vocab)}
    aliases = aliases or {}
    table = np.full(max(palette.id_to_block, default=0) + 1, OTHER_INDEX, dtype=np.uint16)
    for block_id, raw in palette.id_to_block.items():
        kind = vocabulary_kind(str(raw))
        table[int(block_id)] = index.get(aliases.get(kind, kind), OTHER_INDEX)
    return table


def rasterize_marked_columns(path: str | Path, region: tuple[int, int]) -> np.ndarray:
    """`(6, 512, 512)` bool: the columns a proposal file marks in each Y window of one region.

    A column is marked in a window when a mask holds a voxel of it there. Only
    the file of the region itself is read: a model export cuts its blobs at the
    region border, so a neighbour's file never reaches in. A mask that does
    reach out of the region is cut.
    """
    planes = np.zeros((WINDOWS, REGION_SIZE, REGION_SIZE), dtype=bool)
    world_x0, world_z0 = region[0] * REGION_SIZE, region[1] * REGION_SIZE
    for entry in iter_proposal_entries(path):
        origin, dims = entry["origin"], entry["dimensions"]
        width, height, length = int(dims["width"]), int(dims["height"]), int(dims["length"])
        mask = decode_mask_bits_fast(str(entry["mask_bits_base64"]), (width, height, length))
        lx, ly, lz = int(origin["x"]) - world_x0, int(origin["y"]) - Y_MIN, int(origin["z"]) - world_z0
        a0, a1 = max(-lx, 0), min(REGION_SIZE - lx, width)
        b0, b1 = max(-lz, 0), min(REGION_SIZE - lz, length)
        if a0 >= a1 or b0 >= b1:
            continue
        for window in range(max(ly, 0) // WINDOW_HEIGHT, min((ly + height - 1) // WINDOW_HEIGHT, WINDOWS - 1) + 1):
            c0, c1 = max(window * WINDOW_HEIGHT - ly, 0), min((window + 1) * WINDOW_HEIGHT - ly, height)
            if c0 < c1:
                planes[window, lx + a0:lx + a1, lz + b0:lz + b1] |= mask[a0:a1, c0:c1, b0:b1].any(axis=1)
    return planes


def marked_tiles(marks: np.ndarray, min_marked_columns: int) -> list[tuple[int, int, int, int]]:
    """`(window, local_x, local_z, marked columns)` of the tiles with enough marked columns, in a fixed order."""
    per_tile = CORE_SIZE
    counts = marks.reshape(WINDOWS, REGION_SIZE // per_tile, per_tile, REGION_SIZE // per_tile, per_tile).sum(axis=(2, 4))
    return [
        (int(window), int(ix) * per_tile, int(iz) * per_tile, int(counts[window, ix, iz]))
        for window, ix, iz in np.argwhere(counts >= min_marked_columns)
    ]


def rasterize_instance_ids(
    path: str | Path,
    region: tuple[int, int],
    rows: dict[int, tuple[int, int]],
) -> tuple[dict[int, np.ndarray], dict]:
    """Object ids of the diff proposals of one region, for the rows of the Y windows that are kept.

    `rows` maps a window to the rows `(row0, row1)` of it that some tile
    reaches, counted from the window's first layer. Returns one `uint16`
    array `(512, row1 - row0, 512)` per window, axes `(X, Y, Z)`: 0 where no
    proposal holds the voxel, otherwise 1 + the index of the proposal's entry
    in the file, in the order `iter_proposal_entries` yields them. Where two
    proposals hold a voxel the later entry wins. Landscape-layer proposals
    are left out the way `rasterize_region_proposal_sizes` leaves them out,
    but keep their index, so an id always names the same line of the file.

    Only the file of the region itself is read. A proposal that the
    componentizer stitched across a region border is stored in one region's
    file only, so the part of it that reaches into this region from a
    neighbour's file is missing here; reading the neighbours is left for a
    later version. A mask that reaches out of the region is cut.
    """
    planes = {
        window: np.zeros((REGION_SIZE, row1 - row0, REGION_SIZE), dtype=np.uint16)
        for window, (row0, row1) in rows.items()
    }
    stats = {"proposals": 0, "skipped_landscape": 0}
    world_x0, world_z0 = region[0] * REGION_SIZE, region[1] * REGION_SIZE
    for index, entry in enumerate(iter_proposal_entries(path)):
        instance_id = index + 1
        if instance_id > INSTANCE_LIMIT:
            raise ValueError(f"{path} holds more than {INSTANCE_LIMIT} proposals, which uint16 ids cannot number")
        if str((entry.get("stats") or {}).get("component_layer", "object")) == LANDSCAPE_LAYER:
            stats["skipped_landscape"] += 1
            continue
        origin, dims = entry.get("origin") or {}, entry.get("dimensions") or {}
        try:
            ox, oy, oz = int(origin["x"]), int(origin["y"]), int(origin["z"])
            width, height, length = int(dims["width"]), int(dims["height"]), int(dims["length"])
        except (KeyError, TypeError, ValueError):
            continue
        lx, ly, lz = ox - world_x0, oy - Y_MIN, oz - world_z0
        a0, a1 = max(-lx, 0), min(REGION_SIZE - lx, width)
        b0, b1 = max(-lz, 0), min(REGION_SIZE - lz, length)
        if a0 >= a1 or b0 >= b1:
            continue
        mask = None
        for window, (row0, row1) in rows.items():
            # Rows of the stored part, counted from Y_MIN like `ly`.
            stored0 = window * WINDOW_HEIGHT + row0
            c0, c1 = max(stored0 - ly, 0), min(window * WINDOW_HEIGHT + row1 - ly, height)
            if c0 >= c1:
                continue
            if mask is None:
                mask = decode_mask_bits_fast(str(entry["mask_bits_base64"]), (width, height, length))
            view = planes[window][lx + a0:lx + a1, ly + c0 - stored0:ly + c1 - stored0, lz + b0:lz + b1]
            view[mask[a0:a1, c0:c1, b0:b1]] = instance_id
        if mask is not None:
            stats["proposals"] += 1
    return planes, stats


def _base_name_lookup(palette: BlockPalette, names: set[str]) -> np.ndarray:
    """Boolean table by palette id: True where the block name without its state is one of `names`."""
    table = np.zeros(max(palette.id_to_block, default=0) + 1, dtype=bool)
    for block_id, raw in palette.id_to_block.items():
        table[int(block_id)] = str(raw).split("[", 1)[0].removeprefix("minecraft:") in names
    return table


def generated_voxels(
    part: np.ndarray,
    y0: int,
    region: tuple[int, int],
    pieces: Sequence[tuple[str, list[int]]],
    spawner: tuple[np.ndarray, np.ndarray] | None,
    structural: np.ndarray,
    room_material: np.ndarray,
    portal_spread_material: np.ndarray | None = None,
    village_surface_material: np.ndarray | None = None,
) -> np.ndarray:
    """Voxels the generator placed, before a player's changes are put over them.

    `part` is a `(512, rows, 512)` array of palette ids over the columns of one
    region, its first layer at world Y `y0`. A voxel is generated when its block
    is `structural` (a table by palette id: not natural noise) and it lies
    inside the box of one of `pieces` (`(kind, bbox)` in world blocks, both ends
    inclusive, as `pieces_by_region` lists them), widened by
    `EXCHANGE_BOX_MARGIN`; when its block is one of `village_surface_material`
    (`dirt_path`, `farmland`) inside a `village` piece box; when its block is
    one of `portal_spread_material` (`netherrack`, `magma_block`) within
    `RUINED_PORTAL_SPREAD_MARGIN` of a `ruined_portal` piece; or when its block
    is one of `room_material` and it lies within reach of a spawner: `spawner`
    is the `(lo, hi)` pair of planes of `StructureExchanges.spawner`, and the
    reach is `SPAWNER_ROOM_BELOW` blocks under the lowest and
    `SPAWNER_ROOM_ABOVE` over the highest spawner there.
    """
    inside = np.zeros(part.shape, dtype=bool)
    village_surface = np.zeros(part.shape, dtype=bool) if village_surface_material is not None else None
    rows = part.shape[1]
    world_x0, world_z0 = region[0] * REGION_SIZE, region[1] * REGION_SIZE
    mx, my, mz = EXCHANGE_BOX_MARGIN
    for kind, bbox in pieces:
        x0, x1 = max(bbox[0] - world_x0 - mx, 0), min(bbox[3] - world_x0 + mx + 1, REGION_SIZE)
        z0, z1 = max(bbox[2] - world_z0 - mz, 0), min(bbox[5] - world_z0 + mz + 1, REGION_SIZE)
        ya, yb = max(bbox[1] - my - y0, 0), min(bbox[4] + my + 1 - y0, rows)
        if x0 < x1 and ya < yb and z0 < z1:
            inside[x0:x1, ya:yb, z0:z1] = True
            if village_surface is not None and kind == "village":
                village_surface[x0:x1, ya:yb, z0:z1] |= village_surface_material[part[x0:x1, ya:yb, z0:z1]]
    if portal_spread_material is not None:
        rx, ry, rz = RUINED_PORTAL_SPREAD_MARGIN
        for kind, bbox in pieces:
            if kind != "ruined_portal":
                continue
            x0, x1 = max(bbox[0] - world_x0 - rx, 0), min(bbox[3] - world_x0 + rx + 1, REGION_SIZE)
            z0, z1 = max(bbox[2] - world_z0 - rz, 0), min(bbox[5] - world_z0 + rz + 1, REGION_SIZE)
            ya, yb = max(bbox[1] - ry - y0, 0), min(bbox[4] + ry + 1 - y0, rows)
            if x0 < x1 and ya < yb and z0 < z1:
                inside[x0:x1, ya:yb, z0:z1] |= portal_spread_material[part[x0:x1, ya:yb, z0:z1]]
    if spawner is not None:
        lo, hi = spawner
        xs, zs = np.nonzero(lo <= hi)
        if xs.size:
            heights = y0 + np.arange(rows, dtype=np.int32)
            # `(columns, rows)`: the advanced indices of `inside[xs, :, zs]` come first.
            room = (heights >= lo[xs, zs, None].astype(np.int32) - SPAWNER_ROOM_BELOW) & (
                heights <= hi[xs, zs, None].astype(np.int32) + SPAWNER_ROOM_ABOVE
            )
            room &= room_material[part[xs, :, zs]]
            inside[xs, :, zs] |= room
    inside &= structural[part]
    if village_surface is not None:
        inside |= village_surface
    return inside


def _tile_structure_kinds(
    pieces: Sequence[tuple[str, list[int]]],
    wx0: int,
    wy0: int,
    wz0: int,
) -> list[str]:
    """Sorted structure kinds whose widened piece boxes overlap the 64^3 tile core at `(wx0, wy0, wz0)`."""
    if not pieces:
        return []
    wx1, wy1, wz1 = wx0 + CORE_SIZE - 1, wy0 + CORE_SIZE - 1, wz0 + CORE_SIZE - 1
    mx, my, mz = EXCHANGE_BOX_MARGIN
    rx, ry, rz = RUINED_PORTAL_SPREAD_MARGIN
    hit: set[str] = set()
    for kind, bbox in pieces:
        dx, dy, dz = (rx, ry, rz) if kind == "ruined_portal" else (mx, my, mz)
        if (
            bbox[0] - dx <= wx1 and bbox[3] + dx >= wx0
            and bbox[1] - dy <= wy1 and bbox[4] + dy >= wy0
            and bbox[2] - dz <= wz1 and bbox[5] + dz >= wz0
        ):
            hit.add(kind)
    return sorted(hit)


def load_voxel_tile(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def build_voxel_tiles(
    target_world_dir: str | Path,
    clean_world_dir: str | Path,
    marks_dir: str | Path,
    output_dir: str | Path,
    palette_path: str | Path,
    vocab: Sequence[str] | str | Path,
    structures: list[dict] | str | Path | None = None,
    clean_structures: list[dict] | str | Path | None = None,
    regions: Iterable[str] | None = None,
    min_marked_columns: int = 8,
    tags: Iterable[str] = (),
    allow_missing_clean_chunks: bool = False,
    workers: int = 1,
    max_tiles_per_region: int | None = None,
    proposals_dir: str | Path | None = None,
) -> dict:
    """Write the voxel tiles of every tile the first stage marked, with per-block labels.

    `marks_dir` is a model export: per-region proposal files `r.X.Z.jsonl`. A
    tile is taken when at least `min_marked_columns` of its columns are marked
    in its Y window. A tile is skipped when a chunk under its core exists in
    the target region but not in the clean one, unless
    `allow_missing_clean_chunks`. Regions without a marks file, with an empty
    one, or without both region files are passed over.

    `vocab` is the kind vocabulary or the path of a JSON file holding it, see
    `build_kind_vocabulary`. `structures` is the structure index of the target
    world, loaded or as the path of the index file; without it no structure
    exchanges are applied and only spawner rooms are generated. Given the same
    world as target and clean, nothing differs and every tile holds only
    natural and generated blocks.

    `proposals_dir` is a directory of diff proposals, per-region files
    `r.X.Z.jsonl` as `componentize-raw-mask-cache` writes them. With it every
    tile also holds `instances`, see `rasterize_instance_ids`; a region without
    a file there gets ids of 0 only. Without it the tiles are as before.

    Regions are independent, so `workers` processes build them side by side;
    the result does not depend on their number. Returns the totals that are
    also written to `config.json`.
    """
    target_world_dir = Path(target_world_dir)
    clean_world_dir = Path(clean_world_dir)
    marks_dir = Path(marks_dir)
    output_dir = Path(output_dir)
    if output_dir.resolve() == marks_dir.resolve():
        raise ValueError("output_dir must differ from marks_dir")
    if proposals_dir is not None:
        proposals_dir = Path(proposals_dir)
        if output_dir.resolve() == proposals_dir.resolve():
            raise ValueError("output_dir must differ from proposals_dir")
    if isinstance(vocab, (str, Path)):
        vocab_path: str | None = str(vocab)
        vocab = load_kind_vocabulary(vocab)
    else:
        vocab_path = None
        vocab = check_kind_vocabulary(vocab)
    if isinstance(structures, (str, Path)):
        structures_path: str | None = str(structures)
        structures = load_structure_index(structures)
    else:
        structures_path = None
    if isinstance(clean_structures, (str, Path)):
        clean_structures_path: str | None = str(clean_structures)
        clean_structures = load_structure_index(clean_structures)
    else:
        clean_structures_path = None
    tags = [str(tag) for tag in tags]

    files: dict[tuple[int, int], Path] = {}
    for path in marks_dir.glob("r.*.*.jsonl"):
        parts = path.stem.split(".")
        try:
            files[(int(parts[1]), int(parts[2]))] = path
        except (IndexError, ValueError):
            continue
    passed_over = 0
    if regions is not None:
        wanted = {name.removesuffix(".mca").removesuffix(".jsonl") for name in regions}
        passed_over += len(wanted - {f"r.{rx}.{rz}" for rx, rz in files})
        files = {region: path for region, path in files.items() if path.stem in wanted}
    if not files:
        raise ValueError(f"No marks files under {marks_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    region_pieces = pieces_by_region(structures) if structures else {}
    clean_region_pieces = pieces_by_region(clean_structures) if clean_structures else None
    tasks = []
    for region, path in sorted(files.items()):
        name = f"r.{region[0]}.{region[1]}"
        target_region = overworld_region_dir(target_world_dir) / f"{name}.mca"
        clean_region = overworld_region_dir(clean_world_dir) / f"{name}.mca"
        if path.stat().st_size == 0 or not target_region.exists() or not clean_region.exists():
            passed_over += 1
            continue
        tasks.append({
            "region": region,
            "region_name": name,
            "marks_path": str(path),
            "target_region": str(target_region),
            "clean_region": str(clean_region),
            "same_world": target_region.samefile(clean_region),
            "pieces": region_pieces.get(region, []),
            "clean_pieces": None if clean_region_pieces is None else clean_region_pieces.get(region, []),
            "proposals_path": None if proposals_dir is None else str(proposals_dir / f"{name}.jsonl"),
            "output_dir": str(output_dir),
            "min_marked_columns": min_marked_columns,
            "allow_missing_clean_chunks": allow_missing_clean_chunks,
            "max_tiles_per_region": max_tiles_per_region,
            "tags": tags,
        })

    print(f"Building voxel tiles from {len(tasks)} regions; {passed_over} passed over", flush=True)
    results: dict[str, dict] = {}
    start_time = time.perf_counter()

    def record(done: int, result: dict) -> None:
        results[result["region_name"]] = result
        stats = result["stats"]
        print(
            f"  [{done}/{len(tasks)}] {result['region_name']}: {stats['tiles']} of {stats['marked_tiles']} marked tiles "
            f"({stats['skipped_missing_clean_chunks']} lack clean chunks), {stats['player_voxels']} player and "
            f"{stats['generated_voxels']} generated voxels ({time.perf_counter() - start_time:.0f}s)",
            flush=True,
        )

    if workers <= 1 or len(tasks) <= 1:
        _load_worker(str(palette_path), vocab)
        for index, task in enumerate(tasks, start=1):
            record(index, _build_region_tiles(task))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)), initializer=_load_worker, initargs=(str(palette_path), vocab),
        ) as pool:
            futures = [pool.submit(_build_region_tiles, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), start=1):
                record(index, future.result())

    manifest: list[dict] = []
    totals = {key: 0 for key in _REGION_STATS}
    for task in tasks:
        result = results[task["region_name"]]
        manifest.extend(result["manifest"])
        for key in totals:
            totals[key] += int(result["stats"][key])
    totals.update({
        "regions": len(tasks),
        "regions_with_tiles": sum(1 for result in results.values() if result["manifest"]),
        "regions_passed_over": passed_over,
    })

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output_dir / "config.json").write_text(json.dumps({
        "format": VOXEL_TILES_FORMAT,
        "core_shape": [CORE_SIZE] * 3,
        "margin": MARGIN,
        "tile_shape": [TILE_SIZE] * 3,
        "axes": ["x", "y", "z"],
        "classes": list(CLASSES),
        "label_rules": LABEL_RULES,
        "ignore_label": LABEL_IGNORE,
        "vocab": vocab,
        "vocab_path": vocab_path,
        "air_index": AIR_INDEX,
        "other_index": OTHER_INDEX,
        "outside_index": outside_kind_index(vocab),
        "significance_rules": SIGNIFICANCE_RULES,
        "structure_index": structures_path,
        "clean_structure_index": clean_structures_path,
        "structure_starts": len(structures) if structures else 0,
        "structure_exchange_kinds": list(EXCHANGE_STRUCTURE_KINDS) if structures else [],
        "target_world_dir": str(target_world_dir),
        "clean_world_dir": str(clean_world_dir),
        "marks_dir": str(marks_dir),
        "proposals_dir": None if proposals_dir is None else str(proposals_dir),
        "instance_ids": None if proposals_dir is None else INSTANCE_IDS,
        "palette_path": str(palette_path),
        "y_min": Y_MIN,
        "y_max": Y_MAX,
        "window_height": WINDOW_HEIGHT,
        "min_marked_columns": min_marked_columns,
        "allow_missing_clean_chunks": allow_missing_clean_chunks,
        "max_tiles_per_region": max_tiles_per_region,
        "tags": tags,
        "regions_used": [task["region_name"] for task in tasks],
        **totals,
    }, indent=2))
    print(f"Saved {len(manifest)} voxel tiles to {output_dir}", flush=True)
    return {**totals, "output_dir": str(output_dir)}


_WORKER: dict = {}


def _load_worker(palette_path: str, vocab: list[str]) -> None:
    palette = BlockPalette.load(palette_path)
    _WORKER.clear()
    _WORKER.update({"palette": palette, "air_id": palette.get_or_add(BlockState("minecraft:air")), "vocab": vocab})


def _stable_terrain_lookup(palette: BlockPalette) -> np.ndarray:
    """Boolean table by palette id: True where the block is stable natural terrain."""
    table = np.zeros(max(palette.id_to_block, default=0) + 1, dtype=bool)
    for block_id, raw in palette.id_to_block.items():
        table[int(block_id)] = is_stable_terrain(str(raw))
    return table


def _ambiguous_near_player(player_mask: np.ndarray, candidates: np.ndarray, radius: int) -> np.ndarray:
    """Subset of `candidates` within `radius` (6-connected steps) of `player_mask`.

    Runs the 3D dilation only over the bounding box of `candidates` (padded by
    `radius`) so regions with few or no ambiguous voxels cost almost nothing.
    """
    result = np.zeros(candidates.shape, dtype=bool)
    if radius <= 0 or not candidates.any() or not player_mask.any():
        return result
    xs, ys, zs = np.nonzero(candidates)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    z0, z1 = int(zs.min()), int(zs.max()) + 1
    px0, px1 = max(x0 - radius, 0), min(x1 + radius, candidates.shape[0])
    py0, py1 = max(y0 - radius, 0), min(y1 + radius, candidates.shape[1])
    pz0, pz1 = max(z0 - radius, 0), min(z1 + radius, candidates.shape[2])
    sub_player = player_mask[px0:px1, py0:py1, pz0:pz1]
    if not sub_player.any():
        return result
    near = ndimage.binary_dilation(sub_player, iterations=radius)
    result[x0:x1, y0:y1, z0:z1] = (
        near[x0 - px0:x1 - px0, y0 - py0:y1 - py0, z0 - pz0:z1 - pz0]
        & candidates[x0:x1, y0:y1, z0:z1]
    )
    return result


def _build_region_tiles(task: dict) -> dict:
    """Label the marked tiles of one region and write them. Runs in a worker process, or inline."""
    palette, air_id, vocab = _WORKER["palette"], _WORKER["air_id"], _WORKER["vocab"]
    outside_idx = outside_kind_index(vocab)
    region = tuple(task["region"])
    stats = {key: 0 for key in _REGION_STATS}
    result = {"region_name": task["region_name"], "manifest": [], "stats": stats}

    marks = rasterize_marked_columns(task["marks_path"], region)
    tiles = marked_tiles(marks, task["min_marked_columns"])
    stats["marked_tiles"] = len(tiles)
    same = task["same_world"]
    if tiles and not same and not task["allow_missing_clean_chunks"]:
        target_present = read_present_local_chunks(task["target_region"])
        clean_present = read_present_local_chunks(task["clean_region"])
        kept = [
            tile for tile in tiles
            if not tile_has_missing_clean_coverage(target_present, clean_present, tile[1], tile[2], (CORE_SIZE,) * 3)
        ]
        stats["skipped_missing_clean_chunks"] = len(tiles) - len(kept)
        tiles = kept
    if task["max_tiles_per_region"] is not None:
        tiles = tiles[:task["max_tiles_per_region"]]
    if not tiles:
        return result

    target_chunks = load_region_sections(task["target_region"], palette)
    # Given the same world twice nothing differs, and `significant_changes` would find nothing.
    clean_chunks = target_chunks if same else load_region_sections(task["clean_region"], palette)
    # Loading can grow the palette, so the tables are built afterwards.
    kind_of = kind_lookup(palette, vocab)
    structural = ~natural_noise_lookup(palette)
    empty = _base_name_lookup(palette, EMPTY_BLOCKS)
    room_material = _base_name_lookup(palette, SPAWNER_ROOM_MATERIALS)
    portal_spread = _base_name_lookup(palette, set(RUINED_PORTAL_SPREAD_MATERIALS))
    village_surface = _base_name_lookup(palette, set(VILLAGE_SURFACE_GENERATED))
    stable_terrain = _stable_terrain_lookup(palette)
    gradient_block = _base_name_lookup(palette, set(GRADIENT_PLACED_BLOCKS))
    base_of = _base_id_lookup(palette)
    forest = None
    target_forest = None
    if not same:
        forest = forest_ranges(clean_chunks, palette)
        target_forest = wild_forest_ranges(target_chunks, palette)
    # With the same world twice the exchange boxes serve nothing, but the spawners are wanted.
    exchanges = structure_exchanges(
        [] if same else task["pieces"], region, target_chunks, clean_chunks, palette, air_id,
        clean_pieces=None if same else task.get("clean_pieces"),
    )
    # Regions whose target chunks had structure NBT stripped (e.g. outer regions where target_pieces
    # is empty while clean_pieces holds an intact village): fall back to clean_pieces ONLY on voxels
    # whose base block matches clean, so mismatched clean-only ghosts are never marked generated.
    missing_clean_pieces: list[tuple[str, list[int]]] = []
    if not same and task.get("clean_pieces"):
        target_piece_keys = {(kind, tuple(bbox)) for kind, bbox in task["pieces"]}
        missing_clean_pieces = [
            piece for piece in task["clean_pieces"]
            if (piece[0], tuple(piece[1])) not in target_piece_keys
        ]
    effective_pieces: list[tuple[str, list[int]]] = list(task["pieces"])

    # The rows of each window that some tile reaches with its core or its margin. Significance is
    # judged on whole windows, as everywhere else, so a voxel gets the same label in every tile.
    rows: dict[int, tuple[int, int]] = {}
    for window, _, _, _ in tiles:
        for source, lo, hi in ((window - 1, WINDOW_HEIGHT - MARGIN, WINDOW_HEIGHT), (window, 0, WINDOW_HEIGHT), (window + 1, 0, MARGIN)):
            if 0 <= source < WINDOWS:
                old = rows.get(source, (lo, hi))
                rows[source] = (min(old[0], lo), max(old[1], hi))

    slab_shape = (REGION_SIZE, WINDOW_HEIGHT, REGION_SIZE)
    matched_clean_keys: set[tuple[str, tuple[int, ...]]] = set()
    world_x0, world_z0 = region[0] * REGION_SIZE, region[1] * REGION_SIZE
    # Per window: its first stored row and the stored rows of kinds, labels, and, if wanted, instances.
    slabs: dict[int, tuple[int, list[np.ndarray]]] = {}
    for window, (row0, row1) in sorted(rows.items()):
        y_start = Y_MIN + window * WINDOW_HEIGHT
        target = assemble_tile(target_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        significant = None
        clean_part = None
        if not same:
            clean = assemble_tile(clean_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
            significant = significant_changes(
                target, clean, palette, forest, exchanges, y_start, target_forest=target_forest,
            )[:, row0:row1, :]
            clean_part = clean[:, row0:row1, :]
            del clean
        part = target[:, row0:row1, :]
        kinds = kind_of[part]
        labels = np.zeros(part.shape, dtype=np.uint8)
        labels[generated_voxels(
            part, y_start + row0, region, task["pieces"], exchanges.spawner, structural, room_material,
            portal_spread_material=portal_spread, village_surface_material=village_surface,
        )] = LABEL_GENERATED
        if missing_clean_pieces and clean_part is not None:
            fallback_gen = generated_voxels(
                part, y_start + row0, region, missing_clean_pieces, None, structural, room_material,
                portal_spread_material=portal_spread, village_surface_material=village_surface,
            )
            fallback_matched = fallback_gen & (base_of[part] == base_of[clean_part])
            if fallback_matched.any():
                labels[fallback_matched] = LABEL_GENERATED
                mx, my, mz = EXCHANGE_BOX_MARGIN
                slab_y0 = y_start + row0
                slab_rows = part.shape[1]
                for kind, bbox in missing_clean_pieces:
                    key = (kind, tuple(bbox))
                    if key in matched_clean_keys:
                        continue
                    x0 = max(bbox[0] - world_x0 - mx, 0)
                    x1 = min(bbox[3] - world_x0 + mx + 1, REGION_SIZE)
                    z0 = max(bbox[2] - world_z0 - mz, 0)
                    z1 = min(bbox[5] - world_z0 + mz + 1, REGION_SIZE)
                    ya = max(bbox[1] - my - slab_y0, 0)
                    yb = min(bbox[4] + my + 1 - slab_y0, slab_rows)
                    if x0 < x1 and ya < yb and z0 < z1 and fallback_matched[x0:x1, ya:yb, z0:z1].any():
                        matched_clean_keys.add(key)
                        effective_pieces.append((kind, bbox))
        if significant is not None:
            # A player's change wins over a piece box. Air or fluid on it is no block of the player's.
            player_mask = significant & ~empty[part]
            labels[player_mask] = LABEL_PLAYER
            labels[significant & (kinds == AIR_INDEX)] = _REMOVED_MARK
            # Non-significant changed natural-to-natural terrain swaps (e.g. stone floor laid into
            # dirt) or gradient blocks (snow/gravel/sand) right beside a player block are ambiguous:
            # mark them LABEL_IGNORE so the network is not penalized for calling them a build.
            if clean_part is not None and player_mask.any():
                ambiguous = (
                    (labels == LABEL_NATURAL)
                    & (base_of[part] != base_of[clean_part])
                    & ~empty[part]
                    & ((stable_terrain[part] & (stable_terrain[clean_part] | gradient_block[clean_part])) | gradient_block[part])
                )
                if ambiguous.any():
                    labels[_ambiguous_near_player(player_mask, ambiguous, AMBIGUOUS_PLAYER_RADIUS)] = LABEL_IGNORE
        slabs[window] = (row0, [kinds, labels])
        del target, part, clean_part, significant
    del target_chunks, clean_chunks, exchanges, forest, target_forest

    with_instances = task["proposals_path"] is not None
    if with_instances:
        instance_planes, instance_stats = rasterize_instance_ids(task["proposals_path"], region, rows)
        stats["skipped_landscape_proposals"] = instance_stats["skipped_landscape"]
        for window, plane in instance_planes.items():
            slabs[window][1].append(plane)
        del instance_planes

    output_dir = Path(task["output_dir"])
    world_x0, world_z0 = region[0] * REGION_SIZE, region[1] * REGION_SIZE
    core = np.s_[MARGIN:MARGIN + CORE_SIZE, MARGIN:MARGIN + CORE_SIZE, MARGIN:MARGIN + CORE_SIZE]
    for window, local_x, local_z, marked_count in tiles:
        kinds, labels, *rest = _cut_tile(slabs, window, local_x, local_z, outside_index=outside_idx)
        core_kinds, core_labels = kinds[core], labels[core]
        removed = int((core_labels == _REMOVED_MARK).sum())
        labels[labels == _REMOVED_MARK] = LABEL_NATURAL
        counts = {
            "solid_voxels": int((core_kinds != AIR_INDEX).sum()),
            "player_voxels": int((core_labels == LABEL_PLAYER).sum()),
            "generated_voxels": int((core_labels == LABEL_GENERATED).sum()),
            "ignored_voxels": int((core_labels == LABEL_IGNORE).sum()),
            "removed_voxels": removed,
        }
        arrays = {
            "kinds": kinds,
            "labels": labels,
            "marked": marks[window, local_x:local_x + CORE_SIZE, local_z:local_z + CORE_SIZE].astype(np.uint8),
        }
        if with_instances:
            (instances,) = rest
            core_ids = instances[core]
            counts["instance_voxels"] = int(np.count_nonzero(core_ids))
            counts["instances"] = int(np.count_nonzero(np.unique(core_ids)))
            arrays["instances"] = instances
        fname = f"voxel_{task['region_name']}_{len(result['manifest']):04d}.npz"
        np.savez_compressed(output_dir / fname, **arrays)
        entry = {
            "file": fname,
            "region": f"{task['region_name']}.mca",
            "world_x": world_x0 + local_x,
            "world_y": Y_MIN + window * WINDOW_HEIGHT,
            "world_z": world_z0 + local_z,
            "marked_columns": marked_count,
            **counts,
        }
        if counts["generated_voxels"] > 0 and effective_pieces:
            tile_struct_kinds = _tile_structure_kinds(
                effective_pieces,
                world_x0 + local_x,
                Y_MIN + window * WINDOW_HEIGHT,
                world_z0 + local_z,
            )
            if tile_struct_kinds:
                entry["structure_kinds"] = tile_struct_kinds
        if task["tags"]:
            entry["tags"] = list(task["tags"])
        result["manifest"].append(entry)
        stats["tiles"] += 1
        stats["marked_columns"] += marked_count
        for key, value in counts.items():
            if key in stats:
                stats[key] += value
        stats["natural_voxels"] += (
            CORE_SIZE ** 3 - counts["player_voxels"] - counts["generated_voxels"] - counts["ignored_voxels"]
        )
    return result


def _cut_tile(
    slabs: dict[int, tuple[int, list[np.ndarray]]],
    window: int,
    local_x: int,
    local_z: int,
    outside_index: int = AIR_INDEX,
) -> list[np.ndarray]:
    """The arrays of one tile with its margin (kinds, labels, ...), taken from the stored rows of up to three windows.

    Outside the stored rows and the region, `kinds` holds `outside_index` (`<outside>` when present
    in the vocabulary, otherwise air) and every other array is 0: natural, no instance.
    """
    stored_arrays = slabs[window][1]
    tiles = [np.full((TILE_SIZE,) * 3, outside_index, dtype=stored_arrays[0].dtype)]
    tiles.extend(np.zeros((TILE_SIZE,) * 3, dtype=stored.dtype) for stored in stored_arrays[1:])
    x0, x1 = max(local_x - MARGIN, 0), min(local_x + CORE_SIZE + MARGIN, REGION_SIZE)
    z0, z1 = max(local_z - MARGIN, 0), min(local_z + CORE_SIZE + MARGIN, REGION_SIZE)
    dx, dz = x0 - (local_x - MARGIN), z0 - (local_z - MARGIN)
    # Rows are counted from Y_MIN.
    tile_row0 = window * WINDOW_HEIGHT - MARGIN
    for source in (window - 1, window, window + 1):
        if source not in slabs:
            continue
        row0, stored = slabs[source]
        stored0 = source * WINDOW_HEIGHT + row0
        lo = max(stored0, tile_row0)
        hi = min(stored0 + stored[0].shape[1], tile_row0 + TILE_SIZE)
        if lo >= hi:
            continue
        into = np.s_[dx:dx + x1 - x0, lo - tile_row0:hi - tile_row0, dz:dz + z1 - z0]
        take = np.s_[x0:x1, lo - stored0:hi - stored0, z0:z1]
        for tile, source_array in zip(tiles, stored):
            tile[into] = source_array[take]
    return tiles


def build_structure_voxel_tiles(
    world_dir: str | Path,
    structures: list[dict] | str | Path,
    output_dir: str | Path,
    palette_path: str | Path,
    vocab: Sequence[str] | str | Path,
    kinds: Iterable[str] | None = DEFAULT_STRUCTURE_TILE_KINDS,
    max_tiles_per_kind: int | None = 150,
    max_tiles_per_region: int | None = None,
    min_generated_voxels: int = 32,
    regions: Iterable[str] | None = None,
    exclude_regions: Iterable[str] | None = None,
    region_prefix: str = "",
    tags: Iterable[str] = ("structure_clean",),
    workers: int = 1,
    seed: int = 42,
) -> dict:
    """Build clean voxel tiles centered on generated structures of an untouched vanilla world.

    Does not require BEV marks or a clean copy: every block is either natural
    (0) or generated (1, via `generated_voxels` over all pieces and spawner
    rooms of the region), with 0 player voxels. Used to supply balanced coverage
    of rare vanilla structures (mansions, monuments, snowy villages, igloos,
    temples, ancient cities, etc.) without leaking held-out target regions.

    `region_prefix` is prepended to each tile's filename and manifest `region`
    (e.g. `"pregen_"` -> `pregen_r.0.0.mca`), preventing collisions with target
    world region names when merged into a combined dataset.
    """
    world_dir = Path(world_dir)
    output_dir = Path(output_dir)
    if isinstance(vocab, (str, Path)):
        vocab_path: str | None = str(vocab)
        vocab = load_kind_vocabulary(vocab)
    else:
        vocab_path = None
        vocab = check_kind_vocabulary(vocab)
    if isinstance(structures, (str, Path)):
        structures_path: str | None = str(structures)
        structures = load_structure_index(structures)
    else:
        structures_path = None
    wanted_kinds = {structure_kind(str(k)) for k in kinds} if kinds is not None else None
    wanted_regions = (
        {name.removesuffix(".mca").removesuffix(".jsonl") for name in regions}
        if regions is not None
        else None
    )
    excluded_regions = (
        {name.removesuffix(".mca").removesuffix(".jsonl") for name in exclude_regions}
        if exclude_regions is not None
        else set()
    )
    tags_list = [str(tag) for tag in tags]
    prefix = str(region_prefix)
    region_pieces = pieces_by_region(structures)

    # Collect candidate tiles per structure kind.
    candidates_by_kind: dict[str, set[tuple[tuple[int, int], int, int, int]]] = {}
    tile_kinds_map: dict[tuple[tuple[int, int], int, int, int], set[str]] = {}
    for region, pieces in sorted(region_pieces.items()):
        name = f"r.{region[0]}.{region[1]}"
        if wanted_regions is not None and name not in wanted_regions:
            continue
        if name in excluded_regions:
            continue
        if not (overworld_region_dir(world_dir) / f"{name}.mca").exists():
            continue
        wx0, wz0 = region[0] * REGION_SIZE, region[1] * REGION_SIZE
        for kind, bbox in pieces:
            if wanted_kinds is not None and kind not in wanted_kinds:
                continue
            lx0 = max(bbox[0] - wx0, 0)
            lx1 = min(bbox[3] - wx0, REGION_SIZE - 1)
            lz0 = max(bbox[2] - wz0, 0)
            lz1 = min(bbox[5] - wz0, REGION_SIZE - 1)
            ly0 = max(bbox[1] - Y_MIN, 0)
            ly1 = min(bbox[4] - Y_MIN, Y_MAX - Y_MIN - 1)
            if lx0 > lx1 or lz0 > lz1 or ly0 > ly1:
                continue
            for window in range(ly0 // WINDOW_HEIGHT, ly1 // WINDOW_HEIGHT + 1):
                for ix in range(lx0 // CORE_SIZE, lx1 // CORE_SIZE + 1):
                    for iz in range(lz0 // CORE_SIZE, lz1 // CORE_SIZE + 1):
                        key = (region, int(window), int(ix) * CORE_SIZE, int(iz) * CORE_SIZE)
                        candidates_by_kind.setdefault(kind, set()).add(key)
                        tile_kinds_map.setdefault(key, set()).add(kind)

    rng = np.random.default_rng(seed)
    selected: set[tuple[tuple[int, int], int, int, int]] = set()
    selected_by_kind: dict[str, int] = {}
    for kind in sorted(candidates_by_kind):
        ordered = sorted(candidates_by_kind[kind])
        if max_tiles_per_kind is not None and len(ordered) > max_tiles_per_kind:
            picks = rng.choice(len(ordered), size=int(max_tiles_per_kind), replace=False)
            chosen = [ordered[int(i)] for i in sorted(picks)]
        else:
            chosen = ordered
        selected.update(chosen)
        selected_by_kind[kind] = len(chosen)

    by_region: dict[tuple[int, int], list[tuple[int, int, int, list[str]]]] = {}
    for region, window, local_x, local_z in sorted(selected):
        by_region.setdefault(region, []).append(
            (window, local_x, local_z, sorted(tile_kinds_map[(region, window, local_x, local_z)]))
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for region, tile_list in sorted(by_region.items()):
        if max_tiles_per_region is not None:
            tile_list = tile_list[:max_tiles_per_region]
        name = f"r.{region[0]}.{region[1]}"
        tasks.append({
            "region": region,
            "region_name": name,
            "manifest_region": f"{prefix}{name}",
            "region_path": str(overworld_region_dir(world_dir) / f"{name}.mca"),
            "pieces": region_pieces.get(region, []),
            "tiles": tile_list,
            "output_dir": str(output_dir),
            "min_generated_voxels": int(min_generated_voxels),
            "tags": tags_list,
        })

    print(
        f"Building structure voxel tiles from {len(tasks)} regions "
        f"({sum(len(t['tiles']) for t in tasks)} candidate tiles across {len(selected_by_kind)} kinds)",
        flush=True,
    )
    results: dict[str, dict] = {}
    start_time = time.perf_counter()

    def record(done: int, result: dict) -> None:
        results[result["region_name"]] = result
        stats = result["stats"]
        print(
            f"  [{done}/{len(tasks)}] {result['region_name']}: {stats['tiles']} tiles, "
            f"{stats['generated_voxels']} generated voxels ({time.perf_counter() - start_time:.0f}s)",
            flush=True,
        )

    if workers <= 1 or len(tasks) <= 1:
        _load_worker(str(palette_path), vocab)
        for index, task in enumerate(tasks, start=1):
            record(index, _build_structure_region_tiles(task))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)), initializer=_load_worker, initargs=(str(palette_path), vocab),
        ) as pool:
            futures = [pool.submit(_build_structure_region_tiles, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), start=1):
                record(index, future.result())

    manifest: list[dict] = []
    totals = {key: 0 for key in _REGION_STATS}
    written_by_kind: dict[str, int] = {}
    for task in tasks:
        result = results[task["region_name"]]
        manifest.extend(result["manifest"])
        for entry in result["manifest"]:
            for kind in entry.get("structure_kinds") or ():
                written_by_kind[kind] = written_by_kind.get(kind, 0) + 1
        for key in totals:
            totals[key] += int(result["stats"][key])
    totals.update({
        "regions": len(tasks),
        "regions_with_tiles": sum(1 for result in results.values() if result["manifest"]),
        "regions_passed_over": 0,
        "tiles_by_structure_kind": dict(sorted(written_by_kind.items())),
    })

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output_dir / "config.json").write_text(json.dumps({
        "format": VOXEL_TILES_FORMAT,
        "core_shape": [CORE_SIZE] * 3,
        "margin": MARGIN,
        "tile_shape": [TILE_SIZE] * 3,
        "axes": ["x", "y", "z"],
        "classes": list(CLASSES),
        "label_rules": LABEL_RULES,
        "ignore_label": LABEL_IGNORE,
        "vocab": vocab,
        "vocab_path": vocab_path,
        "air_index": AIR_INDEX,
        "other_index": OTHER_INDEX,
        "outside_index": outside_kind_index(vocab),
        "significance_rules": SIGNIFICANCE_RULES,
        "structure_index": structures_path,
        "structure_starts": len(structures),
        "structure_tile_kinds": sorted(wanted_kinds) if wanted_kinds is not None else None,
        "max_tiles_per_kind": max_tiles_per_kind,
        "min_generated_voxels": int(min_generated_voxels),
        "target_world_dir": str(world_dir),
        "clean_world_dir": str(world_dir),
        "marks_dir": None,
        "region_prefix": prefix,
        "palette_path": str(palette_path),
        "y_min": Y_MIN,
        "y_max": Y_MAX,
        "window_height": WINDOW_HEIGHT,
        "tags": tags_list,
        "regions_used": [task["manifest_region"] for task in tasks],
        **totals,
    }, indent=2))
    print(f"Saved {len(manifest)} structure voxel tiles to {output_dir}", flush=True)
    return {**totals, "output_dir": str(output_dir)}


def _build_structure_region_tiles(task: dict) -> dict:
    """Cut clean structure-centered tiles from one region of an untouched world."""
    palette, air_id, vocab = _WORKER["palette"], _WORKER["air_id"], _WORKER["vocab"]
    outside_idx = outside_kind_index(vocab)
    region = tuple(task["region"])
    stats = {key: 0 for key in _REGION_STATS}
    result = {"region_name": task["region_name"], "manifest": [], "stats": stats}
    tiles = task["tiles"]
    if not tiles:
        return result

    chunks = load_region_sections(task["region_path"], palette)
    kind_of = kind_lookup(palette, vocab)
    structural = ~natural_noise_lookup(palette)
    room_material = _base_name_lookup(palette, SPAWNER_ROOM_MATERIALS)
    portal_spread = _base_name_lookup(palette, set(RUINED_PORTAL_SPREAD_MATERIALS))
    village_surface = _base_name_lookup(palette, set(VILLAGE_SURFACE_GENERATED))
    exchanges = structure_exchanges([], region, chunks, chunks, palette, air_id)

    rows: dict[int, tuple[int, int]] = {}
    for window, _, _, _ in tiles:
        for source, lo, hi in ((window - 1, WINDOW_HEIGHT - MARGIN, WINDOW_HEIGHT), (window, 0, WINDOW_HEIGHT), (window + 1, 0, MARGIN)):
            if 0 <= source < WINDOWS:
                old = rows.get(source, (lo, hi))
                rows[source] = (min(old[0], lo), max(old[1], hi))

    slab_shape = (REGION_SIZE, WINDOW_HEIGHT, REGION_SIZE)
    slabs: dict[int, tuple[int, list[np.ndarray]]] = {}
    for window, (row0, row1) in sorted(rows.items()):
        y_start = Y_MIN + window * WINDOW_HEIGHT
        volume = assemble_tile(chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        part = volume[:, row0:row1, :]
        kinds = kind_of[part]
        labels = np.zeros(part.shape, dtype=np.uint8)
        labels[generated_voxels(
            part, y_start + row0, region, task["pieces"], exchanges.spawner, structural, room_material,
            portal_spread_material=portal_spread, village_surface_material=village_surface,
        )] = LABEL_GENERATED
        slabs[window] = (row0, [kinds, labels])
        del volume, part
    del chunks, exchanges

    output_dir = Path(task["output_dir"])
    world_x0, world_z0 = region[0] * REGION_SIZE, region[1] * REGION_SIZE
    core = np.s_[MARGIN:MARGIN + CORE_SIZE, MARGIN:MARGIN + CORE_SIZE, MARGIN:MARGIN + CORE_SIZE]
    empty_marked = np.zeros((CORE_SIZE, CORE_SIZE), dtype=np.uint8)
    min_gen = int(task["min_generated_voxels"])
    manifest_region = task["manifest_region"]
    for window, local_x, local_z, tile_kinds in tiles:
        kinds, labels = _cut_tile(slabs, window, local_x, local_z, outside_index=outside_idx)
        core_kinds, core_labels = kinds[core], labels[core]
        generated_count = int((core_labels == LABEL_GENERATED).sum())
        if generated_count < min_gen:
            continue
        counts = {
            "solid_voxels": int((core_kinds != AIR_INDEX).sum()),
            "player_voxels": 0,
            "generated_voxels": generated_count,
            "ignored_voxels": 0,
            "removed_voxels": 0,
        }
        fname = f"voxel_{manifest_region}_{len(result['manifest']):04d}.npz"
        np.savez_compressed(output_dir / fname, kinds=kinds, labels=labels, marked=empty_marked)
        entry = {
            "file": fname,
            "region": f"{manifest_region}.mca",
            "world_x": world_x0 + local_x,
            "world_y": Y_MIN + window * WINDOW_HEIGHT,
            "world_z": world_z0 + local_z,
            "marked_columns": 0,
            "structure_kinds": list(tile_kinds),
            **counts,
        }
        if task["tags"]:
            entry["tags"] = list(task["tags"])
        result["manifest"].append(entry)
        stats["tiles"] += 1
        for key, value in counts.items():
            if key in stats:
                stats[key] += value
        stats["natural_voxels"] += CORE_SIZE ** 3 - generated_count
    return result
