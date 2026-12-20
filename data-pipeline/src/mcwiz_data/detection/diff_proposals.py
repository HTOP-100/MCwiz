from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable

import nbtlib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.dataset.voxel_dataset import CATEGORY_TO_IDX
from mcwiz_data.detection.bev_features import CURRENT_FEATURE_VERSION, BEVFeatureExtractor
from mcwiz_data.detection.bev_scanner import (
    CHUNKS_PER_REGION,
    REGION_SIZE,
    SECTION_SIZE,
    _load_region_sections_fast,
    _load_region_sections_python,
    assemble_tile,
    load_region_sections,
)
from mcwiz_data.detection.paired_bev import (
    TARGET_FEATURE_MODE,
    build_feature_tensor,
    feature_names_for_mode,
    region_coords,
    validate_feature_mode,
    window_starts,
)
from mcwiz_data.detection.pregen_plan import read_present_local_chunks, tile_has_missing_clean_coverage
from mcwiz_data.io.unified import BlockState
from mcwiz_data.io.anvil import overworld_region_dir


DIFF_PROPOSAL_FORMAT = "mcwiz_diff_proposal_v1"
REVIEWED_DIFF_FORMAT = "mcwiz_reviewed_diff_v1"
RAW_REGION_DIFF_FORMAT = "mcwiz_raw_region_diff_v1"
RAW_MASK_CACHE_FORMAT = "mcwiz_raw_mask_cache_v1"
RAW_MASK_TILE_MAGIC = b"MCRMSK1\0"
RAW_MASK_TILE_VERSION = 1
RAW_MASK_TILE_BIT_ORDER = "(y_index * 16 + z) * 16 + x"
RAW_MASK_REGION_MAGIC = b"MCRMRG1\0"
RAW_MASK_REGION_VERSION = 1
RAW_MASK_REGION_MODE_BYTES = 32
RAW_MASK_REGION_HEADER = ">8siiiiiiqqq32s"
RAW_MASK_REGION_INDEX_ENTRY = ">B3xiiiiqq"
RAW_MASK_REGION_INDEX_ORDER = "local_cx * 32 + local_cz"
RAW_DIFF_BIT_ORDER = "(y_index * 512 + z) * 512 + x"
CONTEXTUAL_PART_FORMAT = "mcwiz_contextual_component_part_v1"
# Raise when the rules of `filter_contextual_raw_mask_region` change, so that checkpoints made
# under the old rules are not resumed. 2: dripleaf stems are no trunks; an ancient city block
# where the clean world holds sculk is no build evidence; ores and coral are no build evidence.
# 3: coral far from every reef of the clean world is build evidence again.
CONTEXTUAL_FILTER_RULES = 3
CONTEXTUAL_WORK_DIR = "_contextual_work"
CONTEXTUAL_PART_DIR = "parts"
STATS_MODE_BASIC = "basic"
STATS_MODE_RICH = "rich"
STATS_MODES = {STATS_MODE_BASIC, STATS_MODE_RICH}
MAX_RICH_STITCH_REGIONS = 10
MAX_PYTHON_BORDER_FRAGMENTS = 150_000
MAX_PYTHON_BORDER_VOXELS = 5_000_000
COMPONENT_SOURCE_TARGET_SOLID = "target-solid"
COMPONENT_SOURCE_ALL = "all"
COMPONENT_SOURCE_ADDED = "added"
COMPONENT_SOURCE_REPLACED = "replaced"
COMPONENT_SOURCES = {
    COMPONENT_SOURCE_TARGET_SOLID,
    COMPONENT_SOURCE_ALL,
    COMPONENT_SOURCE_ADDED,
    COMPONENT_SOURCE_REPLACED,
}
REVIEW_ACCEPTED = "accepted"
REVIEW_REJECTED_HARD = "rejected_hard"
REVIEW_REJECTED_IGNORE = "rejected_ignore"
REVIEW_PENDING = "pending"
VERIFIED_REVIEW_STATES = {REVIEW_ACCEPTED, REVIEW_REJECTED_HARD, REVIEW_REJECTED_IGNORE}

CAVE_CONTEXT_MARGIN = 4
BUILD_PROTECTION_RADIUS = 3
TRIAL_CHAMBER_EXPAND = 4
VEGETATION_SURFACE_DEPTH = 8
VEGETATION_BUILD_PROTECTION_RADIUS = 4
LANDSCAPE_SHELL_DEPTH = 8
LANDSCAPE_MIN_FOOTPRINT_COLUMNS = 128
LANDSCAPE_MIN_SHELL_RATIO = 0.60
LANDSCAPE_MIN_MATERIAL_RATIO = 0.55
LANDSCAPE_MAX_STRUCTURAL_RATIO = 0.08
SOFT_PRESERVE_STRUCTURAL_RADIUS = 3
NOISE_EXAMPLE_LIMIT = 20

AIR_BLOCKS = {"air", "cave_air", "void_air"}
FLUID_BLOCKS = {"water", "lava"}
GEOLOGICAL_CAVE_NOISE_BLOCKS = {
    "tuff",
    "deepslate",
    "gravel",
    "dirt",
    "coarse_dirt",
    "rooted_dirt",
    "granite",
    "diorite",
    "andesite",
    "coal_ore",
    "deepslate_coal_ore",
    "copper_ore",
    "deepslate_copper_ore",
}
SCULK_NOISE_BLOCKS = {
    "sculk",
    "sculk_vein",
    "sculk_sensor",
    "sculk_catalyst",
    "sculk_shrieker",
}
DRIPSTONE_NOISE_BLOCKS = {
    "pointed_dripstone",
    "dripstone_block",
}
LUSH_GEODE_NOISE_BLOCKS = {
    "cave_vines",
    "cave_vines_plant",
    "spore_blossom",
    "moss_carpet",
    "moss_block",
    "glow_lichen",
    "small_amethyst_bud",
    "medium_amethyst_bud",
    "large_amethyst_bud",
    "amethyst_cluster",
}
SNOW_LAYER_NOISE_BLOCKS = {"snow"}
NATURAL_VEGETATION_TOKENS = (
    "leaves",
    "vine",
    "vines",
    "sapling",
    "azalea",
    "roots",
    "bamboo",
    "cactus",
    "sugar_cane",
    "cocoa",
    "mushroom",
    "grass",
    "fern",
    "flower",
    "kelp",
    "seagrass",
    "moss",
)
NATURAL_TREE_WOOD_SUFFIXES = (
    "_log",
    "_wood",
    "_stem",
    "_hyphae",
)
# Named like a trunk, but a plant of lush caves. A trunk far below the surface is build evidence;
# this one grows there by itself, at other places in every generation.
NON_TREE_STEM_BASES = {"big_dripleaf_stem"}
# The generator scatters sculk patches over an ancient city and swaps these city blocks for sculk,
# at other places in every generation. `smooth_basalt` is the shell of a geode a patch ran into.
SCULK_PATCH_HOSTS = {
    "deepslate_bricks", "cracked_deepslate_bricks", "deepslate_tiles", "cracked_deepslate_tiles",
    "cobbled_deepslate", "polished_deepslate", "smooth_basalt",
}
# Generated blocks whose names hold a build evidence token by coincidence: `redstone` in the
# redstone ores, `wall` in the coral wall fans. Ore blobs and coral reefs come out differently in
# every generation.
NATURAL_NAME_SUFFIXES_WITHOUT_EVIDENCE = ("_ore",)
NATURAL_NAME_TOKENS_WITHOUT_EVIDENCE = ("coral",)
# A reef grows in the same waters in every generation, though not at the same blocks: in three reef
# regions of PepeLand 9 all 34544 changed coral voxels lie within 16 columns of coral of the clean
# world, 99% of them within 4. Coral with none of the clean world's coral this near was set there by
# a player, in a pond, an aquarium, or a fountain, and is build evidence (`build_player_coral_mask`).
REEF_CONTEXT_RADIUS = 16
LANDSCAPE_MATERIAL_BASES = {
    "grass_block",
    "dirt",
    "coarse_dirt",
    "rooted_dirt",
    "podzol",
    "mycelium",
    "moss_block",
    "moss_carpet",
    "snow",
    "snow_block",
    "sand",
    "red_sand",
    "gravel",
    "clay",
    "mud",
    "packed_mud",
    "stone",
    "cobblestone",
    "mossy_cobblestone",
    "deepslate",
    "cobbled_deepslate",
    "tuff",
    "calcite",
    "dripstone_block",
    "basalt",
    "smooth_basalt",
    "blackstone",
    "netherrack",
    "end_stone",
    "granite",
    "diorite",
    "andesite",
    "terracotta",
    "white_terracotta",
    "orange_terracotta",
    "magenta_terracotta",
    "light_blue_terracotta",
    "yellow_terracotta",
    "lime_terracotta",
    "pink_terracotta",
    "gray_terracotta",
    "light_gray_terracotta",
    "cyan_terracotta",
    "purple_terracotta",
    "blue_terracotta",
    "brown_terracotta",
    "green_terracotta",
    "red_terracotta",
    "black_terracotta",
}
LANDSCAPE_MATERIAL_TOKENS = (
    "nylium",
    "concrete_powder",
)
MICRO_BUILD_EVIDENCE_BASES = {
    "torch",
    "wall_torch",
    "soul_torch",
    "soul_wall_torch",
    "redstone_torch",
    "redstone_wall_torch",
    "lantern",
    "soul_lantern",
    "lever",
    "rail",
    "powered_rail",
    "detector_rail",
    "activator_rail",
}
MICRO_BUILD_EVIDENCE_TOKENS = (
    "sign",
    "button",
    "pressure_plate",
)
TRIAL_CHAMBER_MATERIAL_TOKENS = (
    "tuff",
    "copper",
    "trial_spawner",
    "vault",
    "heavy_core",
)
SURFACE_IGNORED_TOKENS = (
    "air",
    "water",
    "lava",
    "leaves",
    "log",
    "stem",
    "grass",
    "fern",
    "flower",
    "sapling",
    "vines",
    "vine",
    "mushroom",
    "snow",
    "kelp",
    "seagrass",
    "bamboo",
    "cactus",
    "sugar_cane",
)
BUILD_EVIDENCE_TOKENS = (
    "chest",
    "barrel",
    "furnace",
    "smoker",
    "blast_furnace",
    "crafting_table",
    "anvil",
    "enchanting_table",
    "brewing_stand",
    "hopper",
    "dispenser",
    "dropper",
    "redstone",
    "copper",
    "repeater",
    "comparator",
    "piston",
    "observer",
    "lever",
    "button",
    "pressure_plate",
    "rail",
    "door",
    "trapdoor",
    "fence_gate",
    "sign",
    "lantern",
    "torch",
    "lamp",
    "sea_lantern",
    "glowstone",
    "glass",
    "concrete",
    "wool",
    "terracotta",
    "planks",
    "wood_",
    "log",
    "slab",
    "stairs",
    "wall",
    "bricks",
    "brick",
    "smooth_",
    "polished",
    "cut_",
    "chiseled",
    "chain",
    "iron_bars",
)
NOISE_REASON_CODES = {
    "geological_deposit": 1,
    "sculk_spread": 2,
    "dripstone_growth": 3,
    "lush_geode_growth": 4,
    "clean_source_fluid": 5,
    "trial_chamber_mismatch": 6,
    "snow_layer_noise": 7,
    "surface_vegetation_noise": 8,
}
NOISE_CODE_REASONS = {v: k for k, v in NOISE_REASON_CODES.items()}


@dataclass(frozen=True)
class DiffProposal:
    id: str
    parent_id: str | None
    origin: tuple[int, int, int]
    shape: tuple[int, int, int]
    mask: np.ndarray
    stats: dict
    category_hint: str

    def to_json(self) -> dict:
        width, height, length = self.shape
        return {
            "format": DIFF_PROPOSAL_FORMAT,
            "id": self.id,
            "parent_id": self.parent_id,
            "source_type": "diff_proposal",
            "review_status": REVIEW_PENDING,
            "category": self.category_hint,
            "primary_category": self.category_hint,
            "tags": [],
            "origin": {"x": self.origin[0], "y": self.origin[1], "z": self.origin[2]},
            "dimensions": {"width": width, "height": height, "length": length},
            "included_blocks": int(self.mask.sum()),
            "mask_bit_order": "(y * length + z) * width + x",
            "mask_bits_base64": encode_mask_bits(self.mask),
            "column_mask": build_column_mask(self.mask),
            "stats": self.stats,
        }


@dataclass(frozen=True)
class ReviewRecord:
    id: str
    status: str
    category: str
    tags: tuple[str, ...]
    origin: tuple[int, int, int]
    shape: tuple[int, int, int]
    mask: np.ndarray
    source: str


@dataclass(frozen=True)
class RawRegionDiff:
    region: tuple[int, int]
    y_min: int
    y_max: int
    added: np.ndarray
    removed: np.ndarray
    replaced: np.ndarray
    missing_clean_chunks: tuple[tuple[int, int], ...] = ()

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.added.shape


@dataclass(frozen=True)
class TrialChamberContext:
    boxes: tuple[tuple[int, int, int, int, int, int], ...] = ()
    suspect_chunks: frozenset[tuple[int, int]] = frozenset()


class RegionBlockAccessor:
    """Lazy world block accessor backed by region-section parsing."""

    def __init__(
        self,
        world_dir: str | Path,
        palette: BlockPalette,
        air_id: int,
        loader=load_region_sections,
        max_cached_regions: int | None = 8,
    ):
        self.world_dir = Path(world_dir)
        self.region_dir = overworld_region_dir(self.world_dir)
        self.palette = palette
        self.air_id = air_id
        self.loader = loader
        self.max_cached_regions = max_cached_regions
        self._regions: OrderedDict[
            tuple[int, int],
            dict[tuple[int, int], dict[int, np.ndarray]],
        ] = OrderedDict()

    def region_chunks(self, region: tuple[int, int]) -> dict[tuple[int, int], dict[int, np.ndarray]]:
        if region in self._regions:
            self._regions.move_to_end(region)
            return self._regions[region]
        rx, rz = region
        path = self.region_dir / f"r.{rx}.{rz}.mca"
        chunks = self.loader(path, self.palette) if path.exists() else {}
        self._regions[region] = chunks
        if self.max_cached_regions is not None:
            while len(self._regions) > self.max_cached_regions:
                self._regions.popitem(last=False)
        return chunks

    def block_id(self, world_x: int, world_y: int, world_z: int) -> int:
        chunk_x = world_x // SECTION_SIZE
        chunk_z = world_z // SECTION_SIZE
        region = (chunk_x // CHUNKS_PER_REGION, chunk_z // CHUNKS_PER_REGION)
        local_cx = chunk_x - region[0] * CHUNKS_PER_REGION
        local_cz = chunk_z - region[1] * CHUNKS_PER_REGION
        local_x = world_x - chunk_x * SECTION_SIZE
        local_z = world_z - chunk_z * SECTION_SIZE
        return block_id_from_chunks(
            self.region_chunks(region),
            local_cx,
            local_cz,
            world_y,
            local_x,
            local_z,
            self.air_id,
        )


def block_id_from_chunks(
    chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    local_cx: int,
    local_cz: int,
    world_y: int,
    local_x: int,
    local_z: int,
    air_id: int,
) -> int:
    section_y = world_y // SECTION_SIZE
    section = chunks.get((local_cx, local_cz), {}).get(section_y)
    if section is None:
        return air_id
    local_y = world_y - section_y * SECTION_SIZE
    return int(section[int(local_x), int(local_y), int(local_z)])


def palette_name(palette: BlockPalette, block_id: int) -> str:
    return palette.id_to_block.get(int(block_id), "")


def base_block_name(name: str) -> str:
    return name.split("[", 1)[0].removeprefix("minecraft:")


def is_air_name(name: str) -> bool:
    return base_block_name(name) in AIR_BLOCKS


def is_fluid_name(name: str) -> bool:
    return base_block_name(name) in FLUID_BLOCKS


def fluid_kind(name: str) -> str | None:
    base = base_block_name(name)
    return base if base in FLUID_BLOCKS else None


def is_fluid_source_name(name: str) -> bool:
    base = base_block_name(name)
    if base not in FLUID_BLOCKS:
        return False
    return "[level=" not in name or "level=0" in name


def is_surface_solid_name(name: str) -> bool:
    base = base_block_name(name)
    if base in AIR_BLOCKS or base in FLUID_BLOCKS:
        return False
    return not any(token in base for token in SURFACE_IGNORED_TOKENS)


def is_build_evidence_name(name: str) -> bool:
    return is_structural_build_evidence_name(name) or is_micro_build_evidence_name(name)


def is_structural_build_evidence_name(name: str) -> bool:
    base = base_block_name(name)
    if base in GEOLOGICAL_CAVE_NOISE_BLOCKS:
        return False
    if is_natural_vegetation_name(name):
        return False
    if base.endswith(NATURAL_NAME_SUFFIXES_WITHOUT_EVIDENCE):
        return False
    if any(token in base for token in NATURAL_NAME_TOKENS_WITHOUT_EVIDENCE):
        return False
    if is_micro_build_evidence_name(name):
        return False
    if is_stripped_tree_wood_name(name):
        return True
    return any(token in base for token in BUILD_EVIDENCE_TOKENS)


def is_micro_build_evidence_name(name: str) -> bool:
    base = base_block_name(name)
    if base in {"sea_lantern", "redstone_lamp"}:
        return False
    return base in MICRO_BUILD_EVIDENCE_BASES or any(token in base for token in MICRO_BUILD_EVIDENCE_TOKENS)


def is_stripped_tree_wood_name(name: str) -> bool:
    base = base_block_name(name)
    return base.startswith("stripped_") and base.endswith(NATURAL_TREE_WOOD_SUFFIXES)


def is_natural_tree_wood_name(name: str) -> bool:
    base = base_block_name(name)
    if base in NON_TREE_STEM_BASES:
        return False
    return not base.startswith("stripped_") and base.endswith(NATURAL_TREE_WOOD_SUFFIXES)


def is_natural_vegetation_name(name: str) -> bool:
    base = base_block_name(name)
    if is_natural_tree_wood_name(name) or base in NON_TREE_STEM_BASES:
        return True
    return any(token in base for token in NATURAL_VEGETATION_TOKENS)


def is_landscape_material_name(name: str) -> bool:
    base = base_block_name(name)
    return base in LANDSCAPE_MATERIAL_BASES or any(token in base for token in LANDSCAPE_MATERIAL_TOKENS)


def is_snow_layer_noise_name(name: str) -> bool:
    return base_block_name(name) in SNOW_LAYER_NOISE_BLOCKS


def cave_noise_reason(name: str) -> str | None:
    base = base_block_name(name)
    if base in GEOLOGICAL_CAVE_NOISE_BLOCKS:
        return "geological_deposit"
    if base in SCULK_NOISE_BLOCKS:
        return "sculk_spread"
    if base in DRIPSTONE_NOISE_BLOCKS:
        return "dripstone_growth"
    if base in LUSH_GEODE_NOISE_BLOCKS:
        return "lush_geode_growth"
    return None


def is_trial_chamber_material_name(name: str) -> bool:
    base = base_block_name(name)
    return any(token in base for token in TRIAL_CHAMBER_MATERIAL_TOKENS)


def ids_matching(palette: BlockPalette, predicate) -> np.ndarray:
    ids = [block_id for block_id, name in palette.id_to_block.items() if predicate(name)]
    return np.asarray(ids, dtype=np.int32)


def ids_for_base_names(palette: BlockPalette, bases: set[str]) -> np.ndarray:
    return ids_matching(palette, lambda name: base_block_name(name) in bases)


def _id_table(ids: np.ndarray) -> np.ndarray:
    """Lookup table for `_in_ids`. Its last entry is False and stands for every id beyond the table."""
    ids = np.asarray(ids, dtype=np.int64).ravel()
    table = np.zeros(int(ids.max()) + 2 if ids.size else 1, dtype=bool)
    table[ids] = True
    return table


def _in_ids(blocks: np.ndarray, table: np.ndarray) -> np.ndarray:
    """`np.isin(blocks, ids)` for palette ids, by `_id_table(ids)`.

    Asked one chunk section at a time, `np.isin` is nearly all overhead: it was half the time of
    the contextual filter.
    """
    return table.take(blocks, mode="clip")


def _region_section_slices(
    chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    shape: tuple[int, int, int],
    y_min: int,
) -> Iterable[tuple[slice, slice, slice, np.ndarray]]:
    section_y0 = y_min // SECTION_SIZE
    section_y1 = (y_min + shape[1] - 1) // SECTION_SIZE
    for local_cx in range(CHUNKS_PER_REGION):
        x_slice = slice(local_cx * SECTION_SIZE, (local_cx + 1) * SECTION_SIZE)
        for local_cz in range(CHUNKS_PER_REGION):
            sections = chunks.get((local_cx, local_cz), {})
            if not sections:
                continue
            z_slice = slice(local_cz * SECTION_SIZE, (local_cz + 1) * SECTION_SIZE)
            for section_y in range(section_y0, section_y1 + 1):
                section = sections.get(section_y)
                if section is None:
                    continue
                section_y0_world = section_y * SECTION_SIZE
                src_y0 = max(y_min, section_y0_world)
                src_y1 = min(y_min + shape[1], section_y0_world + SECTION_SIZE)
                if src_y1 <= src_y0:
                    continue
                local_y = slice(src_y0 - section_y0_world, src_y1 - section_y0_world)
                y_slice = slice(src_y0 - y_min, src_y1 - y_min)
                yield x_slice, y_slice, z_slice, section[:, local_y, :]


def apply_target_id_reason(
    reason_codes: np.ndarray,
    source_mask: np.ndarray,
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    y_min: int,
    ids: np.ndarray,
    code: int,
    eligible_mask: np.ndarray,
) -> None:
    if ids.size == 0:
        return
    table = _id_table(ids)
    for x_slice, y_slice, z_slice, target in _region_section_slices(target_chunks, source_mask.shape, y_min):
        eligible = eligible_mask[x_slice, y_slice, z_slice] & source_mask[x_slice, y_slice, z_slice]
        if not eligible.any():
            continue
        matches = _in_ids(target, table)
        if not matches.any():
            continue
        out = reason_codes[x_slice, y_slice, z_slice]
        set_mask = eligible & matches & (out == 0)
        if set_mask.any():
            out[set_mask] = code


def build_target_match_mask(
    shape: tuple[int, int, int],
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    y_min: int,
    ids: np.ndarray,
    source_mask: np.ndarray | None = None,
) -> np.ndarray:
    matches = np.zeros(shape, dtype=bool)
    if ids.size == 0:
        return matches
    table = _id_table(ids)
    for x_slice, y_slice, z_slice, target in _region_section_slices(target_chunks, shape, y_min):
        local = _in_ids(target, table)
        if source_mask is not None:
            local &= source_mask[x_slice, y_slice, z_slice]
        if local.any():
            matches[x_slice, y_slice, z_slice] = local
    return matches


def apply_trial_chamber_reason(
    reason_codes: np.ndarray,
    source_mask: np.ndarray,
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    region: tuple[int, int],
    y_min: int,
    trial_context: TrialChamberContext,
    trial_ids: np.ndarray,
    cave_mask: np.ndarray,
) -> None:
    if trial_ids.size == 0 or (not trial_context.boxes and not trial_context.suspect_chunks):
        return
    world_x0 = region[0] * REGION_SIZE
    world_z0 = region[1] * REGION_SIZE
    code = NOISE_REASON_CODES["trial_chamber_mismatch"]
    trial_table = _id_table(trial_ids)

    for x_slice, y_slice, z_slice, target in _region_section_slices(target_chunks, source_mask.shape, y_min):
        eligible = source_mask[x_slice, y_slice, z_slice] & cave_mask[x_slice, y_slice, z_slice]
        if not eligible.any():
            continue
        matches = _in_ids(target, trial_table)
        if not matches.any():
            continue

        context_mask = np.zeros(matches.shape, dtype=bool)
        local_cx = x_slice.start // SECTION_SIZE
        local_cz = z_slice.start // SECTION_SIZE
        world_chunk = (
            region[0] * CHUNKS_PER_REGION + local_cx,
            region[1] * CHUNKS_PER_REGION + local_cz,
        )
        if world_chunk in trial_context.suspect_chunks:
            context_mask[:] = True

        section_world_x0 = world_x0 + x_slice.start
        section_world_z0 = world_z0 + z_slice.start
        section_world_y0 = y_min + y_slice.start
        section_world_y1 = y_min + y_slice.stop - 1
        section_world_x1 = section_world_x0 + matches.shape[0] - 1
        section_world_z1 = section_world_z0 + matches.shape[2] - 1
        for box_x0, box_y0, box_z0, box_x1, box_y1, box_z1 in trial_context.boxes:
            ix0 = max(section_world_x0, box_x0)
            iy0 = max(section_world_y0, box_y0)
            iz0 = max(section_world_z0, box_z0)
            ix1 = min(section_world_x1, box_x1)
            iy1 = min(section_world_y1, box_y1)
            iz1 = min(section_world_z1, box_z1)
            if ix0 <= ix1 and iy0 <= iy1 and iz0 <= iz1:
                context_mask[
                    ix0 - section_world_x0: ix1 - section_world_x0 + 1,
                    iy0 - section_world_y0: iy1 - section_world_y0 + 1,
                    iz0 - section_world_z0: iz1 - section_world_z0 + 1,
                ] = True

        out = reason_codes[x_slice, y_slice, z_slice]
        set_mask = eligible & matches & context_mask & (out == 0)
        if set_mask.any():
            out[set_mask] = code


def world_xz_to_region_local(world_x: int, world_z: int) -> tuple[tuple[int, int], int, int, int, int]:
    chunk_x = world_x // SECTION_SIZE
    chunk_z = world_z // SECTION_SIZE
    region = (chunk_x // CHUNKS_PER_REGION, chunk_z // CHUNKS_PER_REGION)
    local_cx = chunk_x - region[0] * CHUNKS_PER_REGION
    local_cz = chunk_z - region[1] * CHUNKS_PER_REGION
    local_x = world_x - chunk_x * SECTION_SIZE
    local_z = world_z - chunk_z * SECTION_SIZE
    return region, local_cx, local_cz, local_x, local_z


def mask_includes_world(mask: np.ndarray, region: tuple[int, int], y_min: int, world_x: int, world_y: int, world_z: int) -> bool:
    point_region, _, _, _, _ = world_xz_to_region_local(world_x, world_z)
    if point_region != region:
        return False
    local_x = world_x - region[0] * REGION_SIZE
    local_z = world_z - region[1] * REGION_SIZE
    y_index = world_y - y_min
    if not (0 <= local_x < mask.shape[0] and 0 <= y_index < mask.shape[1] and 0 <= local_z < mask.shape[2]):
        return False
    return bool(mask[int(local_x), int(y_index), int(local_z)])


def _scan_completed_regions(output_dir: Path) -> set[tuple[int, int]]:
    """Find regions that have a completed JSONL file."""
    done = set()
    pattern = re.compile(r"^r\.(-?\d+)\.(-?\d+)\.jsonl$")
    for f in output_dir.iterdir():
        m = pattern.match(f.name)
        if m:
            done.add((int(m.group(1)), int(m.group(2))))
    return done


def _scan_completed_raw_regions(raw_dir: Path) -> set[tuple[int, int]]:
    """Find completed raw region files and ignore corrupt partial writes."""
    done = set()
    required = {"format", "region", "shape", "y_min", "y_max", "added_bits", "removed_bits", "replaced_bits"}
    for raw_file in raw_dir.glob("r.*.*.npz"):
        try:
            with np.load(raw_file, allow_pickle=False) as data:
                if not required.issubset(set(data.files)):
                    continue
                if str(data["format"].item()) != RAW_REGION_DIFF_FORMAT:
                    continue
                region = tuple(int(v) for v in data["region"])
                if len(region) != 2:
                    continue
                done.add((region[0], region[1]))
        except Exception:
            continue
    return done


def _scan_completed_raw_mask_regions(
    regions_dir: Path,
    mode: str,
    y_min: int,
    y_count: int,
) -> set[tuple[int, int]]:
    """Find completed server-ready raw mask region bundles and ignore corrupt partial writes."""
    done = set()
    for region_file in regions_dir.glob("r.*.*.mcrmaskregion"):
        try:
            header = read_raw_mask_region_header(region_file)
            if header["mode"] != mode:
                continue
            if header["y_min"] != y_min or header["y_count"] != y_count:
                continue
            done.add((header["region_x"], header["region_z"]))
        except Exception:
            continue
    return done


def _process_region(args: tuple) -> dict:
    """Worker function: process one region and write proposals to a JSONL file."""
    (
        target_region_path_str, clean_region_path_str, palette_data,
        output_dir_str, y_min, y_max,
        min_changed_voxels, min_changed_columns, max_component_x,
        max_component_z, require_clean_coverage, component_source,
        column_close_radius, max_y_gap, max_proposals_for_region,
    ) = args

    target_region_path = Path(target_region_path_str)
    clean_region_path = Path(clean_region_path_str)
    output_dir = Path(output_dir_str)

    palette = BlockPalette(
        block_to_id=dict(palette_data["block_to_id"]),
        id_to_block={int(k): v for k, v in palette_data["id_to_block"].items()},
        group_variants=palette_data["group_variants"],
    )
    air_id = palette.get_or_add(BlockState("minecraft:air"))

    region_x, region_z = region_coords(target_region_path)
    target_local_chunks = read_present_local_chunks(target_region_path)
    clean_local_chunks = read_present_local_chunks(clean_region_path)
    clean_chunks = load_region_sections(clean_region_path, palette)
    target_chunks = load_region_sections(target_region_path, palette)

    jsonl_path = output_dir / f"r.{region_x}.{region_z}.jsonl"
    tmp_path = output_dir / f".tmp-r.{region_x}.{region_z}.jsonl"
    raw_path = output_dir / "raw_regions" / f"r.{region_x}.{region_z}.npz"

    raw_diff = build_raw_region_diff(
        clean_chunks=clean_chunks,
        target_chunks=target_chunks,
        target_local_chunks=target_local_chunks,
        clean_local_chunks=clean_local_chunks,
        region=(region_x, region_z),
        y_min=y_min,
        y_max=y_max,
        air_id=air_id,
        require_clean_coverage=require_clean_coverage,
    )
    save_raw_region_diff(raw_diff, raw_path)
    proposals = componentize_raw_region_diff(
        raw_diff,
        min_changed_voxels=min_changed_voxels,
        min_changed_columns=min_changed_columns,
        max_component_x=max_component_x,
        max_component_z=max_component_z,
        component_source=component_source,
        column_close_radius=column_close_radius,
        max_y_gap=max_y_gap,
    )
    if max_proposals_for_region is not None:
        proposals = proposals[:max(0, int(max_proposals_for_region))]

    with open(tmp_path, "w") as out:
        for proposal in proposals:
            data = proposal.to_json()
            out.write(json.dumps(data, separators=(",", ":")) + "\n")

    # Atomic rename: only creates the final .jsonl if region fully completed
    tmp_path.replace(jsonl_path)

    return {
        "region": f"r.{region_x}.{region_z}.mca",
        "proposals": len(proposals),
        "skipped_missing_clean_chunks": len(raw_diff.missing_clean_chunks),
        "raw_diff": str(raw_path),
    }


def _process_raw_region(args: tuple) -> dict:
    (
        target_region_path_str, clean_region_path_str, palette_data,
        output_dir_str, y_min, y_max, require_clean_coverage, mode,
    ) = args

    target_region_path = Path(target_region_path_str)
    clean_region_path = Path(clean_region_path_str)
    output_dir = Path(output_dir_str)

    palette = BlockPalette(
        block_to_id=dict(palette_data["block_to_id"]),
        id_to_block={int(k): v for k, v in palette_data["id_to_block"].items()},
        group_variants=palette_data["group_variants"],
    )
    air_id = palette.get_or_add(BlockState("minecraft:air"))

    region_x, region_z = region_coords(target_region_path)
    target_local_chunks = read_present_local_chunks(target_region_path)
    clean_local_chunks = read_present_local_chunks(clean_region_path)
    clean_chunks = load_region_sections(clean_region_path, palette)
    target_chunks = load_region_sections(target_region_path, palette)

    raw_diff = build_raw_region_diff(
        clean_chunks=clean_chunks,
        target_chunks=target_chunks,
        target_local_chunks=target_local_chunks,
        clean_local_chunks=clean_local_chunks,
        region=(region_x, region_z),
        y_min=y_min,
        y_max=y_max,
        air_id=air_id,
        require_clean_coverage=require_clean_coverage,
    )
    region_path = output_dir / "raw-mask-cache" / "regions" / f"r.{region_x}.{region_z}.mcrmaskregion"
    region_stats = write_raw_mask_region_bundle(region_path, raw_diff, mode=mode)
    changed_voxels = int(raw_diff.added.sum() + raw_diff.removed.sum() + raw_diff.replaced.sum())
    return {
        "region": f"r.{region_x}.{region_z}.mca",
        "changed_voxels": changed_voxels,
        "included_voxels": region_stats["included_voxels"],
        "tiles": region_stats["tiles"],
        "skipped_missing_clean_chunks": len(raw_diff.missing_clean_chunks),
        "raw_mask_region": str(region_path),
    }


def generate_raw_diffs(
    clean_world_dir: str | Path,
    target_world_dir: str | Path,
    output_dir: str | Path,
    palette_path: str | Path,
    y_min: int = -64,
    y_max: int = 320,
    mode: str = COMPONENT_SOURCE_TARGET_SOLID,
    max_regions: int | None = None,
    require_clean_coverage: bool = True,
    workers: int = 0,
) -> dict:
    """Generate server-ready raw mask region bundles from clean-vs-target diffs."""
    if mode not in COMPONENT_SOURCES:
        raise ValueError(f"Unsupported raw mask mode: {mode!r}")
    clean_world_dir = Path(clean_world_dir)
    target_world_dir = Path(target_world_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    palette = BlockPalette.load(palette_path)
    palette.get_or_add(BlockState("minecraft:air"))

    clean_region_dir = overworld_region_dir(clean_world_dir)
    target_region_dir = overworld_region_dir(target_world_dir)
    target_regions = sorted(target_region_dir.glob("*.mca"))
    common_regions = [r for r in target_regions if (clean_region_dir / r.name).exists()]
    if max_regions is not None:
        common_regions = common_regions[:max_regions]

    aligned_y_min = _floor_to_section(y_min)
    aligned_y_count = _ceil_to_section(y_max) - aligned_y_min
    cache_dir = output_dir / "raw-mask-cache"
    regions_dir = cache_dir / "regions"
    regions_dir.mkdir(parents=True, exist_ok=True)
    done_regions = _scan_completed_raw_mask_regions(
        regions_dir,
        mode=mode,
        y_min=aligned_y_min,
        y_count=aligned_y_count,
    )
    remaining = [
        r for r in common_regions
        if region_coords(r) not in done_regions
    ]

    print(f"Regions: {len(common_regions)} total, {len(done_regions)} mask regions already done, {len(remaining)} remaining")
    if workers <= 0:
        workers = max(1, min((os.cpu_count() or 2) - 1, 4))
    print(f"Using {workers} worker processes")

    palette_data = {
        "block_to_id": palette.block_to_id,
        "id_to_block": {str(k): v for k, v in palette.id_to_block.items()},
        "group_variants": palette.group_variants,
    }
    work_items = [
        (
            str(r), str(clean_region_dir / r.name), palette_data,
            str(output_dir), y_min, y_max, require_clean_coverage, mode,
        )
        for r in remaining
    ]

    total_changed_voxels = 0
    total_included_voxels = 0
    total_tiles = 0
    skipped_missing_clean_chunks = 0
    start_time = time.time()

    if workers == 1:
        for i, item in enumerate(work_items):
            result = _process_raw_region(item)
            total_changed_voxels += result["changed_voxels"]
            total_included_voxels += result["included_voxels"]
            total_tiles += result["tiles"]
            skipped_missing_clean_chunks += result["skipped_missing_clean_chunks"]
            _print_raw_progress(i, len(remaining), result, start_time)
    else:
        with Pool(workers) as pool:
            for i, result in enumerate(pool.imap_unordered(_process_raw_region, work_items)):
                total_changed_voxels += result["changed_voxels"]
                total_included_voxels += result["included_voxels"]
                total_tiles += result["tiles"]
                skipped_missing_clean_chunks += result["skipped_missing_clean_chunks"]
                _print_raw_progress(i, len(remaining), result, start_time)

    manifest = write_raw_mask_cache_manifest(cache_dir, mode=mode, y_min=aligned_y_min, y_count=aligned_y_count)

    config = {
        "format": RAW_MASK_CACHE_FORMAT,
        "source": "direct_region_bundled_raw_mask",
        "clean_world_dir": str(clean_world_dir),
        "target_world_dir": str(target_world_dir),
        "palette_path": str(palette_path),
        "y_min": y_min,
        "y_max": y_max,
        "mode": mode,
        "require_clean_coverage": require_clean_coverage,
        "raw_mask_cache_dir": str(cache_dir),
        "skipped_missing_clean_chunks": skipped_missing_clean_chunks,
        "cache_version": manifest["cache_version"],
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    palette.save(output_dir / "palette.json")
    elapsed = time.time() - start_time
    print(
        f"\nDone. {len(remaining)} raw mask regions, "
        f"{total_changed_voxels} changed voxels, {total_included_voxels} included voxels "
        f"in {elapsed:.0f}s"
    )
    return {
        "regions": len(common_regions),
        "raw_regions": len(remaining),
        "raw_mask_regions": len(remaining),
        "tiles": total_tiles,
        "changed_voxels": total_changed_voxels,
        "included_voxels": total_included_voxels,
        "skipped_missing_clean_chunks": skipped_missing_clean_chunks,
        "cache_version": manifest["cache_version"],
        "raw_mask_cache_dir": str(cache_dir),
        "output_dir": str(output_dir),
    }


def generate_diff_proposals(
    clean_world_dir: str | Path,
    target_world_dir: str | Path,
    output_dir: str | Path,
    palette_path: str | Path,
    tile_shape: tuple[int, int, int] = (64, 64, 64),
    x_stride: int = 64,
    z_stride: int = 64,
    y_stride: int = 64,
    y_min: int = -64,
    y_max: int = 320,
    max_regions: int | None = None,
    max_proposals: int | None = None,
    min_changed_voxels: int = 8,
    min_changed_columns: int = 2,
    max_component_x: int = 128,
    max_component_z: int = 128,
    component_source: str = COMPONENT_SOURCE_TARGET_SOLID,
    column_close_radius: int = 1,
    max_y_gap: int = 3,
    require_clean_coverage: bool = True,
    workers: int = 0,
) -> dict:
    """Generate raw clean-vs-target diffs and derived 3D proposals."""
    if component_source not in COMPONENT_SOURCES:
        raise ValueError(f"Unsupported component_source: {component_source!r}")
    clean_world_dir = Path(clean_world_dir)
    target_world_dir = Path(target_world_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    palette = BlockPalette.load(palette_path)
    air_id = palette.get_or_add(BlockState("minecraft:air"))

    clean_region_dir = overworld_region_dir(clean_world_dir)
    target_region_dir = overworld_region_dir(target_world_dir)
    target_regions = sorted(target_region_dir.glob("*.mca"))
    common_regions = [r for r in target_regions if (clean_region_dir / r.name).exists()]
    if max_regions is not None:
        common_regions = common_regions[:max_regions]

    done_regions = _scan_completed_regions(output_dir)
    remaining = [
        r for r in common_regions
        if region_coords(r) not in done_regions
    ]

    print(f"Regions: {len(common_regions)} total, {len(done_regions)} already done, {len(remaining)} remaining")

    if not remaining:
        print("Nothing to do.")
        return {
            "proposals": 0,
            "regions": len(common_regions),
            "skipped_missing_clean_chunks": 0,
            "output_dir": str(output_dir),
        }

    if workers <= 0:
        workers = max(1, min((os.cpu_count() or 2) - 1, 4))
    if max_proposals is not None:
        workers = 1
    print(f"Using {workers} worker processes")

    palette_data = {
        "block_to_id": palette.block_to_id,
        "id_to_block": {str(k): v for k, v in palette.id_to_block.items()},
        "group_variants": palette.group_variants,
    }

    work_items = [
        (
            str(r), str(clean_region_dir / r.name), palette_data,
            str(output_dir), y_min, y_max,
            min_changed_voxels, min_changed_columns, max_component_x,
            max_component_z, require_clean_coverage, component_source,
            column_close_radius, max_y_gap, None,
        )
        for r in remaining
    ]

    total_proposals = 0
    skipped_missing_clean_chunks = 0
    start_time = time.time()

    if workers == 1:
        for i, item in enumerate(work_items):
            if max_proposals is not None and total_proposals >= max_proposals:
                break
            if max_proposals is not None:
                item = item[:-1] + (max_proposals - total_proposals,)
            result = _process_region(item)
            total_proposals += result["proposals"]
            skipped_missing_clean_chunks += result["skipped_missing_clean_chunks"]
            _print_progress(i, len(remaining), result, start_time)
    else:
        with Pool(workers) as pool:
            for i, result in enumerate(pool.imap_unordered(_process_region, work_items)):
                total_proposals += result["proposals"]
                skipped_missing_clean_chunks += result["skipped_missing_clean_chunks"]
                _print_progress(i, len(remaining), result, start_time)

    config = {
        "format": "mcwiz_diff_proposal_manifest_v1",
        "clean_world_dir": str(clean_world_dir),
        "target_world_dir": str(target_world_dir),
        "palette_path": str(palette_path),
        "tile_shape": list(tile_shape),
        "x_stride": x_stride,
        "z_stride": z_stride,
        "y_stride": y_stride,
        "y_min": y_min,
        "y_max": y_max,
        "min_changed_voxels": min_changed_voxels,
        "min_changed_columns": min_changed_columns,
        "max_component_x": max_component_x,
        "max_component_z": max_component_z,
        "component_source": component_source,
        "column_close_radius": column_close_radius,
        "max_y_gap": max_y_gap,
        "require_clean_coverage": require_clean_coverage,
        "skipped_missing_clean_chunks": skipped_missing_clean_chunks,
        "raw_diff_format": RAW_REGION_DIFF_FORMAT,
        "raw_regions_dir": str(output_dir / "raw_regions"),
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    palette.save(output_dir / "palette.json")
    elapsed = time.time() - start_time
    print(f"\nDone. {total_proposals} proposals in {elapsed:.0f}s")
    return {
        "proposals": total_proposals,
        "regions": len(common_regions),
        "skipped_missing_clean_chunks": skipped_missing_clean_chunks,
        "output_dir": str(output_dir),
    }


def _print_progress(i: int, total: int, result: dict, start_time: float):
    elapsed = time.time() - start_time
    rate = (i + 1) / elapsed if elapsed > 0 else 0
    eta = (total - i - 1) / rate if rate > 0 else 0
    print(f"[{i+1}/{total}] {result['region']} — {result['proposals']} proposals (ETA: {eta:.0f}s)")


def _print_raw_progress(i: int, total: int, result: dict, start_time: float):
    elapsed = time.time() - start_time
    rate = (i + 1) / elapsed if elapsed > 0 else 0
    eta = (total - i - 1) / rate if rate > 0 else 0
    print(f"[{i+1}/{total}] {result['region']} — {result['changed_voxels']} changed voxels (ETA: {eta:.0f}s)")


def _floor_to_section(value: int) -> int:
    return (value // SECTION_SIZE) * SECTION_SIZE


def _ceil_to_section(value: int) -> int:
    return ((value + SECTION_SIZE - 1) // SECTION_SIZE) * SECTION_SIZE


def build_raw_region_diff(
    clean_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    target_local_chunks: set[tuple[int, int]],
    clean_local_chunks: set[tuple[int, int]],
    region: tuple[int, int],
    y_min: int,
    y_max: int,
    air_id: int,
    require_clean_coverage: bool = True,
) -> RawRegionDiff:
    """Build exact added/removed/replaced masks for one region pair."""
    y_min = _floor_to_section(y_min)
    y_max = _ceil_to_section(y_max)
    if y_max <= y_min:
        raise ValueError("y_max must be greater than y_min")

    shape = (REGION_SIZE, y_max - y_min, REGION_SIZE)
    added = np.zeros(shape, dtype=bool)
    removed = np.zeros(shape, dtype=bool)
    replaced = np.zeros(shape, dtype=bool)
    missing_clean: list[tuple[int, int]] = []

    section_y0 = y_min // SECTION_SIZE
    section_y1 = (y_max - 1) // SECTION_SIZE

    for cx in range(CHUNKS_PER_REGION):
        for cz in range(CHUNKS_PER_REGION):
            if (cx, cz) not in target_local_chunks:
                continue
            if require_clean_coverage and (cx, cz) not in clean_local_chunks:
                missing_clean.append((cx, cz))
                continue

            clean_sections = clean_chunks.get((cx, cz), {})
            target_sections = target_chunks.get((cx, cz), {})
            x_slice = slice(cx * SECTION_SIZE, (cx + 1) * SECTION_SIZE)
            z_slice = slice(cz * SECTION_SIZE, (cz + 1) * SECTION_SIZE)

            for sy in range(section_y0, section_y1 + 1):
                clean_section = clean_sections.get(sy)
                target_section = target_sections.get(sy)
                if clean_section is None and target_section is None:
                    continue

                section_y0_world = sy * SECTION_SIZE
                src_y0 = max(y_min, section_y0_world)
                src_y1 = min(y_max, section_y0_world + SECTION_SIZE)
                local_y = slice(src_y0 - section_y0_world, src_y1 - section_y0_world)
                dst_y = slice(src_y0 - y_min, src_y1 - y_min)

                clean = (
                    np.full((SECTION_SIZE, src_y1 - src_y0, SECTION_SIZE), air_id, dtype=np.int32)
                    if clean_section is None
                    else clean_section[:, local_y, :]
                )
                target = (
                    np.full((SECTION_SIZE, src_y1 - src_y0, SECTION_SIZE), air_id, dtype=np.int32)
                    if target_section is None
                    else target_section[:, local_y, :]
                )

                clean_air = clean == air_id
                target_air = target == air_id
                added[x_slice, dst_y, z_slice] = clean_air & ~target_air
                removed[x_slice, dst_y, z_slice] = ~clean_air & target_air
                replaced[x_slice, dst_y, z_slice] = ~clean_air & ~target_air & (clean != target)

    return RawRegionDiff(
        region=region,
        y_min=y_min,
        y_max=y_max,
        added=added,
        removed=removed,
        replaced=replaced,
        missing_clean_chunks=tuple(missing_clean),
    )


def save_raw_region_diff(diff: RawRegionDiff, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".tmp-{os.getpid()}-{path.name}")
    missing = np.asarray(diff.missing_clean_chunks, dtype=np.int16)
    if missing.size == 0:
        missing = missing.reshape((0, 2))
    try:
        np.savez_compressed(
            tmp_path,
            format=np.asarray(RAW_REGION_DIFF_FORMAT),
            region=np.asarray(diff.region, dtype=np.int32),
            y_min=np.asarray(diff.y_min, dtype=np.int32),
            y_max=np.asarray(diff.y_max, dtype=np.int32),
            shape=np.asarray(diff.shape, dtype=np.int32),
            bit_order=np.asarray(RAW_DIFF_BIT_ORDER),
            added_bits=pack_mask_bits(diff.added),
            removed_bits=pack_mask_bits(diff.removed),
            replaced_bits=pack_mask_bits(diff.replaced),
            missing_clean_chunks=missing,
        )
        tmp_path.replace(path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        finally:
            raise


def load_raw_region_diff(path: str | Path) -> RawRegionDiff:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        fmt = str(data["format"].item())
        if fmt != RAW_REGION_DIFF_FORMAT:
            raise ValueError(f"Unsupported raw diff format {fmt!r} in {path}")
        shape = tuple(int(v) for v in data["shape"])
        if len(shape) != 3:
            raise ValueError(f"Invalid raw diff shape {shape!r} in {path}")
        region = tuple(int(v) for v in data["region"])
        missing = tuple(tuple(int(v) for v in row) for row in data["missing_clean_chunks"])
        return RawRegionDiff(
            region=(region[0], region[1]),
            y_min=int(data["y_min"]),
            y_max=int(data["y_max"]),
            added=unpack_mask_bits(data["added_bits"], shape),
            removed=unpack_mask_bits(data["removed_bits"], shape),
            replaced=unpack_mask_bits(data["replaced_bits"], shape),
            missing_clean_chunks=missing,
        )


def repair_legacy_raw_region_section_axes(diff: RawRegionDiff) -> RawRegionDiff:
    """Repair v1 raw NPZ masks generated before Anvil section arrays were transposed to (X,Y,Z).

    Old raw diffs interpreted Minecraft's native section order (Y,Z,X) as (X,Y,Z).
    The inverse transform is per vertical 16-block section: old(x,y,z) -> fixed(z,x,y).
    """
    y_count = diff.y_max - diff.y_min
    if diff.y_min % SECTION_SIZE != 0:
        raise ValueError(f"Cannot repair raw diff with non-section-aligned y_min={diff.y_min}")
    if y_count % SECTION_SIZE != 0:
        raise ValueError(f"Cannot repair raw diff with non-section-aligned y_count={y_count}")

    def fix(mask: np.ndarray) -> np.ndarray:
        repaired = np.zeros_like(mask, dtype=bool)
        for cx in range(CHUNKS_PER_REGION):
            x0 = cx * SECTION_SIZE
            x1 = x0 + SECTION_SIZE
            for cz in range(CHUNKS_PER_REGION):
                z0 = cz * SECTION_SIZE
                z1 = z0 + SECTION_SIZE
                for y0 in range(0, y_count, SECTION_SIZE):
                    y1 = y0 + SECTION_SIZE
                    repaired[x0:x1, y0:y1, z0:z1] = mask[x0:x1, y0:y1, z0:z1].transpose(2, 0, 1)
        return repaired

    return RawRegionDiff(
        region=diff.region,
        y_min=diff.y_min,
        y_max=diff.y_max,
        added=fix(diff.added),
        removed=fix(diff.removed),
        replaced=fix(diff.replaced),
        missing_clean_chunks=diff.missing_clean_chunks,
    )


def pack_mask_bits(mask: np.ndarray) -> np.ndarray:
    return np.packbits(np.asarray(mask, dtype=bool).reshape(-1), bitorder="little")


def unpack_mask_bits(bits: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    total = int(np.prod(shape))
    flat = np.unpackbits(np.asarray(bits, dtype=np.uint8), bitorder="little")[:total]
    return flat.astype(bool, copy=False).reshape(shape)


def componentize_raw_region_diff(
    diff: RawRegionDiff,
    min_changed_voxels: int = 8,
    min_changed_columns: int = 2,
    max_component_x: int = 128,
    max_component_z: int = 128,
    component_source: str = COMPONENT_SOURCE_TARGET_SOLID,
    column_close_radius: int = 1,
    max_y_gap: int = 3,
) -> list[DiffProposal]:
    if component_source not in COMPONENT_SOURCES:
        raise ValueError(f"Unsupported component_source: {component_source!r}")
    if max_y_gap < 0:
        raise ValueError("max_y_gap must be non-negative")

    source_mask = raw_source_mask(diff, component_source)
    if not source_mask.any():
        return []

    footprint = source_mask.any(axis=1)
    if column_close_radius > 0 and footprint.any():
        structure = np.ones((column_close_radius * 2 + 1, column_close_radius * 2 + 1), dtype=bool)
        footprint = ndimage.binary_closing(footprint, structure=structure)
        footprint |= source_mask.any(axis=1)

    labeled, num_features = ndimage.label(footprint)
    proposals: list[DiffProposal] = []
    component_i = 0
    world_x0 = diff.region[0] * REGION_SIZE
    world_z0 = diff.region[1] * REGION_SIZE

    for label_id in range(1, num_features + 1):
        column_component = labeled == label_id
        exact_mask = source_mask & column_component[:, None, :]
        if int(exact_mask.any(axis=1).sum()) < min_changed_columns:
            continue
        if int(exact_mask.sum()) < min_changed_voxels:
            continue

        for y_part_i, y_mask in enumerate(split_mask_by_y_gaps(exact_mask, max_y_gap)):
            parent_id = f"diff-r{diff.region[0]}.{diff.region[1]}-c{component_i:04d}"
            parts = list(split_component_mask(y_mask, max_component_x, max_component_z))
            for part_i, part_mask in enumerate(parts):
                cropped, origin_local = crop_mask(part_mask)
                if cropped is None:
                    continue
                if int(cropped.any(axis=1).sum()) < min_changed_columns:
                    continue
                if int(cropped.sum()) < min_changed_voxels:
                    continue
                local_x, local_y, local_z = origin_local
                world_origin = (world_x0 + local_x, diff.y_min + local_y, world_z0 + local_z)
                child_count = len(parts)
                child_id = parent_id
                if y_part_i > 0 or child_count > 1:
                    child_id = f"{parent_id}-y{y_part_i:02d}-p{part_i:03d}"
                stats = raw_diff_stats(diff, part_mask, world_origin)
                proposals.append(DiffProposal(
                    id=child_id,
                    parent_id=None if child_id == parent_id else parent_id,
                    origin=world_origin,
                    shape=cropped.shape,
                    mask=cropped,
                    stats=stats,
                    category_hint=category_hint(stats),
                ))
            component_i += 1
    return proposals


def componentize_raw_diff_directory(
    raw_regions_dir: str | Path,
    output_dir: str | Path,
    palette_path: str | Path,
    min_changed_voxels: int = 8,
    min_changed_columns: int = 2,
    max_component_x: int = 128,
    max_component_z: int = 128,
    component_source: str = COMPONENT_SOURCE_TARGET_SOLID,
    column_close_radius: int = 1,
    max_y_gap: int = 3,
    max_regions: int | None = None,
) -> dict:
    if component_source not in COMPONENT_SOURCES:
        raise ValueError(f"Unsupported component_source: {component_source!r}")

    raw_regions_dir = Path(raw_regions_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(raw_regions_dir.glob("r.*.*.npz"))
    if max_regions is not None:
        raw_files = raw_files[:max_regions]

    total_proposals = 0
    for raw_file in raw_files:
        diff = load_raw_region_diff(raw_file)
        proposals = componentize_raw_region_diff(
            diff,
            min_changed_voxels=min_changed_voxels,
            min_changed_columns=min_changed_columns,
            max_component_x=max_component_x,
            max_component_z=max_component_z,
            component_source=component_source,
            column_close_radius=column_close_radius,
            max_y_gap=max_y_gap,
        )
        rx, rz = diff.region
        with open(output_dir / f"r.{rx}.{rz}.jsonl", "w") as out:
            for proposal in proposals:
                out.write(json.dumps(proposal.to_json(), separators=(",", ":")) + "\n")
        total_proposals += len(proposals)

    config = {
        "format": "mcwiz_diff_proposal_manifest_v1",
        "source": "raw_region_diffs",
        "raw_regions_dir": str(raw_regions_dir),
        "palette_path": str(palette_path),
        "min_changed_voxels": min_changed_voxels,
        "min_changed_columns": min_changed_columns,
        "max_component_x": max_component_x,
        "max_component_z": max_component_z,
        "component_source": component_source,
        "column_close_radius": column_close_radius,
        "max_y_gap": max_y_gap,
        "raw_diff_format": RAW_REGION_DIFF_FORMAT,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    BlockPalette.load(palette_path).save(output_dir / "palette.json")
    return {
        "proposals": total_proposals,
        "regions": len(raw_files),
        "output_dir": str(output_dir),
    }


def pack_raw_mask_tile_payload(tile_mask: np.ndarray) -> tuple[int, int, bytes]:
    tile_mask = np.asarray(tile_mask, dtype=bool)
    if tile_mask.ndim != 3 or tile_mask.shape[0] != SECTION_SIZE or tile_mask.shape[2] != SECTION_SIZE:
        raise ValueError(f"raw mask tile shape must be (16, Y, 16), got {tile_mask.shape}")
    packed = np.packbits(tile_mask.transpose(1, 2, 0).reshape(-1), bitorder="little").tobytes()
    return int(tile_mask.sum()), len(packed), zlib.compress(packed, level=6)


def raw_mask_region_path(cache_dir: str | Path, region: tuple[int, int]) -> Path:
    rx, rz = region
    return Path(cache_dir) / "regions" / f"r.{rx}.{rz}.mcrmaskregion"


def raw_mask_region_index(local_cx: int, local_cz: int) -> int:
    if not (0 <= local_cx < CHUNKS_PER_REGION and 0 <= local_cz < CHUNKS_PER_REGION):
        raise ValueError(f"local chunk out of range: {local_cx},{local_cz}")
    return local_cx * CHUNKS_PER_REGION + local_cz


def write_raw_mask_region_bundle(
    path: str | Path,
    diff: RawRegionDiff,
    mode: str = COMPONENT_SOURCE_TARGET_SOLID,
) -> dict:
    if mode not in COMPONENT_SOURCES:
        raise ValueError(f"Unsupported raw mask region mode: {mode!r}")
    if diff.shape[0] != REGION_SIZE or diff.shape[2] != REGION_SIZE:
        raise ValueError(f"raw mask region shape must be (512, Y, 512), got {diff.shape}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    y_count = diff.y_max - diff.y_min
    source_mask = raw_source_mask(diff, mode)

    header_size = struct.calcsize(RAW_MASK_REGION_HEADER)
    entry_size = struct.calcsize(RAW_MASK_REGION_INDEX_ENTRY)
    index_offset = header_size
    payload_offset = index_offset + CHUNKS_PER_REGION * CHUNKS_PER_REGION * entry_size
    payload_cursor = payload_offset
    entries: list[dict] = []
    payloads: list[bytes] = []
    tile_count = 0
    included_voxels = 0
    rx, rz = diff.region

    for local_cx in range(CHUNKS_PER_REGION):
        for local_cz in range(CHUNKS_PER_REGION):
            x0 = local_cx * SECTION_SIZE
            z0 = local_cz * SECTION_SIZE
            tile = source_mask[x0:x0 + SECTION_SIZE, :, z0:z0 + SECTION_SIZE]
            included, uncompressed, compressed = pack_raw_mask_tile_payload(tile)
            world_chunk_x = rx * CHUNKS_PER_REGION + local_cx
            world_chunk_z = rz * CHUNKS_PER_REGION + local_cz
            if included > 0:
                entries.append({
                    "present": 1,
                    "chunk_x": world_chunk_x,
                    "chunk_z": world_chunk_z,
                    "included": included,
                    "uncompressed": uncompressed,
                    "offset": payload_cursor,
                    "length": len(compressed),
                })
                payloads.append(compressed)
                payload_cursor += len(compressed)
                tile_count += 1
                included_voxels += included
            else:
                entries.append({
                    "present": 0,
                    "chunk_x": world_chunk_x,
                    "chunk_z": world_chunk_z,
                    "included": 0,
                    "uncompressed": 0,
                    "offset": 0,
                    "length": 0,
                })

    mode_bytes = mode.encode("ascii")
    if len(mode_bytes) >= RAW_MASK_REGION_MODE_BYTES:
        raise ValueError(f"raw mask mode too long for region header: {mode!r}")
    mode_padded = mode_bytes + b"\0" * (RAW_MASK_REGION_MODE_BYTES - len(mode_bytes))
    header = struct.pack(
        RAW_MASK_REGION_HEADER,
        RAW_MASK_REGION_MAGIC,
        RAW_MASK_REGION_VERSION,
        int(rx),
        int(rz),
        int(diff.y_min),
        int(y_count),
        int(tile_count),
        int(included_voxels),
        int(index_offset),
        int(payload_offset),
        mode_padded,
    )
    index = bytearray()
    for entry in entries:
        index.extend(struct.pack(
            RAW_MASK_REGION_INDEX_ENTRY,
            entry["present"],
            entry["chunk_x"],
            entry["chunk_z"],
            entry["included"],
            entry["uncompressed"],
            entry["offset"],
            entry["length"],
        ))

    tmp_path = path.with_name(f".tmp-{os.getpid()}-{path.name}")
    try:
        tmp_path.write_bytes(header + index + b"".join(payloads))
        tmp_path.replace(path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        finally:
            raise

    return {
        "region": diff.region,
        "mode": mode,
        "y_min": diff.y_min,
        "y_count": y_count,
        "tiles": tile_count,
        "included_voxels": included_voxels,
        "path": str(path),
    }


def read_raw_mask_region_header(path: str | Path) -> dict:
    path = Path(path)
    header_size = struct.calcsize(RAW_MASK_REGION_HEADER)
    with open(path, "rb") as fh:
        raw = fh.read(header_size)
    if len(raw) != header_size:
        raise ValueError(f"Raw mask region header is truncated: {path}")
    magic, version, rx, rz, y_min, y_count, tile_count, included_voxels, index_offset, payload_offset, mode_raw = struct.unpack(
        RAW_MASK_REGION_HEADER,
        raw,
    )
    if magic != RAW_MASK_REGION_MAGIC or version != RAW_MASK_REGION_VERSION:
        raise ValueError(f"Unsupported raw mask region bundle: {path}")
    mode = mode_raw.split(b"\0", 1)[0].decode("ascii")
    return {
        "region_x": rx,
        "region_z": rz,
        "region": (rx, rz),
        "y_min": y_min,
        "y_count": y_count,
        "mode": mode,
        "tiles": tile_count,
        "included_voxels": included_voxels,
        "index_offset": index_offset,
        "payload_offset": payload_offset,
    }


def read_raw_mask_region_tile(path: str | Path, world_chunk_x: int, world_chunk_z: int) -> dict:
    path = Path(path)
    header = read_raw_mask_region_header(path)
    rx, rz = header["region"]
    expected_rx = world_chunk_x // CHUNKS_PER_REGION if world_chunk_x >= 0 else -((-world_chunk_x + CHUNKS_PER_REGION - 1) // CHUNKS_PER_REGION)
    expected_rz = world_chunk_z // CHUNKS_PER_REGION if world_chunk_z >= 0 else -((-world_chunk_z + CHUNKS_PER_REGION - 1) // CHUNKS_PER_REGION)
    if (rx, rz) != (expected_rx, expected_rz):
        raise ValueError(f"Chunk {world_chunk_x},{world_chunk_z} is not in region {rx},{rz}")
    local_cx = world_chunk_x - rx * CHUNKS_PER_REGION
    local_cz = world_chunk_z - rz * CHUNKS_PER_REGION
    entry_size = struct.calcsize(RAW_MASK_REGION_INDEX_ENTRY)
    entry_offset = header["index_offset"] + raw_mask_region_index(local_cx, local_cz) * entry_size
    raw = path.read_bytes()
    present, chunk_x, chunk_z, included, uncompressed, offset, length = struct.unpack(
        RAW_MASK_REGION_INDEX_ENTRY,
        raw[entry_offset:entry_offset + entry_size],
    )
    if chunk_x != world_chunk_x or chunk_z != world_chunk_z:
        raise ValueError("Raw mask region index coordinate mismatch")
    if not present:
        return {
            "world_chunk_x": chunk_x,
            "world_chunk_z": chunk_z,
            "y_min": header["y_min"],
            "y_count": header["y_count"],
            "included": 0,
            "present": False,
            "mask": np.zeros((SECTION_SIZE, header["y_count"], SECTION_SIZE), dtype=bool),
            "compressed": b"",
            "uncompressed": 0,
        }
    compressed = raw[offset:offset + length]
    packed = zlib.decompress(compressed)
    if len(packed) != uncompressed:
        raise ValueError("Raw mask region tile decompressed size mismatch")
    flat = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")[:SECTION_SIZE * header["y_count"] * SECTION_SIZE]
    mask = flat.reshape((header["y_count"], SECTION_SIZE, SECTION_SIZE)).transpose(2, 0, 1).astype(bool, copy=False)
    return {
        "world_chunk_x": chunk_x,
        "world_chunk_z": chunk_z,
        "y_min": header["y_min"],
        "y_count": header["y_count"],
        "included": included,
        "present": True,
        "mask": mask,
        "compressed": compressed,
        "uncompressed": uncompressed,
    }


def iter_raw_mask_region_tiles(path: str | Path) -> Iterable[dict]:
    """Yield decoded present tiles from a raw mask region bundle.

    This reads the bundle once, unlike read_raw_mask_region_tile(), which is optimized
    for focused tests and random access.
    """
    path = Path(path)
    header = read_raw_mask_region_header(path)
    entry_size = struct.calcsize(RAW_MASK_REGION_INDEX_ENTRY)
    raw = path.read_bytes()
    for local_cx in range(CHUNKS_PER_REGION):
        for local_cz in range(CHUNKS_PER_REGION):
            entry_offset = header["index_offset"] + raw_mask_region_index(local_cx, local_cz) * entry_size
            present, chunk_x, chunk_z, included, uncompressed, offset, length = struct.unpack(
                RAW_MASK_REGION_INDEX_ENTRY,
                raw[entry_offset:entry_offset + entry_size],
            )
            if not present:
                continue
            compressed = raw[offset:offset + length]
            packed = zlib.decompress(compressed)
            if len(packed) != uncompressed:
                raise ValueError("Raw mask region tile decompressed size mismatch")
            flat = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")[
                :SECTION_SIZE * header["y_count"] * SECTION_SIZE
            ]
            mask = flat.reshape((header["y_count"], SECTION_SIZE, SECTION_SIZE)).transpose(2, 0, 1).astype(bool, copy=False)
            yield {
                "world_chunk_x": chunk_x,
                "world_chunk_z": chunk_z,
                "local_chunk_x": local_cx,
                "local_chunk_z": local_cz,
                "y_min": header["y_min"],
                "y_count": header["y_count"],
                "included": included,
                "present": True,
                "mask": mask,
                "compressed": compressed,
                "uncompressed": uncompressed,
            }


def read_raw_mask_region_mask(path: str | Path, use_fast: bool = True) -> tuple[dict, np.ndarray]:
    if use_fast and os.environ.get("MCWIZ_DISABLE_FAST_ANVIL") != "1":
        try:
            import mcwiz_anvil  # type: ignore

            if hasattr(mcwiz_anvil, "read_raw_mask_region_mask"):
                header, mask = mcwiz_anvil.read_raw_mask_region_mask(str(path))
                return dict(header), np.asarray(mask, dtype=bool)
        except Exception:
            pass

    header = read_raw_mask_region_header(path)
    mask = np.zeros((REGION_SIZE, header["y_count"], REGION_SIZE), dtype=bool)
    for tile in iter_raw_mask_region_tiles(path):
        x0 = int(tile["local_chunk_x"]) * SECTION_SIZE
        z0 = int(tile["local_chunk_z"]) * SECTION_SIZE
        mask[x0:x0 + SECTION_SIZE, :, z0:z0 + SECTION_SIZE] = tile["mask"]
    return header, mask


def iter_region_mask_coords(mask: np.ndarray) -> Iterable[tuple[int, int, int]]:
    for x0 in range(0, mask.shape[0], SECTION_SIZE):
        for z0 in range(0, mask.shape[2], SECTION_SIZE):
            tile = mask[x0:x0 + SECTION_SIZE, :, z0:z0 + SECTION_SIZE]
            for local_x, y_index, local_z in np.argwhere(tile):
                yield x0 + int(local_x), int(y_index), z0 + int(local_z)


def compute_clean_surface_y(
    clean_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    palette: BlockPalette,
) -> np.ndarray:
    surface = np.full((REGION_SIZE, REGION_SIZE), -1_000_000, dtype=np.int32)
    surface_ids = ids_matching(palette, is_surface_solid_name)
    if surface_ids.size == 0:
        return surface
    surface_table = _id_table(surface_ids)

    for (cx, cz), sections in clean_chunks.items():
        x0 = cx * SECTION_SIZE
        z0 = cz * SECTION_SIZE
        for section_y, section in sections.items():
            solid = _in_ids(section, surface_table)
            if not solid.any():
                continue
            has_solid = solid.any(axis=1)
            reverse_first = solid[:, ::-1, :].argmax(axis=1)
            top_local = SECTION_SIZE - 1 - reverse_first
            top_local = top_local.astype(np.int32)
            top_local[~has_solid] = -1_000_000
            top_world = int(section_y) * SECTION_SIZE + top_local
            dest = surface[x0:x0 + SECTION_SIZE, z0:z0 + SECTION_SIZE]
            np.maximum(dest, top_world, out=dest)
    return surface


def build_cave_context_mask(source_mask: np.ndarray, surface_y: np.ndarray, y_min: int, cave_margin: int) -> np.ndarray:
    y_values = np.arange(y_min, y_min + source_mask.shape[1], dtype=np.int32)
    cave = y_values[None, :, None] <= (surface_y.astype(np.int32) - int(cave_margin))[:, None, :]
    return source_mask & cave


def build_surface_context_mask(source_mask: np.ndarray, surface_y: np.ndarray, y_min: int, surface_depth: int) -> np.ndarray:
    y_values = np.arange(y_min, y_min + source_mask.shape[1], dtype=np.int32)
    valid_surface = surface_y.astype(np.int32) > -999_000
    surface = valid_surface[:, None, :] & (
        y_values[None, :, None] >= (surface_y.astype(np.int32) - int(surface_depth))[:, None, :]
    )
    return source_mask & surface


def build_build_evidence_mask(
    source_mask: np.ndarray,
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    palette: BlockPalette,
    y_min: int,
    air_id: int,
    predicate=is_build_evidence_name,
) -> np.ndarray:
    evidence = np.zeros_like(source_mask, dtype=bool)
    evidence_ids = ids_matching(palette, predicate)
    if evidence_ids.size == 0:
        return evidence
    evidence_table = _id_table(evidence_ids)
    for x_slice, y_slice, z_slice, target in _region_section_slices(target_chunks, source_mask.shape, y_min):
        candidate = source_mask[x_slice, y_slice, z_slice]
        if not candidate.any():
            continue
        matches = _in_ids(target, evidence_table) & candidate
        if matches.any():
            evidence[x_slice, y_slice, z_slice] = matches
    return evidence


def build_sculk_exchange_mask(
    source_mask: np.ndarray,
    clean_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    palette: BlockPalette,
    y_min: int,
) -> np.ndarray:
    """Changed voxels holding an ancient city block where the clean world holds sculk.

    That is a sculk patch the generator put elsewhere this time, not something a player laid.
    """
    host_mask = build_target_match_mask(
        source_mask.shape,
        target_chunks,
        y_min,
        ids_for_base_names(palette, SCULK_PATCH_HOSTS),
        source_mask=source_mask,
    )
    if not host_mask.any():
        return host_mask
    return build_target_match_mask(
        source_mask.shape,
        clean_chunks,
        y_min,
        ids_for_base_names(palette, {"sculk"}),
        source_mask=host_mask,
    )


def is_coral_name(name: str) -> bool:
    return "coral" in base_block_name(name)


def coral_columns(chunks: dict[tuple[int, int], dict[int, np.ndarray]], palette: BlockPalette) -> np.ndarray:
    """`(512, 512)` bool: the columns of a region that hold coral at any height."""
    columns = np.zeros((REGION_SIZE, REGION_SIZE), dtype=bool)
    coral_ids = ids_matching(palette, is_coral_name)
    if coral_ids.size == 0:
        return columns
    table = _id_table(coral_ids)
    for (cx, cz), sections in chunks.items():
        for section in sections.values():
            found = _in_ids(section, table)
            if found.any():
                columns[cx * SECTION_SIZE:(cx + 1) * SECTION_SIZE, cz * SECTION_SIZE:(cz + 1) * SECTION_SIZE] |= (
                    found.any(axis=1)
                )
    return columns


def build_player_coral_mask(
    source_mask: np.ndarray,
    region: tuple[int, int],
    clean_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    clean_accessor: RegionBlockAccessor,
    palette: BlockPalette,
    y_min: int,
    radius: int = REEF_CONTEXT_RADIUS,
) -> np.ndarray:
    """Changed voxels holding coral where the clean world has no coral within `radius` columns.

    Coral of a reef is no build evidence, coral far from every reef is. The clean world decides
    where a reef is, at any height and in a square neighbourhood. A neighbouring region is read
    only when changed coral lies within `radius` columns of the border to it.
    """
    coral = build_target_match_mask(
        source_mask.shape,
        target_chunks,
        y_min,
        ids_matching(palette, is_coral_name),
        source_mask=source_mask,
    )
    if not coral.any():
        return coral
    xs, zs = np.nonzero(coral.any(axis=1))
    everywhere = np.ones(xs.shape, dtype=bool)
    near_x = {-1: xs < radius, 0: everywhere, 1: xs >= REGION_SIZE - radius}
    near_z = {-1: zs < radius, 0: everywhere, 1: zs >= REGION_SIZE - radius}
    source = {-1: slice(REGION_SIZE - radius, REGION_SIZE), 0: slice(0, REGION_SIZE), 1: slice(0, radius)}
    placed = {
        -1: slice(0, radius),
        0: slice(radius, radius + REGION_SIZE),
        1: slice(radius + REGION_SIZE, 2 * radius + REGION_SIZE),
    }
    reef = np.zeros((REGION_SIZE + 2 * radius, REGION_SIZE + 2 * radius), dtype=np.uint8)
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            if not (near_x[dx] & near_z[dz]).any():
                continue
            if dx == 0 and dz == 0:
                chunks = clean_chunks
            else:
                chunks = clean_accessor.region_chunks((region[0] + dx, region[1] + dz))
            reef[placed[dx], placed[dz]] = coral_columns(chunks, palette)[source[dx], source[dz]]
    near_reef = ndimage.maximum_filter(reef, size=2 * radius + 1, mode="constant", cval=0)
    near_reef = near_reef[radius:radius + REGION_SIZE, radius:radius + REGION_SIZE] > 0
    return coral & ~near_reef[:, None, :]


def build_protected_mask(evidence: np.ndarray, radius: int, source_mask: np.ndarray | None = None) -> np.ndarray:
    if radius <= 0 or not evidence.any():
        return evidence if source_mask is None else (evidence & source_mask)
    if source_mask is not None:
        source_coords = np.argwhere(source_mask)
        evidence_coords = np.argwhere(evidence)
        protected = np.zeros_like(evidence, dtype=bool)
        if source_coords.size == 0 or evidence_coords.size == 0:
            return protected
        tree = cKDTree(evidence_coords)
        try:
            lengths = tree.query_ball_point(source_coords, r=radius, p=np.inf, return_length=True, workers=-1)
        except TypeError:
            lengths = tree.query_ball_point(source_coords, r=radius, p=np.inf, return_length=True)
        protected_coords = source_coords[np.asarray(lengths) > 0]
        if protected_coords.size:
            protected[protected_coords[:, 0], protected_coords[:, 1], protected_coords[:, 2]] = True
        return protected
    structure = np.ones((radius * 2 + 1, radius * 2 + 1, radius * 2 + 1), dtype=bool)
    return ndimage.binary_dilation(evidence, structure=structure)


def _iter_region_chunk_roots(region_path: Path) -> Iterable[tuple[int, int, dict]]:
    if not region_path.exists():
        return
    data = region_path.read_bytes()
    if len(data) < 8192:
        return
    for cx in range(CHUNKS_PER_REGION):
        for cz in range(CHUNKS_PER_REGION):
            header_offset = 4 * (cx + cz * CHUNKS_PER_REGION)
            raw = struct.unpack_from(">I", data, header_offset)[0]
            if raw == 0:
                continue
            sector_offset = (raw >> 8) * 4096
            if sector_offset + 5 > len(data):
                continue
            length = struct.unpack_from(">I", data, sector_offset)[0]
            compression = data[sector_offset + 4]
            chunk_data = data[sector_offset + 5: sector_offset + 4 + length]
            if compression != 2:
                continue
            try:
                decompressed = zlib.decompress(chunk_data)
                nbt = nbtlib.File.parse(BytesIO(decompressed))
                root = nbt[""] if "" in nbt else nbt
                yield cx, cz, root
            except Exception:
                continue


def _is_trial_structure_key(key: object, value: object) -> bool:
    if "trial_chambers" in str(key):
        return True
    try:
        structure_id = str(value.get("id", ""))
    except Exception:
        return False
    return "trial_chambers" in structure_id


def _extract_structure_boxes(value: object, expand: int) -> list[tuple[int, int, int, int, int, int]]:
    boxes: list[tuple[int, int, int, int, int, int]] = []
    try:
        bb = value.get("BB")
    except Exception:
        bb = None
    if bb is not None and len(bb) == 6:
        x0, y0, z0, x1, y1, z1 = (int(v) for v in bb)
        boxes.append((x0 - expand, y0 - expand, z0 - expand, x1 + expand, y1 + expand, z1 + expand))
    try:
        children = value.get("Children", [])
    except Exception:
        children = []
    for child in children:
        boxes.extend(_extract_structure_boxes(child, expand))
    return boxes


def read_trial_chamber_context(region_path: str | Path, region: tuple[int, int], expand: int = TRIAL_CHAMBER_EXPAND) -> TrialChamberContext:
    region_path = Path(region_path)
    boxes: list[tuple[int, int, int, int, int, int]] = []
    suspect_chunks: set[tuple[int, int]] = set()
    rx, rz = region
    for local_cx, local_cz, root in _iter_region_chunk_roots(region_path):
        world_chunk = (rx * CHUNKS_PER_REGION + local_cx, rz * CHUNKS_PER_REGION + local_cz)
        structures = root.get("structures", root.get("Structures", {}))
        starts = structures.get("starts", structures.get("Starts", {}))
        for key, value in starts.items():
            if _is_trial_structure_key(key, value):
                boxes.extend(_extract_structure_boxes(value, expand))
                suspect_chunks.add(world_chunk)
        references = structures.get("References", structures.get("references", {}))
        for key, value in references.items():
            try:
                has_reference = len(value) > 0
            except Exception:
                has_reference = True
            if has_reference and "trial_chambers" in str(key):
                suspect_chunks.add(world_chunk)
    return TrialChamberContext(tuple(boxes), frozenset(suspect_chunks))


def in_trial_chamber_context(world_x: int, world_y: int, world_z: int, context: TrialChamberContext) -> bool:
    chunk = (world_x // SECTION_SIZE, world_z // SECTION_SIZE)
    if chunk in context.suspect_chunks:
        return True
    for x0, y0, z0, x1, y1, z1 in context.boxes:
        if x0 <= world_x <= x1 and y0 <= world_y <= y1 and z0 <= world_z <= z1:
            return True
    return False


def _fluid_anchor_offsets(radius: int) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    for dx in range(-radius, radius + 1):
        for dz in range(-radius, radius + 1):
            if dx * dx + dz * dz <= radius * radius:
                offsets.append((dx, dz))
    offsets.sort(key=lambda item: (item[0] * item[0] + item[1] * item[1], abs(item[0]) + abs(item[1])))
    return offsets


FLUID_ANCHOR_SEARCH_RADIUS = 2
FLUID_ANCHOR_MAX_UP = 64


def has_clean_source_fluid_anchor(
    fluid: str,
    clean_accessor: RegionBlockAccessor,
    target_accessor: RegionBlockAccessor,
    palette: BlockPalette,
    source_mask: np.ndarray,
    region: tuple[int, int],
    y_min: int,
    world_x: int,
    world_y: int,
    world_z: int,
    search_radius: int = FLUID_ANCHOR_SEARCH_RADIUS,
    max_up: int = FLUID_ANCHOR_MAX_UP,
) -> bool:
    for dy in range(max_up + 1):
        for dx, dz in _fluid_anchor_offsets(search_radius):
            sx = world_x + dx
            sy = world_y + dy
            sz = world_z + dz
            clean_name = palette_name(palette, clean_accessor.block_id(sx, sy, sz))
            if fluid_kind(clean_name) != fluid or not is_fluid_source_name(clean_name):
                continue
            target_name = palette_name(palette, target_accessor.block_id(sx, sy, sz))
            if fluid_kind(target_name) != fluid:
                continue
            if mask_includes_world(source_mask, region, y_min, sx, sy, sz):
                continue
            return True
    return False


def _fluid_anchor_layer_field(
    fluid: str,
    clean_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    palette: BlockPalette,
    source_mask: np.ndarray,
    y_min: int,
    search_radius: int,
) -> np.ndarray:
    """Voxels with a fluid anchor in their own Y layer within `search_radius` columns.

    An anchor is what `has_clean_source_fluid_anchor` looks for: a source of the fluid in the clean
    world that still holds the fluid in the target world and is no changed voxel. Only this region
    is looked at, so the result is right for voxels at least `search_radius` from its border.
    """
    shape = source_mask.shape
    source_ids = ids_matching(palette, lambda name: fluid_kind(name) == fluid and is_fluid_source_name(name))
    kind_ids = ids_matching(palette, lambda name: fluid_kind(name) == fluid)
    anchor = build_target_match_mask(shape, clean_chunks, y_min, source_ids)
    anchor &= build_target_match_mask(shape, target_chunks, y_min, kind_ids)
    anchor &= ~source_mask
    near = np.zeros(shape, dtype=bool)
    if not anchor.any():
        return near
    for dx, dz in _fluid_anchor_offsets(search_radius):
        to_x = slice(max(0, -dx), shape[0] - max(0, dx))
        from_x = slice(max(0, dx), shape[0] - max(0, -dx))
        to_z = slice(max(0, -dz), shape[2] - max(0, dz))
        from_z = slice(max(0, dz), shape[2] - max(0, -dz))
        near[to_x, :, to_z] |= anchor[from_x, :, from_z]
    return near


def _set_at_or_above(field: np.ndarray, coords: np.ndarray, max_up: int, batch: int = 16384) -> np.ndarray:
    """For each `(x, y, z)` row: is `field` set there or up to `max_up` cells higher in that column."""
    result = np.zeros(len(coords), dtype=bool)
    height = field.shape[1]
    for start in range(0, len(coords), batch):
        part = coords[start:start + batch]
        columns = field[part[:, 0], :, part[:, 2]]
        counts = np.zeros((len(part), height + 1), dtype=np.int32)
        np.cumsum(columns, axis=1, out=counts[:, 1:])
        rows = np.arange(len(part))
        top = np.minimum(part[:, 1] + max_up + 1, height)
        result[start:start + batch] = counts[rows, top] > counts[rows, part[:, 1]]
    return result


def clean_source_fluid_noise_mask(
    fluid: str,
    candidates: np.ndarray,
    clean_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    clean_accessor: RegionBlockAccessor,
    target_accessor: RegionBlockAccessor,
    palette: BlockPalette,
    source_mask: np.ndarray,
    region: tuple[int, int],
    y_min: int,
    vectorized: bool = True,
) -> np.ndarray:
    """The candidate voxels for which `has_clean_source_fluid_anchor` holds.

    Asking voxel by voxel costs some 500 block lookups each, which was 70% of the time of the whole
    contextual filter. So the voxels whose search stays inside the region are answered for all at
    once, from arrays; only the ones within the search radius of the region border, whose search
    reaches into a neighbouring region, are still asked one by one.
    """
    noise = np.zeros(source_mask.shape, dtype=bool)
    coords = np.argwhere(candidates)
    if coords.size == 0:
        return noise
    radius = FLUID_ANCHOR_SEARCH_RADIUS
    top_section = (y_min + source_mask.shape[1] - 1) // SECTION_SIZE
    # The arrays end where the mask ends; a section above that would be missed.
    covered = all(
        section_y <= top_section
        for chunks in (clean_chunks, target_chunks)
        for sections in chunks.values()
        for section_y in sections
    )
    if vectorized and covered:
        inside = (
            (coords[:, 0] >= radius) & (coords[:, 0] < source_mask.shape[0] - radius)
            & (coords[:, 2] >= radius) & (coords[:, 2] < source_mask.shape[2] - radius)
        )
        inner = coords[inside]
        if len(inner):
            near = _fluid_anchor_layer_field(fluid, clean_chunks, target_chunks, palette, source_mask, y_min, radius)
            hits = inner[_set_at_or_above(near, inner, FLUID_ANCHOR_MAX_UP)]
            del near
            noise[hits[:, 0], hits[:, 1], hits[:, 2]] = True
        coords = coords[~inside]
    world_x0 = region[0] * REGION_SIZE
    world_z0 = region[1] * REGION_SIZE
    for x, y_index, z in coords:
        x = int(x)
        y_index = int(y_index)
        z = int(z)
        if has_clean_source_fluid_anchor(
            fluid,
            clean_accessor,
            target_accessor,
            palette,
            source_mask,
            region,
            y_min,
            world_x0 + x,
            y_min + y_index,
            world_z0 + z,
        ):
            noise[x, y_index, z] = True
    return noise


def add_noise_example(examples: dict[str, list[dict]], reason: str, world: tuple[int, int, int], block: str) -> None:
    bucket = examples.setdefault(reason, [])
    if len(bucket) >= NOISE_EXAMPLE_LIMIT:
        return
    bucket.append({"world": list(world), "target_block": block})


def reason_counts_from_codes(codes: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(codes[codes > 0], return_counts=True)
    return {NOISE_CODE_REASONS[int(value)]: int(count) for value, count in zip(values, counts)}


def write_raw_mask_cache_manifest(
    cache_dir: str | Path,
    mode: str,
    y_min: int,
    y_count: int,
) -> dict:
    cache_dir = Path(cache_dir)
    regions_dir = cache_dir / "regions"
    regions_dir.mkdir(parents=True, exist_ok=True)
    region_files = sorted(regions_dir.glob("r.*.*.mcrmaskregion"))
    version_hash = hashlib.sha256()
    version_hash.update(RAW_MASK_CACHE_FORMAT.encode("ascii"))
    version_hash.update(b"region-bundle")
    version_hash.update(mode.encode("ascii"))
    version_hash.update(str(y_min).encode("ascii"))
    version_hash.update(str(y_count).encode("ascii"))

    total_tiles = 0
    total_included = 0
    valid_regions = 0
    for region_file in region_files:
        header = read_raw_mask_region_header(region_file)
        if header["mode"] != mode or header["y_min"] != y_min or header["y_count"] != y_count:
            continue
        valid_regions += 1
        total_tiles += int(header["tiles"])
        total_included += int(header["included_voxels"])
        version_hash.update(region_file.name.encode("utf-8"))
        version_hash.update(str(region_file.stat().st_size).encode("ascii"))
        version_hash.update(region_file.read_bytes())

    cache_version = version_hash.hexdigest()[:24]
    manifest = {
        "format": RAW_MASK_CACHE_FORMAT,
        "storage": "region-bundle",
        "mode": mode,
        "cache_version": cache_version,
        "y_min": y_min,
        "y_count": y_count,
        "tile_shape": [SECTION_SIZE, y_count, SECTION_SIZE],
        "bit_order": RAW_MASK_TILE_BIT_ORDER,
        "region_magic": RAW_MASK_REGION_MAGIC.decode("latin1"),
        "region_version": RAW_MASK_REGION_VERSION,
        "region_index_order": RAW_MASK_REGION_INDEX_ORDER,
        "regions": valid_regions,
        "tiles": total_tiles,
        "non_empty_tiles": total_tiles,
        "included_voxels": total_included,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def convert_raw_diffs_to_mask_regions(
    raw_regions_dir: str | Path,
    output_dir: str | Path,
    mode: str = COMPONENT_SOURCE_TARGET_SOLID,
    max_regions: int | None = None,
    repair_legacy_section_axis: bool = False,
) -> dict:
    if mode not in COMPONENT_SOURCES:
        raise ValueError(f"Unsupported raw mask cache mode: {mode!r}")
    raw_regions_dir = Path(raw_regions_dir)
    output_dir = Path(output_dir)
    regions_dir = output_dir / "regions"
    regions_dir.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(raw_regions_dir.glob("r.*.*.npz"))
    if max_regions is not None:
        raw_files = raw_files[:max_regions]

    manifest_y_min: int | None = None
    manifest_y_count: int | None = None
    tile_count = 0
    included_voxels = 0
    for raw_file in raw_files:
        diff = load_raw_region_diff(raw_file)
        if repair_legacy_section_axis:
            diff = repair_legacy_raw_region_section_axes(diff)
        y_count = diff.y_max - diff.y_min
        if manifest_y_min is None:
            manifest_y_min = diff.y_min
            manifest_y_count = y_count
        elif manifest_y_min != diff.y_min or manifest_y_count != y_count:
            raise ValueError(
                f"Raw diff {raw_file} has y range {diff.y_min}:{diff.y_max}; "
                f"expected {manifest_y_min}:{manifest_y_min + manifest_y_count}"
            )
        stats = write_raw_mask_region_bundle(raw_mask_region_path(output_dir, diff.region), diff, mode=mode)
        tile_count += int(stats["tiles"])
        included_voxels += int(stats["included_voxels"])

    if manifest_y_min is None:
        manifest_y_min = 0
        manifest_y_count = 0
    manifest = write_raw_mask_cache_manifest(
        output_dir,
        mode=mode,
        y_min=manifest_y_min,
        y_count=manifest_y_count,
    )
    return {
        "regions": len(raw_files),
        "tiles": tile_count,
        "included_voxels": included_voxels,
        "cache_version": manifest["cache_version"],
        "output_dir": str(output_dir),
    }


def export_raw_mask_cache(
    raw_regions_dir: str | Path,
    output_dir: str | Path,
    mode: str = COMPONENT_SOURCE_TARGET_SOLID,
    max_regions: int | None = None,
    repair_legacy_section_axis: bool = False,
) -> dict:
    return convert_raw_diffs_to_mask_regions(
        raw_regions_dir=raw_regions_dir,
        output_dir=output_dir,
        mode=mode,
        max_regions=max_regions,
        repair_legacy_section_axis=repair_legacy_section_axis,
    )


def verify_raw_mask_cache_against_target(
    target_world_dir: str | Path,
    cache_dir: str | Path,
    palette_path: str | Path,
    max_regions: int | None = None,
    max_voxels_per_region: int = 100_000,
    max_examples: int = 12,
) -> dict:
    """Verify target-solid raw mask voxels land on non-air target blocks."""
    target_world_dir = Path(target_world_dir)
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Raw mask cache manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != RAW_MASK_CACHE_FORMAT:
        raise ValueError(f"Unsupported raw mask cache format: {manifest.get('format')!r}")
    if manifest.get("storage") != "region-bundle":
        raise ValueError(f"Unsupported raw mask cache storage: {manifest.get('storage')!r}")
    mode = manifest.get("mode")
    if mode not in {COMPONENT_SOURCE_TARGET_SOLID, COMPONENT_SOURCE_ADDED, COMPONENT_SOURCE_REPLACED}:
        raise ValueError(
            f"Mode {mode!r} cannot be verified against target non-air blocks because it may include removals"
        )

    palette = BlockPalette.load(palette_path)
    air_id = palette.get_or_add(BlockState("minecraft:air"))
    target_region_dir = overworld_region_dir(target_world_dir)
    region_files = sorted((cache_dir / "regions").glob("r.*.*.mcrmaskregion"))
    if max_regions is not None:
        region_files = region_files[:max_regions]

    checked_voxels = 0
    skipped_voxels = 0
    air_mismatches = 0
    missing_target_regions = 0
    missing_target_sections = 0
    checked_regions = 0
    checked_tiles = 0
    examples: list[dict] = []

    for region_file in region_files:
        header = read_raw_mask_region_header(region_file)
        rx, rz = header["region"]
        target_region_path = target_region_dir / f"r.{rx}.{rz}.mca"
        if not target_region_path.exists():
            missing_target_regions += 1
            continue

        target_chunks = load_region_sections(target_region_path, palette)
        checked_regions += 1
        included_voxels = int(header["included_voxels"])
        sample_stride = 1
        if max_voxels_per_region > 0 and included_voxels > max_voxels_per_region:
            sample_stride = (included_voxels + max_voxels_per_region - 1) // max_voxels_per_region
        region_ordinal = 0

        for tile in iter_raw_mask_region_tiles(region_file):
            checked_tiles += 1
            chunk_x = int(tile["world_chunk_x"])
            chunk_z = int(tile["world_chunk_z"])
            local_cx = int(tile["local_chunk_x"])
            local_cz = int(tile["local_chunk_z"])
            chunk_sections = target_chunks.get((local_cx, local_cz), {})
            coords = np.argwhere(tile["mask"])

            for local_x, y_index, local_z in coords:
                if region_ordinal % sample_stride != 0:
                    skipped_voxels += 1
                    region_ordinal += 1
                    continue
                region_ordinal += 1

                world_y = int(tile["y_min"]) + int(y_index)
                section_y = world_y // SECTION_SIZE
                section = chunk_sections.get(section_y)
                if section is None:
                    missing_target_sections += 1
                    block_id = air_id
                else:
                    section_local_y = world_y - section_y * SECTION_SIZE
                    block_id = int(section[int(local_x), section_local_y, int(local_z)])

                checked_voxels += 1
                if block_id == air_id:
                    air_mismatches += 1
                    if len(examples) < max_examples:
                        examples.append({
                            "world": [
                                chunk_x * SECTION_SIZE + int(local_x),
                                world_y,
                                chunk_z * SECTION_SIZE + int(local_z),
                            ],
                            "chunk": [chunk_x, chunk_z],
                            "local": [int(local_x), int(y_index), int(local_z)],
                            "region": [rx, rz],
                            "section_y": section_y,
                        })

    mismatch_ratio = air_mismatches / checked_voxels if checked_voxels else 0.0
    return {
        "format": manifest.get("format"),
        "storage": manifest.get("storage"),
        "cache_version": manifest.get("cache_version", ""),
        "mode": mode,
        "regions": len(region_files),
        "checked_regions": checked_regions,
        "checked_tiles": checked_tiles,
        "checked_voxels": checked_voxels,
        "skipped_voxels": skipped_voxels,
        "air_mismatches": air_mismatches,
        "air_mismatch_ratio": mismatch_ratio,
        "missing_target_regions": missing_target_regions,
        "missing_target_sections": missing_target_sections,
        "examples": examples,
    }


def filter_contextual_raw_mask_region(
    source_mask: np.ndarray,
    region: tuple[int, int],
    y_min: int,
    clean_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    clean_accessor: RegionBlockAccessor,
    target_accessor: RegionBlockAccessor,
    palette: BlockPalette,
    air_id: int,
    trial_context: TrialChamberContext,
    cave_margin: int = CAVE_CONTEXT_MARGIN,
    build_protection_radius: int = BUILD_PROTECTION_RADIUS,
    strong_build_only: bool = True,
    suppress_surface_vegetation: bool = True,
    vegetation_surface_depth: int = VEGETATION_SURFACE_DEPTH,
    vegetation_build_protection_radius: int = VEGETATION_BUILD_PROTECTION_RADIUS,
) -> dict:
    surface_y = compute_clean_surface_y(clean_chunks, palette)
    cave_mask = build_cave_context_mask(source_mask, surface_y, y_min, cave_margin)
    surface_context_mask = build_surface_context_mask(source_mask, surface_y, y_min, vegetation_surface_depth)
    structural_build_evidence_mask = build_build_evidence_mask(
        source_mask,
        target_chunks,
        palette,
        y_min,
        air_id,
        predicate=is_structural_build_evidence_name,
    )
    sculk_exchange_mask = build_sculk_exchange_mask(source_mask, clean_chunks, target_chunks, palette, y_min)
    structural_build_evidence_mask &= ~sculk_exchange_mask
    structural_build_evidence_mask |= build_player_coral_mask(
        source_mask, region, clean_chunks, target_chunks, clean_accessor, palette, y_min,
    )
    micro_build_evidence_mask = build_build_evidence_mask(
        source_mask,
        target_chunks,
        palette,
        y_min,
        air_id,
        predicate=is_micro_build_evidence_name,
    )
    natural_tree_wood_mask = build_target_match_mask(
        source_mask.shape,
        target_chunks,
        y_min,
        ids_matching(palette, is_natural_tree_wood_name),
        source_mask=source_mask & (~surface_context_mask if suppress_surface_vegetation else source_mask),
    )
    dilating_evidence_mask = structural_build_evidence_mask | natural_tree_wood_mask
    structural_protected_mask = build_protected_mask(
        dilating_evidence_mask,
        build_protection_radius,
        source_mask=source_mask,
    )
    build_evidence_mask = dilating_evidence_mask | micro_build_evidence_mask
    protected_mask = structural_protected_mask | (micro_build_evidence_mask & source_mask)
    hard_protected_mask = build_protected_mask(
        structural_build_evidence_mask,
        vegetation_build_protection_radius,
        source_mask=source_mask,
    )
    micro_protected_mask = build_protected_mask(
        micro_build_evidence_mask,
        vegetation_build_protection_radius,
        source_mask=source_mask,
    )
    reason_codes = np.zeros(source_mask.shape, dtype=np.uint8)
    examples: dict[str, list[dict]] = {}
    world_x0 = region[0] * REGION_SIZE
    world_z0 = region[1] * REGION_SIZE

    if suppress_surface_vegetation:
        vegetation_ids = ids_matching(palette, is_natural_vegetation_name)
        vegetation_mask = build_target_match_mask(
            source_mask.shape,
            target_chunks,
            y_min,
            vegetation_ids,
            source_mask=source_mask & surface_context_mask,
        )
        vegetation_noise = vegetation_mask & ~hard_protected_mask & (reason_codes == 0)
        if vegetation_noise.any():
            reason_codes[vegetation_noise] = NOISE_REASON_CODES["surface_vegetation_noise"]

    trial_ids = ids_matching(palette, is_trial_chamber_material_name)
    apply_trial_chamber_reason(
        reason_codes,
        source_mask,
        target_chunks,
        region,
        y_min,
        trial_context,
        trial_ids,
        cave_mask,
    )

    unprotected = source_mask & ~protected_mask
    snow_ids = ids_matching(palette, is_snow_layer_noise_name)
    apply_target_id_reason(
        reason_codes,
        source_mask,
        target_chunks,
        y_min,
        snow_ids,
        NOISE_REASON_CODES["snow_layer_noise"],
        unprotected,
    )

    cave_unprotected = unprotected & cave_mask
    for fluid in ("water", "lava"):
        fluid_ids = ids_matching(palette, lambda name, fluid=fluid: fluid_kind(name) == fluid)
        fluid_candidates = build_target_match_mask(
            source_mask.shape,
            target_chunks,
            y_min,
            fluid_ids,
            source_mask=cave_unprotected & (reason_codes == 0),
        )
        if not fluid_candidates.any():
            continue
        fluid_noise = clean_source_fluid_noise_mask(
            fluid,
            fluid_candidates,
            clean_chunks,
            target_chunks,
            clean_accessor,
            target_accessor,
            palette,
            source_mask,
            region,
            y_min,
        )
        reason_codes[fluid_noise] = NOISE_REASON_CODES["clean_source_fluid"]

    cave_reason_sources = (
        ("geological_deposit", GEOLOGICAL_CAVE_NOISE_BLOCKS),
        ("sculk_spread", SCULK_NOISE_BLOCKS),
        ("dripstone_growth", DRIPSTONE_NOISE_BLOCKS),
        ("lush_geode_growth", LUSH_GEODE_NOISE_BLOCKS),
    )
    for reason, names in cave_reason_sources:
        apply_target_id_reason(
            reason_codes,
            source_mask,
            target_chunks,
            y_min,
            ids_for_base_names(palette, names),
            NOISE_REASON_CODES[reason],
            cave_unprotected,
        )

    sculk_exchange_noise = sculk_exchange_mask & cave_unprotected & (reason_codes == 0)
    if sculk_exchange_noise.any():
        reason_codes[sculk_exchange_noise] = NOISE_REASON_CODES["sculk_spread"]

    for code, reason in NOISE_CODE_REASONS.items():
        coords = np.argwhere(reason_codes == code)
        for x, y_index, z in coords[:NOISE_EXAMPLE_LIMIT]:
            x = int(x)
            y_index = int(y_index)
            z = int(z)
            local_cx = x // SECTION_SIZE
            local_cz = z // SECTION_SIZE
            local_x = x - local_cx * SECTION_SIZE
            local_z = z - local_cz * SECTION_SIZE
            world_y = y_min + y_index
            block_id = block_id_from_chunks(target_chunks, local_cx, local_cz, world_y, local_x, local_z, air_id)
            add_noise_example(
                examples,
                reason,
                (world_x0 + x, world_y, world_z0 + z),
                palette_name(palette, block_id),
            )

    filtered_mask = source_mask & (reason_codes == 0)
    proposal_mask = filtered_mask & protected_mask if strong_build_only else filtered_mask
    return {
        "filtered_mask": filtered_mask,
        "proposal_mask": proposal_mask,
        "reason_codes": reason_codes,
        "cave_mask": cave_mask,
        "surface_context_mask": surface_context_mask,
        "build_evidence_mask": build_evidence_mask,
        "hard_build_evidence_mask": structural_build_evidence_mask,
        "structural_build_evidence_mask": structural_build_evidence_mask,
        "micro_build_evidence_mask": micro_build_evidence_mask,
        "protected_mask": protected_mask,
        "structural_protected_mask": structural_protected_mask,
        "hard_protected_mask": hard_protected_mask,
        "micro_protected_mask": micro_protected_mask,
        "surface_y": surface_y,
        "summary": {
            "region": list(region),
            "raw_mask_voxels": int(source_mask.sum()),
            "filtered_noise_voxels": int((reason_codes > 0).sum()),
            "remaining_voxels": int(filtered_mask.sum()),
            "proposal_candidate_voxels": int(proposal_mask.sum()),
            "cave_context_voxels": int(cave_mask.sum()),
            "surface_context_voxels": int(surface_context_mask.sum()),
            "build_evidence_voxels": int((build_evidence_mask & source_mask).sum()),
            "hard_build_evidence_voxels": int((structural_build_evidence_mask & source_mask).sum()),
            "structural_build_evidence_voxels": int((structural_build_evidence_mask & source_mask).sum()),
            "micro_build_evidence_voxels": int((micro_build_evidence_mask & source_mask).sum()),
            "build_protected_voxels": int((protected_mask & source_mask).sum()),
            "structural_build_protected_voxels": int((structural_protected_mask & source_mask).sum()),
            "hard_build_protected_voxels": int((hard_protected_mask & source_mask).sum()),
            "surface_vegetation_noise_voxels": int((reason_codes == NOISE_REASON_CODES["surface_vegetation_noise"]).sum()),
            "micro_evidence_soft_voxels_suppressed": int((
                (reason_codes == NOISE_REASON_CODES["surface_vegetation_noise"]) & micro_protected_mask
            ).sum()),
            "noise_filter_reasons": reason_counts_from_codes(reason_codes),
            "examples": examples,
        },
    }


def contextual_diff_stats(
    clean_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    palette: BlockPalette,
    air_id: int,
    region: tuple[int, int],
    y_min: int,
    mask: np.ndarray,
    raw_mask: np.ndarray,
    reason_codes: np.ndarray,
    cave_mask: np.ndarray,
    build_evidence_mask: np.ndarray,
    protected_mask: np.ndarray,
    world_origin: tuple[int, int, int],
) -> dict:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return {"world_origin": list(world_origin), "changed_voxels": 0, "changed_columns": 0}

    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    bbox = (
        slice(int(mins[0]), int(maxs[0])),
        slice(int(mins[1]), int(maxs[1])),
        slice(int(mins[2]), int(maxs[2])),
    )
    added = 0
    replaced = 0
    removed = 0
    clean_non_air = 0
    target_non_air = 0
    material_counts: dict[str, int] = {}
    world_x0 = region[0] * REGION_SIZE
    world_z0 = region[1] * REGION_SIZE

    for x, y_index, z in coords:
        x = int(x)
        y_index = int(y_index)
        z = int(z)
        local_cx = x // SECTION_SIZE
        local_cz = z // SECTION_SIZE
        local_x = x - local_cx * SECTION_SIZE
        local_z = z - local_cz * SECTION_SIZE
        world_y = y_min + y_index
        clean_id = block_id_from_chunks(clean_chunks, local_cx, local_cz, world_y, local_x, local_z, air_id)
        target_id = block_id_from_chunks(target_chunks, local_cx, local_cz, world_y, local_x, local_z, air_id)
        clean_name = palette_name(palette, clean_id)
        target_name = palette_name(palette, target_id)
        clean_air = is_air_name(clean_name)
        target_air = is_air_name(target_name)
        if not clean_air:
            clean_non_air += 1
        if not target_air:
            target_non_air += 1
            base = base_block_name(target_name)
            material_counts[base] = material_counts.get(base, 0) + 1
        if clean_air and not target_air:
            added += 1
        elif not clean_air and target_air:
            removed += 1
        elif not clean_air and not target_air and clean_id != target_id:
            replaced += 1

    material_counts = dict(sorted(material_counts.items(), key=lambda item: (-item[1], item[0]))[:20])
    return {
        "world_origin": list(world_origin),
        "changed_voxels": int(mask.sum()),
        "changed_columns": int(mask.any(axis=1).sum()),
        "added_voxels": added,
        "removed_voxels": removed,
        "replaced_voxels": replaced,
        "target_non_air_voxels": target_non_air,
        "clean_non_air_voxels": clean_non_air,
        "raw_mask_voxels": int(raw_mask[bbox].sum()),
        "filtered_noise_voxels": int((reason_codes[bbox] > 0).sum()),
        "noise_filter_reasons": reason_counts_from_codes(reason_codes[bbox]),
        "cave_context_voxels": int((cave_mask & mask).sum()),
        "build_evidence_voxels": int((build_evidence_mask & mask).sum()),
        "build_protected_voxels": int((protected_mask & mask).sum()),
        "target_material_counts": material_counts,
        "region": list(region),
        "world_bounds": {
            "min": [world_x0 + int(mins[0]), y_min + int(mins[1]), world_z0 + int(mins[2])],
            "max": [world_x0 + int(maxs[0]) - 1, y_min + int(maxs[1]) - 1, world_z0 + int(maxs[2]) - 1],
        },
    }


def basic_contextual_stats(
    origin: tuple[int, int, int],
    shape: tuple[int, int, int],
    changed_voxels: int,
    changed_columns: int,
    source_regions: Iterable[tuple[int, int]],
) -> dict:
    """Cheap target-solid proposal stats for world-scale review runs."""
    source_regions = sorted(set(source_regions))
    return {
        "world_origin": list(origin),
        "changed_voxels": int(changed_voxels),
        "changed_columns": int(changed_columns),
        "added_voxels": 0,
        "removed_voxels": 0,
        "replaced_voxels": int(changed_voxels),
        "target_non_air_voxels": int(changed_voxels),
        "clean_non_air_voxels": 0,
        "target_solid_voxels": int(changed_voxels),
        "raw_mask_voxels": int(changed_voxels),
        "filtered_noise_voxels": 0,
        "noise_filter_reasons": {},
        "cave_context_voxels": 0,
        "build_evidence_voxels": 0,
        "build_protected_voxels": 0,
        "target_material_counts": {},
        "component_layer": "object",
        "landscape_shell_voxels": 0,
        "object_voxels_after_shell_split": int(changed_voxels),
        "landscape_material_ratio": 0.0,
        "surface_band_voxels": 0,
        "structural_evidence_voxels": 0,
        "micro_evidence_voxels": 0,
        "stats_mode": STATS_MODE_BASIC,
        "stats_precision": "target_solid_counts_only",
        "stitched_regions": [list(region) for region in source_regions],
        "world_bounds": {
            "min": [int(origin[0]), int(origin[1]), int(origin[2])],
            "max": [
                int(origin[0] + shape[0] - 1),
                int(origin[1] + shape[1] - 1),
                int(origin[2] + shape[2] - 1),
            ],
        },
    }


def basic_contextual_stats_from_mask(
    origin: tuple[int, int, int],
    mask: np.ndarray,
    source_regions: Iterable[tuple[int, int]],
) -> dict:
    return basic_contextual_stats(
        origin,
        tuple(int(v) for v in mask.shape),
        int(mask.sum()),
        int(mask.any(axis=1).sum()),
        source_regions,
    )


def apply_component_layer_stats(stats: dict, component_layer: str, changed_voxels: int) -> dict:
    stats = dict(stats)
    stats["component_layer"] = component_layer
    if component_layer == "landscape":
        stats["landscape_shell_voxels"] = int(changed_voxels)
        stats["object_voxels_after_shell_split"] = 0
        stats["landscape_material_ratio"] = 1.0
        stats["category_hint_override"] = "landscape"
    else:
        stats.setdefault("landscape_shell_voxels", 0)
        stats["object_voxels_after_shell_split"] = int(changed_voxels)
        stats.setdefault("landscape_material_ratio", 0.0)
    return stats


def split_landscape_shell_layers(
    proposal_mask: np.ndarray,
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    palette: BlockPalette,
    y_min: int,
    clean_surface_y: np.ndarray,
    structural_build_evidence_mask: np.ndarray,
    micro_build_evidence_mask: np.ndarray,
    split_landscape_shell: bool = True,
    emit_landscape_proposals: bool = True,
    landscape_shell_depth: int = LANDSCAPE_SHELL_DEPTH,
    landscape_min_footprint_columns: int = LANDSCAPE_MIN_FOOTPRINT_COLUMNS,
    landscape_min_shell_ratio: float = LANDSCAPE_MIN_SHELL_RATIO,
    landscape_min_material_ratio: float = LANDSCAPE_MIN_MATERIAL_RATIO,
    landscape_max_structural_ratio: float = LANDSCAPE_MAX_STRUCTURAL_RATIO,
    soft_preserve_structural_radius: int = SOFT_PRESERVE_STRUCTURAL_RADIUS,
) -> dict:
    empty = np.zeros_like(proposal_mask, dtype=bool)
    summary = {
        "landscape_shell_voxels": 0,
        "object_voxels_after_shell_split": int(proposal_mask.sum()),
        "landscape_components_split": 0,
        "landscape_material_voxels": 0,
        "surface_band_voxels": 0,
        "structural_evidence_voxels_in_proposals": int((structural_build_evidence_mask & proposal_mask).sum()),
        "micro_evidence_voxels_in_proposals": int((micro_build_evidence_mask & proposal_mask).sum()),
        "landscape_shell_emitted": bool(emit_landscape_proposals),
    }
    if not split_landscape_shell or not proposal_mask.any():
        return {"object_mask": proposal_mask, "landscape_mask": empty, "summary": summary}

    target_surface_y = compute_clean_surface_y(target_chunks, palette)
    combined_surface_y = np.maximum(clean_surface_y.astype(np.int32), target_surface_y.astype(np.int32))
    surface_band_mask = build_surface_context_mask(proposal_mask, combined_surface_y, y_min, landscape_shell_depth)
    landscape_material_mask = build_target_match_mask(
        proposal_mask.shape,
        target_chunks,
        y_min,
        ids_matching(palette, is_landscape_material_name),
        source_mask=proposal_mask,
    )
    structural_shell_evidence_mask = structural_build_evidence_mask & ~landscape_material_mask
    shell_candidate = proposal_mask & surface_band_mask & landscape_material_mask
    if not shell_candidate.any():
        return {"object_mask": proposal_mask, "landscape_mask": empty, "summary": summary}

    structural_preserve_mask = build_protected_mask(
        structural_shell_evidence_mask,
        soft_preserve_structural_radius,
        source_mask=proposal_mask,
    )
    peelable_shell = shell_candidate & ~structural_preserve_mask
    if not peelable_shell.any():
        summary["landscape_material_voxels"] = int((landscape_material_mask & proposal_mask).sum())
        summary["surface_band_voxels"] = int((surface_band_mask & proposal_mask).sum())
        return {"object_mask": proposal_mask, "landscape_mask": empty, "summary": summary}

    structure = np.ones((3, 3, 3), dtype=bool)
    labeled, num_features = ndimage.label(proposal_mask, structure=structure)
    if num_features > 1_000_000:
        raise RuntimeError(
            f"Refusing Python per-component landscape split over {num_features} components; "
            "this needs a Rust/parallel landscape splitter before running at this scale."
        )
    labels = np.arange(1, num_features + 1, dtype=np.int32)
    component_voxels = np.asarray(ndimage.sum(proposal_mask, labeled, labels), dtype=np.float64)
    shell_voxels = np.asarray(ndimage.sum(shell_candidate, labeled, labels), dtype=np.float64)
    landscape_voxels = np.asarray(ndimage.sum(landscape_material_mask & proposal_mask, labeled, labels), dtype=np.float64)
    surface_voxels = np.asarray(ndimage.sum(surface_band_mask & proposal_mask, labeled, labels), dtype=np.float64)
    structural_voxels = np.asarray(
        ndimage.sum(structural_shell_evidence_mask & proposal_mask, labeled, labels),
        dtype=np.float64,
    )

    objects = ndimage.find_objects(labeled)
    footprint_columns = np.zeros(num_features, dtype=np.int32)
    for label_i, bbox in enumerate(objects):
        if bbox is None:
            continue
        footprint_columns[label_i] = int(bbox[0].stop - bbox[0].start) * int(bbox[2].stop - bbox[2].start)

    with np.errstate(divide="ignore", invalid="ignore"):
        shell_ratio = np.divide(shell_voxels, component_voxels, out=np.zeros_like(shell_voxels), where=component_voxels > 0)
        material_ratio = np.divide(
            landscape_voxels,
            component_voxels,
            out=np.zeros_like(landscape_voxels),
            where=component_voxels > 0,
        )
        structural_ratio = np.divide(
            structural_voxels,
            component_voxels,
            out=np.zeros_like(structural_voxels),
            where=component_voxels > 0,
        )

    selected = (
        (footprint_columns >= int(landscape_min_footprint_columns))
        & (shell_ratio >= float(landscape_min_shell_ratio))
        & (material_ratio >= float(landscape_min_material_ratio))
        & (structural_ratio <= float(landscape_max_structural_ratio))
    )
    if not selected.any():
        summary["landscape_material_voxels"] = int((landscape_material_mask & proposal_mask).sum())
        summary["surface_band_voxels"] = int((surface_band_mask & proposal_mask).sum())
        return {"object_mask": proposal_mask, "landscape_mask": empty, "summary": summary}

    selected_labels = labels[selected]
    selected_component_mask = np.isin(labeled, selected_labels)
    landscape_shell_mask = peelable_shell & selected_component_mask
    if not emit_landscape_proposals:
        emitted_landscape_mask = empty
    else:
        emitted_landscape_mask = landscape_shell_mask
    object_mask = proposal_mask & ~landscape_shell_mask
    summary.update({
        "landscape_shell_voxels": int(landscape_shell_mask.sum()),
        "object_voxels_after_shell_split": int(object_mask.sum()),
        "landscape_components_split": int(selected.sum()),
        "landscape_material_voxels": int((landscape_material_mask & proposal_mask).sum()),
        "surface_band_voxels": int((surface_band_mask & proposal_mask).sum()),
        "landscape_shell_emitted": bool(emit_landscape_proposals),
    })
    return {"object_mask": object_mask, "landscape_mask": emitted_landscape_mask, "summary": summary}


def componentize_contextual_raw_mask_region(
    proposal_mask: np.ndarray,
    raw_mask: np.ndarray,
    reason_codes: np.ndarray,
    cave_mask: np.ndarray,
    build_evidence_mask: np.ndarray,
    protected_mask: np.ndarray,
    clean_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    target_chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    palette: BlockPalette,
    air_id: int,
    region: tuple[int, int],
    y_min: int,
    min_changed_voxels: int = 8,
    min_changed_columns: int = 2,
    max_component_x: int = 128,
    max_component_z: int = 128,
    column_close_radius: int = 1,
    max_y_gap: int = 3,
) -> list[DiffProposal]:
    if max_y_gap < 0:
        raise ValueError("max_y_gap must be non-negative")
    if not proposal_mask.any():
        return []

    structure = np.ones((3, 3, 3), dtype=bool)
    labeled, num_features = ndimage.label(proposal_mask, structure=structure)
    proposals: list[DiffProposal] = []
    component_i = 0
    world_x0 = region[0] * REGION_SIZE
    world_z0 = region[1] * REGION_SIZE

    for label_id in range(1, num_features + 1):
        exact_mask = labeled == label_id
        if int(exact_mask.any(axis=1).sum()) < min_changed_columns:
            continue
        if int(exact_mask.sum()) < min_changed_voxels:
            continue

        for y_part_i, y_mask in enumerate(split_mask_by_y_gaps(exact_mask, max_y_gap)):
            parent_id = f"diff-r{region[0]}.{region[1]}-c{component_i:04d}"
            parts = list(split_component_mask(y_mask, max_component_x, max_component_z))
            for part_i, part_mask in enumerate(parts):
                cropped, origin_local = crop_mask(part_mask)
                if cropped is None:
                    continue
                if int(cropped.any(axis=1).sum()) < min_changed_columns:
                    continue
                if int(cropped.sum()) < min_changed_voxels:
                    continue
                local_x, local_y, local_z = origin_local
                world_origin = (world_x0 + local_x, y_min + local_y, world_z0 + local_z)
                child_count = len(parts)
                child_id = parent_id
                if y_part_i > 0 or child_count > 1:
                    child_id = f"{parent_id}-y{y_part_i:02d}-p{part_i:03d}"
                stats = contextual_diff_stats(
                    clean_chunks,
                    target_chunks,
                    palette,
                    air_id,
                    region,
                    y_min,
                    part_mask,
                    raw_mask,
                    reason_codes,
                    cave_mask,
                    build_evidence_mask,
                    protected_mask,
                    world_origin,
                )
                proposals.append(DiffProposal(
                    id=child_id,
                    parent_id=None if child_id == parent_id else parent_id,
                    origin=world_origin,
                    shape=cropped.shape,
                    mask=cropped,
                    stats=stats,
                    category_hint=category_hint(stats),
                ))
            component_i += 1
    return proposals


def fragmentize_contextual_raw_mask_region(
    proposal_mask: np.ndarray,
    region: tuple[int, int],
    y_min: int,
    max_y_gap: int = 3,
    component_layer: str = "object",
) -> list[DiffProposal]:
    if max_y_gap < 0:
        raise ValueError("max_y_gap must be non-negative")
    if not proposal_mask.any():
        return []

    structure = np.ones((3, 3, 3), dtype=bool)
    labeled, num_features = ndimage.label(proposal_mask, structure=structure)
    objects = ndimage.find_objects(labeled)
    fragments: list[DiffProposal] = []
    world_x0 = region[0] * REGION_SIZE
    world_z0 = region[1] * REGION_SIZE
    fragment_i = 0

    for label_id in range(1, num_features + 1):
        bbox = objects[label_id - 1] if label_id - 1 < len(objects) else None
        if bbox is None:
            continue
        exact_mask = labeled[bbox] == label_id
        bbox_x0 = int(bbox[0].start)
        bbox_y0 = int(bbox[1].start)
        bbox_z0 = int(bbox[2].start)
        for y_part_i, y_mask in enumerate(split_mask_by_y_gaps(exact_mask, max_y_gap)):
            cropped, origin_local = crop_mask(y_mask)
            if cropped is None:
                continue
            local_x, local_y, local_z = origin_local
            world_origin = (
                world_x0 + bbox_x0 + local_x,
                y_min + bbox_y0 + local_y,
                world_z0 + bbox_z0 + local_z,
            )
            stats = basic_contextual_stats_from_mask(world_origin, cropped, [region])
            stats = apply_component_layer_stats(stats, component_layer, int(cropped.sum()))
            stats["region"] = list(region)
            stats["fast_fragment"] = True
            fragments.append(DiffProposal(
                id=f"fragment-{component_layer}-r{region[0]}.{region[1]}-{fragment_i:06d}-y{y_part_i:02d}",
                parent_id=None,
                origin=world_origin,
                shape=cropped.shape,
                mask=cropped,
                stats=stats,
                category_hint=category_hint(stats),
            ))
            fragment_i += 1
    return fragments


def contextual_part_path(parts_dir: str | Path, region: tuple[int, int]) -> Path:
    rx, rz = region
    return Path(parts_dir) / f"r.{rx}.{rz}.mcwizpart"


def contextual_settings_key(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def write_contextual_part(path: str | Path, part: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(part, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(payload, level=3)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(compressed)
    os.replace(tmp_path, path)


def read_contextual_part(path: str | Path) -> dict:
    path = Path(path)
    payload = zlib.decompress(path.read_bytes())
    return json.loads(payload.decode("utf-8"))


def load_valid_contextual_part(path: str | Path, settings_key: str) -> dict | None:
    try:
        part = read_contextual_part(path)
    except Exception:
        return None
    if part.get("format") != CONTEXTUAL_PART_FORMAT:
        return None
    if part.get("settings_key") != settings_key:
        return None
    return part


def diff_proposal_from_json(entry: dict) -> DiffProposal:
    dims = entry["dimensions"]
    shape = (int(dims["width"]), int(dims["height"]), int(dims["length"]))
    mask = decode_mask_bits(str(entry["mask_bits_base64"]), shape)
    origin = entry["origin"]
    return DiffProposal(
        id=str(entry["id"]),
        parent_id=entry.get("parent_id"),
        origin=(int(origin["x"]), int(origin["y"]), int(origin["z"])),
        shape=shape,
        mask=mask,
        stats=dict(entry.get("stats", {})),
        category_hint=str(entry.get("primary_category") or entry.get("category") or "unknown_modified"),
    )


def proposal_json_sort_key(entry: dict) -> tuple:
    origin = entry["origin"]
    dims = entry["dimensions"]
    return (
        int(origin["x"]),
        int(origin["y"]),
        int(origin["z"]),
        int(dims["width"]),
        int(dims["height"]),
        int(dims["length"]),
        int(entry.get("included_blocks", 0)),
        str(entry.get("id", "")),
    )


def renumber_proposal_json(entry: dict, region: tuple[int, int], index: int) -> dict:
    entry = dict(entry)
    proposal_id = f"diff-r{region[0]}.{region[1]}-c{index:04d}"
    entry["id"] = proposal_id
    entry["parent_id"] = None
    return entry


def fragment_touches_region_boundary(fragment: DiffProposal, region: tuple[int, int]) -> bool:
    local_x0 = int(fragment.origin[0]) - int(region[0]) * REGION_SIZE
    local_z0 = int(fragment.origin[2]) - int(region[1]) * REGION_SIZE
    width, _, length = fragment.shape
    mask = fragment.mask
    return bool(
        (local_x0 == 0 and mask[0, :, :].any())
        or (local_x0 + width == REGION_SIZE and mask[-1, :, :].any())
        or (local_z0 == 0 and mask[:, :, 0].any())
        or (local_z0 + length == REGION_SIZE and mask[:, :, -1].any())
    )


def split_fragment_by_limits(
    fragment: DiffProposal,
    max_component_x: int,
    max_component_z: int,
) -> Iterable[DiffProposal]:
    if fragment.shape[0] <= max_component_x and fragment.shape[2] <= max_component_z:
        yield fragment
        return

    for part_i, part_mask in enumerate(split_component_mask(fragment.mask, max_component_x, max_component_z)):
        cropped, origin_local = crop_mask(part_mask)
        if cropped is None:
            continue
        origin = (
            int(fragment.origin[0]) + int(origin_local[0]),
            int(fragment.origin[1]) + int(origin_local[1]),
            int(fragment.origin[2]) + int(origin_local[2]),
        )
        component_layer = str(fragment.stats.get("component_layer", "object"))
        stats = basic_contextual_stats_from_mask(origin, cropped, [proposal_region(fragment)])
        stats = apply_component_layer_stats(stats, component_layer, int(cropped.sum()))
        stats["fast_fragment"] = True
        yield DiffProposal(
            id=f"{fragment.id}-p{part_i:03d}",
            parent_id=fragment.id,
            origin=origin,
            shape=cropped.shape,
            mask=cropped,
            stats=stats,
            category_hint=category_hint(stats),
        )


def finalize_basic_fragments(
    fragments: Iterable[DiffProposal],
    min_changed_voxels: int,
    min_changed_columns: int,
    max_component_x: int,
    max_component_z: int,
) -> list[DiffProposal]:
    proposals: list[DiffProposal] = []
    for fragment in fragments:
        for part in split_fragment_by_limits(fragment, max_component_x, max_component_z):
            if not proposal_passes_thresholds(part.mask, min_changed_voxels, min_changed_columns):
                continue
            stats = dict(part.stats)
            stats.setdefault("stats_mode", STATS_MODE_BASIC)
            stats.setdefault("fast_fragment", True)
            proposals.append(DiffProposal(
                id=part.id,
                parent_id=part.parent_id,
                origin=part.origin,
                shape=part.shape,
                mask=part.mask,
                stats=stats,
                category_hint=category_hint(stats),
            ))
    return proposals


def split_interior_and_border_fragments(
    fragments: Iterable[DiffProposal],
    region: tuple[int, int],
) -> tuple[list[DiffProposal], list[DiffProposal]]:
    interior: list[DiffProposal] = []
    border: list[DiffProposal] = []
    for fragment in fragments:
        if fragment_touches_region_boundary(fragment, region):
            border.append(fragment)
        else:
            interior.append(fragment)
    return interior, border


def _load_region_sections_rust_required(region_path: str | Path, palette: BlockPalette):
    try:
        import mcwiz_anvil  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "Rust backend requested, but mcwiz_anvil is not installed. "
            "Install data-pipeline/rust/mcwiz-anvil with maturin, or use --backend auto/python."
        ) from exc
    fast = _load_region_sections_fast(region_path, palette)
    if fast is None:
        return _load_region_sections_python(region_path, palette)
    return fast


def contextual_region_loader(backend: str):
    if backend == "python":
        return _load_region_sections_python
    if backend == "rust":
        return _load_region_sections_rust_required
    if backend == "auto":
        return load_region_sections
    raise ValueError(f"Unsupported backend: {backend!r}")


def contextual_backend_used(backend: str) -> str:
    if backend == "python":
        return "python"
    if backend == "rust":
        try:
            import mcwiz_anvil  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "Rust backend requested, but mcwiz_anvil could not be imported. "
                "Install data-pipeline/rust/mcwiz-anvil with maturin."
            ) from exc
        return "rust"
    if backend == "auto":
        try:
            import mcwiz_anvil  # noqa: F401
            return "rust"
        except Exception:
            return "python"
    raise ValueError(f"Unsupported backend: {backend!r}")


def _palette_from_worker_data(palette_data: dict) -> BlockPalette:
    return BlockPalette(
        block_to_id=dict(palette_data["block_to_id"]),
        id_to_block={int(k): v for k, v in palette_data["id_to_block"].items()},
        group_variants=palette_data["group_variants"],
    )


def _palette_to_worker_data(palette: BlockPalette) -> dict:
    return {
        "block_to_id": palette.block_to_id,
        "id_to_block": {str(k): v for k, v in palette.id_to_block.items()},
        "group_variants": palette.group_variants,
    }


def _process_contextual_raw_mask_region(args: tuple) -> dict:
    (
        region_file_str,
        clean_world_dir_str,
        target_world_dir_str,
        palette_data,
        backend,
        min_changed_voxels,
        min_changed_columns,
        max_component_x,
        max_component_z,
        column_close_radius,
        max_y_gap,
        cave_margin,
        build_protection_radius,
        trial_chamber_expand,
        strong_build_only,
        suppress_surface_vegetation,
        vegetation_surface_depth,
        vegetation_build_protection_radius,
        split_landscape_shell,
        emit_landscape_proposals,
        landscape_shell_depth,
        landscape_min_footprint_columns,
        landscape_min_shell_ratio,
        landscape_min_material_ratio,
        landscape_max_structural_ratio,
        soft_preserve_structural_radius,
        stitch,
        stats_mode,
        part_path_str,
        settings_key,
    ) = args
    total_start = time.perf_counter()
    timings: dict[str, float] = {}
    region_file = Path(region_file_str)
    clean_world_dir = Path(clean_world_dir_str)
    target_world_dir = Path(target_world_dir_str)
    palette = _palette_from_worker_data(palette_data)
    air_id = palette.get_or_add(BlockState("minecraft:air"))
    loader = contextual_region_loader(backend)
    clean_accessor = RegionBlockAccessor(clean_world_dir, palette, air_id, loader=loader)
    target_accessor = RegionBlockAccessor(target_world_dir, palette, air_id, loader=loader)

    step = time.perf_counter()
    header, raw_mask = read_raw_mask_region_mask(region_file, use_fast=backend != "python")
    timings["raw_decode_s"] = time.perf_counter() - step
    region = tuple(header["region"])
    y_min = int(header["y_min"])

    step = time.perf_counter()
    clean_chunks = clean_accessor.region_chunks(region)
    target_chunks = target_accessor.region_chunks(region)
    timings["anvil_load_s"] = time.perf_counter() - step

    step = time.perf_counter()
    trial_context = read_trial_chamber_context(
        overworld_region_dir(target_world_dir) / f"r.{region[0]}.{region[1]}.mca",
        region,
        expand=trial_chamber_expand,
    )
    timings["trial_context_s"] = time.perf_counter() - step

    step = time.perf_counter()
    filtered = filter_contextual_raw_mask_region(
        raw_mask,
        region,
        y_min,
        clean_chunks,
        target_chunks,
        clean_accessor,
        target_accessor,
        palette,
        air_id,
        trial_context,
        cave_margin=cave_margin,
        build_protection_radius=build_protection_radius,
        strong_build_only=strong_build_only,
        suppress_surface_vegetation=suppress_surface_vegetation,
        vegetation_surface_depth=vegetation_surface_depth,
        vegetation_build_protection_radius=vegetation_build_protection_radius,
    )
    timings["filter_s"] = time.perf_counter() - step

    step = time.perf_counter()
    layered = split_landscape_shell_layers(
        filtered["proposal_mask"],
        target_chunks,
        palette,
        y_min,
        filtered["surface_y"],
        filtered["structural_build_evidence_mask"],
        filtered["micro_build_evidence_mask"],
        split_landscape_shell=split_landscape_shell,
        emit_landscape_proposals=emit_landscape_proposals,
        landscape_shell_depth=landscape_shell_depth,
        landscape_min_footprint_columns=landscape_min_footprint_columns,
        landscape_min_shell_ratio=landscape_min_shell_ratio,
        landscape_min_material_ratio=landscape_min_material_ratio,
        landscape_max_structural_ratio=landscape_max_structural_ratio,
        soft_preserve_structural_radius=soft_preserve_structural_radius,
    )
    timings["landscape_split_s"] = time.perf_counter() - step

    step = time.perf_counter()
    if stitch or stats_mode == STATS_MODE_BASIC:
        object_proposals = fragmentize_contextual_raw_mask_region(
            layered["object_mask"],
            region,
            y_min,
            max_y_gap=max_y_gap,
            component_layer="object",
        )
        landscape_proposals = fragmentize_contextual_raw_mask_region(
            layered["landscape_mask"],
            region,
            y_min,
            max_y_gap=max_y_gap,
            component_layer="landscape",
        )
        proposals = object_proposals + landscape_proposals
        if stitch:
            interior_fragments, border_fragments = split_interior_and_border_fragments(proposals, region)
        else:
            interior_fragments, border_fragments = proposals, []
        interior_proposals = finalize_basic_fragments(
            interior_fragments,
            min_changed_voxels,
            min_changed_columns,
            max_component_x,
            max_component_z,
        )
    else:
        interior_proposals = componentize_contextual_raw_mask_region(
            layered["object_mask"] | layered["landscape_mask"],
            raw_mask,
            filtered["reason_codes"],
            filtered["cave_mask"],
            filtered["build_evidence_mask"],
            filtered["protected_mask"],
            clean_chunks,
            target_chunks,
            palette,
            air_id,
            region,
            y_min,
            min_changed_voxels=min_changed_voxels,
            min_changed_columns=min_changed_columns,
            max_component_x=max_component_x,
            max_component_z=max_component_z,
            column_close_radius=column_close_radius,
            max_y_gap=max_y_gap,
        )
        border_fragments = []
    timings["label_s"] = time.perf_counter() - step

    summary = dict(filtered["summary"])
    summary.update(layered["summary"])
    summary["proposal_fragments"] = len(proposals) if (stitch or stats_mode == STATS_MODE_BASIC) else len(interior_proposals)
    summary["object_fragments"] = len([proposal for proposal in proposals if proposal.stats.get("component_layer") == "object"]) if (stitch or stats_mode == STATS_MODE_BASIC) else 0
    summary["landscape_fragments"] = len([proposal for proposal in proposals if proposal.stats.get("component_layer") == "landscape"]) if (stitch or stats_mode == STATS_MODE_BASIC) else 0
    summary["interior_proposals"] = len(interior_proposals)
    summary["border_fragments"] = len(border_fragments)
    summary["border_fragment_voxels"] = int(sum(int(fragment.mask.sum()) for fragment in border_fragments))
    summary["trial_chamber_boxes"] = len(trial_context.boxes)
    summary["trial_chamber_suspect_chunks"] = len(trial_context.suspect_chunks)
    timings["total_s"] = time.perf_counter() - total_start
    part = {
        "format": CONTEXTUAL_PART_FORMAT,
        "settings_key": settings_key,
        "region": list(region),
        "summary": summary,
        "timings": timings,
        "interior_proposals": [proposal.to_json() for proposal in interior_proposals],
        "border_fragments": [fragment.to_json() for fragment in border_fragments],
    }
    write_contextual_part(part_path_str, part)
    return {
        "region": region,
        "part_path": str(part_path_str),
        "summary": summary,
        "timings": timings,
    }


def _print_contextual_progress(done: int, total: int, result: dict, start_time: float) -> None:
    elapsed = time.perf_counter() - start_time
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 else 0.0
    region = tuple(result["region"])
    summary = result["summary"]
    timings = result.get("timings", {})
    print(
        f"[{done}/{total}] r.{region[0]}.{region[1]} "
        f"raw={summary['raw_mask_voxels']} filtered={summary['filtered_noise_voxels']} "
        f"candidates={summary['proposal_candidate_voxels']} "
        f"obj={summary.get('object_fragments', 0)} land={summary.get('landscape_fragments', 0)} "
        f"shell={summary.get('landscape_shell_voxels', 0)} "
        f"interior={summary.get('interior_proposals', 0)} border={summary.get('border_fragments', 0)} "
        f"region={timings.get('total_s', 0.0):.1f}s ETA={eta:.0f}s",
        flush=True,
    )


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def proposal_world_coords(proposal: DiffProposal) -> np.ndarray:
    coords = np.argwhere(proposal.mask).astype(np.int32, copy=False)
    if coords.size == 0:
        return coords.reshape((0, 3))
    coords[:, 0] += int(proposal.origin[0])
    coords[:, 1] += int(proposal.origin[1])
    coords[:, 2] += int(proposal.origin[2])
    return coords


def proposal_boundary_world_coords(proposal: DiffProposal) -> np.ndarray:
    if not proposal.mask.any():
        return np.empty((0, 3), dtype=np.int32)
    coords = proposal_world_coords(proposal)
    if coords.size == 0:
        return coords.reshape((0, 3))
    edge = (
        np.isin(coords[:, 0] % REGION_SIZE, (0, REGION_SIZE - 1))
        | np.isin(coords[:, 2] % REGION_SIZE, (0, REGION_SIZE - 1))
    )
    return coords[edge]


def proposal_region(proposal: DiffProposal) -> tuple[int, int]:
    return int(proposal.origin[0]) // REGION_SIZE, int(proposal.origin[2]) // REGION_SIZE


def proposal_passes_thresholds(mask: np.ndarray, min_changed_voxels: int, min_changed_columns: int) -> bool:
    return int(mask.sum()) >= min_changed_voxels and int(mask.any(axis=1).sum()) >= min_changed_columns


def build_mask_from_world_coords(coords: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    shape = tuple(int(v) for v in (maxs - mins))
    mask = np.zeros(shape, dtype=bool)
    local = coords - mins
    mask[local[:, 0], local[:, 1], local[:, 2]] = True
    return mask, (int(mins[0]), int(mins[1]), int(mins[2]))


def split_world_coords(
    coords: np.ndarray,
    max_component_x: int,
    max_component_z: int,
    max_y_gap: int,
) -> Iterable[np.ndarray]:
    if coords.size == 0:
        return []
    parts: list[np.ndarray] = []
    unique_y = np.unique(coords[:, 1])
    start_y = int(unique_y[0])
    prev_y = int(unique_y[0])
    y_ranges: list[tuple[int, int]] = []
    for y in unique_y[1:]:
        y = int(y)
        if y - prev_y - 1 > max_y_gap:
            y_ranges.append((start_y, prev_y))
            start_y = y
        prev_y = y
    y_ranges.append((start_y, prev_y))

    for y0, y1 in y_ranges:
        y_coords = coords[(coords[:, 1] >= y0) & (coords[:, 1] <= y1)]
        if y_coords.size == 0:
            continue
        min_x = int(y_coords[:, 0].min())
        max_x = int(y_coords[:, 0].max())
        min_z = int(y_coords[:, 2].min())
        max_z = int(y_coords[:, 2].max())
        for sx in range(min_x, max_x + 1, max_component_x):
            for sz in range(min_z, max_z + 1, max_component_z):
                part = y_coords[
                    (y_coords[:, 0] >= sx)
                    & (y_coords[:, 0] < sx + max_component_x)
                    & (y_coords[:, 2] >= sz)
                    & (y_coords[:, 2] < sz + max_component_z)
                ]
                if part.size:
                    parts.append(part)
    return parts


def world_contextual_stats(
    coords: np.ndarray,
    clean_accessor: RegionBlockAccessor,
    target_accessor: RegionBlockAccessor,
    palette: BlockPalette,
    air_id: int,
    world_origin: tuple[int, int, int],
    source_regions: Iterable[tuple[int, int]],
) -> dict:
    added = 0
    replaced = 0
    removed = 0
    clean_non_air = 0
    target_non_air = 0
    material_counts: dict[str, int] = {}
    changed_columns: set[tuple[int, int]] = set()

    for world_x, world_y, world_z in coords:
        world_x = int(world_x)
        world_y = int(world_y)
        world_z = int(world_z)
        changed_columns.add((world_x, world_z))
        clean_id = clean_accessor.block_id(world_x, world_y, world_z)
        target_id = target_accessor.block_id(world_x, world_y, world_z)
        clean_name = palette_name(palette, clean_id)
        target_name = palette_name(palette, target_id)
        clean_air = is_air_name(clean_name)
        target_air = is_air_name(target_name)
        if not clean_air:
            clean_non_air += 1
        if not target_air:
            target_non_air += 1
            base = base_block_name(target_name)
            material_counts[base] = material_counts.get(base, 0) + 1
        if clean_air and not target_air:
            added += 1
        elif not clean_air and target_air:
            removed += 1
        elif not clean_air and not target_air and clean_id != target_id:
            replaced += 1

    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    material_counts = dict(sorted(material_counts.items(), key=lambda item: (-item[1], item[0]))[:20])
    return {
        "world_origin": list(world_origin),
        "changed_voxels": int(coords.shape[0]),
        "changed_columns": len(changed_columns),
        "added_voxels": added,
        "removed_voxels": removed,
        "replaced_voxels": replaced,
        "target_non_air_voxels": target_non_air,
        "clean_non_air_voxels": clean_non_air,
        "raw_mask_voxels": int(coords.shape[0]),
        "filtered_noise_voxels": 0,
        "noise_filter_reasons": {},
        "cave_context_voxels": 0,
        "build_evidence_voxels": 0,
        "build_protected_voxels": 0,
        "target_material_counts": material_counts,
        "stitched_regions": [list(region) for region in sorted(set(source_regions))],
        "world_bounds": {
            "min": [int(mins[0]), int(mins[1]), int(mins[2])],
            "max": [int(maxs[0]), int(maxs[1]), int(maxs[2])],
        },
    }


def basic_world_coord_stats(
    coords: np.ndarray,
    world_origin: tuple[int, int, int],
    source_regions: Iterable[tuple[int, int]],
) -> dict:
    if coords.size == 0:
        return basic_contextual_stats(world_origin, (0, 0, 0), 0, 0, source_regions)
    columns = np.unique(coords[:, (0, 2)], axis=0)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    stats = basic_contextual_stats(
        world_origin,
        (
            int(maxs[0] - mins[0] + 1),
            int(maxs[1] - mins[1] + 1),
            int(maxs[2] - mins[2] + 1),
        ),
        int(coords.shape[0]),
        int(columns.shape[0]),
        source_regions,
    )
    stats["world_bounds"] = {
        "min": [int(mins[0]), int(mins[1]), int(mins[2])],
        "max": [int(maxs[0]), int(maxs[1]), int(maxs[2])],
    }
    return stats


def stitch_contextual_proposals(
    fragments: list[DiffProposal],
    clean_accessor: RegionBlockAccessor,
    target_accessor: RegionBlockAccessor,
    palette: BlockPalette,
    air_id: int,
    min_changed_voxels: int,
    min_changed_columns: int,
    max_component_x: int,
    max_component_z: int,
    max_y_gap: int,
    stats_mode: str = STATS_MODE_BASIC,
    progress: bool = False,
) -> list[DiffProposal]:
    if not fragments:
        return []
    if stats_mode not in STATS_MODES:
        raise ValueError(f"Unsupported stats mode: {stats_mode!r}")
    if len(fragments) > MAX_PYTHON_BORDER_FRAGMENTS:
        raise RuntimeError(
            "Border stitch input is too large for the bounded Python stitcher "
            f"({len(fragments)} fragments). "
            "This needs the Rust stitch path before running at this scale."
        )

    uf = UnionFind(len(fragments))
    fragment_regions = [proposal_region(fragment) for fragment in fragments]
    fragment_layers = [str(fragment.stats.get("component_layer", "object")) for fragment in fragments]
    boundary_coords: dict[tuple[int, int, int], int] = {}
    boundary_voxels = 0

    for idx, fragment in enumerate(fragments):
        coords = proposal_boundary_world_coords(fragment)
        if coords.size == 0:
            continue
        boundary_voxels += int(coords.shape[0])
        for world_x, world_y, world_z in coords:
            key = (int(world_x), int(world_y), int(world_z))
            other = boundary_coords.get(key)
            if other is not None and fragment_layers[other] == fragment_layers[idx]:
                uf.union(idx, other)
            else:
                boundary_coords[key] = idx
    if progress:
        print(
            f"Border stitch index: {len(fragments)} fragments, "
            f"{boundary_voxels} boundary voxels, {len(boundary_coords)} unique contacts",
            flush=True,
        )
    if boundary_voxels > MAX_PYTHON_BORDER_VOXELS:
        raise RuntimeError(
            "Border stitch input is too large for the bounded Python stitcher "
            f"({len(fragments)} fragments, {boundary_voxels} boundary voxels). "
            "This needs the Rust stitch path before running at this scale."
        )

    neighbor_offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]
    for (world_x, world_y, world_z), idx in list(boundary_coords.items()):
        for dx, dy, dz in neighbor_offsets:
            other = boundary_coords.get((world_x + dx, world_y + dy, world_z + dz))
            if (
                other is not None
                and fragment_regions[other] != fragment_regions[idx]
                and fragment_layers[other] == fragment_layers[idx]
            ):
                uf.union(idx, other)
    if progress:
        print("Border stitch union complete; grouping fragments...", flush=True)

    groups: dict[int, list[int]] = {}
    for idx in range(len(fragments)):
        groups.setdefault(uf.find(idx), []).append(idx)

    stitched: list[DiffProposal] = []
    owner_counts: dict[tuple[int, int], int] = {}
    ordered_groups = sorted(
        groups.values(),
        key=lambda ids: min(fragments[idx].origin for idx in ids),
    )
    group_start = time.perf_counter()
    for group_i, group_ids in enumerate(ordered_groups, start=1):
        if progress and (group_i == len(ordered_groups) or group_i % 5000 == 0):
            elapsed = time.perf_counter() - group_start
            rate = group_i / elapsed if elapsed > 0 else 0.0
            eta = (len(ordered_groups) - group_i) / rate if rate > 0 else 0.0
            print(
                f"Finalizing border stitch groups {group_i}/{len(ordered_groups)} "
                f"proposals={len(stitched)} ETA={eta:.0f}s",
                flush=True,
            )
        source_regions = [fragment_regions[idx] for idx in group_ids]
        component_layer = fragment_layers[group_ids[0]]
        if len(group_ids) == 1:
            fragment = fragments[group_ids[0]]
            if (
                fragment.shape[0] <= max_component_x
                and fragment.shape[2] <= max_component_z
                and proposal_passes_thresholds(fragment.mask, min_changed_voxels, min_changed_columns)
            ):
                owner = proposal_region(fragment)
                next_i = owner_counts.get(owner, 0)
                owner_counts[owner] = next_i + 1
                if stats_mode == STATS_MODE_RICH and fragment.stats.get("fast_fragment"):
                    coords = proposal_world_coords(fragment)
                    stats = world_contextual_stats(
                        coords,
                        clean_accessor,
                        target_accessor,
                        palette,
                        air_id,
                        fragment.origin,
                        [owner],
                    )
                else:
                    stats = dict(fragment.stats)
                    stats["stitched_regions"] = [list(owner)]
                    stats.setdefault("stats_mode", stats_mode)
                    stats.setdefault("component_layer", component_layer)
                proposal_id = f"diff-r{owner[0]}.{owner[1]}-c{next_i:04d}"
                stitched.append(DiffProposal(
                    id=proposal_id,
                    parent_id=None,
                    origin=fragment.origin,
                    shape=fragment.shape,
                    mask=fragment.mask,
                    stats=stats,
                    category_hint=category_hint(stats),
                ))
                continue

        coords = np.concatenate([proposal_world_coords(fragments[idx]) for idx in group_ids], axis=0)
        if coords.shape[0] > 1:
            coords = np.unique(coords, axis=0)
        for part_coords in split_world_coords(coords, max_component_x, max_component_z, max_y_gap):
            mask, origin = build_mask_from_world_coords(part_coords)
            if not proposal_passes_thresholds(mask, min_changed_voxels, min_changed_columns):
                continue
            owner = (origin[0] // REGION_SIZE, origin[2] // REGION_SIZE)
            next_i = owner_counts.get(owner, 0)
            owner_counts[owner] = next_i + 1
            proposal_id = f"diff-r{owner[0]}.{owner[1]}-c{next_i:04d}"
            if stats_mode == STATS_MODE_RICH:
                stats = world_contextual_stats(
                    part_coords,
                    clean_accessor,
                    target_accessor,
                    palette,
                    air_id,
                    origin,
                    source_regions,
                )
            else:
                stats = basic_world_coord_stats(part_coords, origin, source_regions)
                stats = apply_component_layer_stats(stats, component_layer, int(mask.sum()))
            stitched.append(DiffProposal(
                id=proposal_id,
                parent_id=None,
                origin=origin,
                shape=mask.shape,
                mask=mask,
                stats=stats,
                category_hint=category_hint(stats),
            ))

    return stitched


def componentize_raw_mask_cache_directory(
    raw_mask_cache_dir: str | Path,
    clean_world_dir: str | Path,
    target_world_dir: str | Path,
    output_dir: str | Path,
    palette_path: str | Path,
    min_changed_voxels: int = 8,
    min_changed_columns: int = 2,
    max_component_x: int = 128,
    max_component_z: int = 128,
    column_close_radius: int = 1,
    max_y_gap: int = 3,
    max_regions: int | None = None,
    cave_margin: int = CAVE_CONTEXT_MARGIN,
    build_protection_radius: int = BUILD_PROTECTION_RADIUS,
    trial_chamber_expand: int = TRIAL_CHAMBER_EXPAND,
    strong_build_only: bool = True,
    suppress_surface_vegetation: bool = True,
    vegetation_surface_depth: int = VEGETATION_SURFACE_DEPTH,
    vegetation_build_protection_radius: int = VEGETATION_BUILD_PROTECTION_RADIUS,
    split_landscape_shell: bool = True,
    emit_landscape_proposals: bool = True,
    landscape_shell_depth: int = LANDSCAPE_SHELL_DEPTH,
    landscape_min_footprint_columns: int = LANDSCAPE_MIN_FOOTPRINT_COLUMNS,
    landscape_min_shell_ratio: float = LANDSCAPE_MIN_SHELL_RATIO,
    landscape_min_material_ratio: float = LANDSCAPE_MIN_MATERIAL_RATIO,
    landscape_max_structural_ratio: float = LANDSCAPE_MAX_STRUCTURAL_RATIO,
    soft_preserve_structural_radius: int = SOFT_PRESERVE_STRUCTURAL_RADIUS,
    regions: Iterable[tuple[int, int]] | None = None,
    workers: int = 0,
    backend: str = "auto",
    stitch: bool = True,
    stats_mode: str = STATS_MODE_BASIC,
    resume: bool = True,
    profile: bool = False,
) -> dict:
    total_start = time.perf_counter()
    raw_mask_cache_dir = Path(raw_mask_cache_dir)
    clean_world_dir = Path(clean_world_dir)
    target_world_dir = Path(target_world_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = raw_mask_cache_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Raw mask cache manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != RAW_MASK_CACHE_FORMAT or manifest.get("storage") != "region-bundle":
        raise ValueError("componentize-raw-mask-cache requires region-bundled raw mask cache")
    if manifest.get("mode") != COMPONENT_SOURCE_TARGET_SOLID:
        raise ValueError(f"componentize-raw-mask-cache expects target-solid cache, got {manifest.get('mode')!r}")

    if stats_mode not in STATS_MODES:
        raise ValueError(f"Unsupported stats mode: {stats_mode!r}")
    if stitch and stats_mode == STATS_MODE_RICH:
        raise ValueError(
            "Rich final stats are not available with cross-region stitching yet. "
            "Use --stats-mode basic for full stitched runs, or --no-stitch --stats-mode rich for small diagnostics."
        )

    palette = BlockPalette.load(palette_path)
    air_id = palette.get_or_add(BlockState("minecraft:air"))
    backend_used = contextual_backend_used(backend)
    region_files = sorted((raw_mask_cache_dir / "regions").glob("r.*.*.mcrmaskregion"))
    if regions is not None:
        region_filter = set(regions)
        region_files = [path for path in region_files if region_coords(path) in region_filter]
    if max_regions is not None:
        region_files = region_files[:max_regions]
    if workers <= 0:
        workers = 1 if len(region_files) <= 1 else max(1, min((os.cpu_count() or 2) - 1, 2))
    print(
        f"Contextual raw mask componentizer: {len(region_files)} regions, "
        f"workers={workers}, backend={backend_used}, stitch={stitch}, stats={stats_mode}, resume={resume}",
        flush=True,
    )
    parts_dir = output_dir / CONTEXTUAL_WORK_DIR / CONTEXTUAL_PART_DIR
    parts_dir.mkdir(parents=True, exist_ok=True)
    settings_payload = {
        "raw_mask_cache_version": manifest.get("cache_version", ""),
        "raw_mask_cache_mode": manifest.get("mode", ""),
        "clean_world_dir": str(clean_world_dir),
        "target_world_dir": str(target_world_dir),
        "palette_path": str(palette_path),
        "min_changed_voxels": min_changed_voxels,
        "min_changed_columns": min_changed_columns,
        "max_component_x": max_component_x,
        "max_component_z": max_component_z,
        "column_close_radius": column_close_radius,
        "max_y_gap": max_y_gap,
        "cave_margin": cave_margin,
        "build_protection_radius": build_protection_radius,
        "trial_chamber_expand": trial_chamber_expand,
        "strong_build_only": strong_build_only,
        "suppress_surface_vegetation": suppress_surface_vegetation,
        "vegetation_surface_depth": vegetation_surface_depth,
        "vegetation_build_protection_radius": vegetation_build_protection_radius,
        "split_landscape_shell": split_landscape_shell,
        "emit_landscape_proposals": emit_landscape_proposals,
        "landscape_shell_depth": landscape_shell_depth,
        "landscape_min_footprint_columns": landscape_min_footprint_columns,
        "landscape_min_shell_ratio": landscape_min_shell_ratio,
        "landscape_min_material_ratio": landscape_min_material_ratio,
        "landscape_max_structural_ratio": landscape_max_structural_ratio,
        "soft_preserve_structural_radius": soft_preserve_structural_radius,
        "backend_used": backend_used,
        "stitch": stitch,
        "stats_mode": stats_mode,
        "filter_rules": CONTEXTUAL_FILTER_RULES,
    }
    settings_key = contextual_settings_key(settings_payload)

    total_raw_voxels = 0
    total_filtered_voxels = 0
    total_remaining_voxels = 0
    total_proposal_candidate_voxels = 0
    total_landscape_shell_voxels = 0
    total_object_voxels_after_shell_split = 0
    total_landscape_components_split = 0
    total_micro_evidence_soft_voxels_suppressed = 0
    reason_totals: dict[str, int] = {}
    region_summaries: list[dict] = []
    timings: dict[str, object] = {
        "backend": backend_used,
        "workers": workers,
        "stats_mode": stats_mode,
        "checkpoint_dir": str(parts_dir),
        "regions": {},
    }
    palette_data = _palette_to_worker_data(palette)
    work_items = []
    results: list[dict] = []
    region_part_paths: dict[tuple[int, int], Path] = {}
    checkpointed = 0
    for region_file in region_files:
        region = region_coords(region_file)
        part_path = contextual_part_path(parts_dir, region)
        region_part_paths[region] = part_path
        part = load_valid_contextual_part(part_path, settings_key) if resume else None
        if part is not None:
            checkpointed += 1
            results.append({
                "region": tuple(part["region"]),
                "part_path": str(part_path),
                "summary": dict(part["summary"]),
                "timings": dict(part.get("timings", {})),
                "checkpointed": True,
            })
            continue
        work_items.append((
            str(region_file),
            str(clean_world_dir),
            str(target_world_dir),
            palette_data,
            backend,
            min_changed_voxels,
            min_changed_columns,
            max_component_x,
            max_component_z,
            column_close_radius,
            max_y_gap,
            cave_margin,
            build_protection_radius,
            trial_chamber_expand,
            strong_build_only,
            suppress_surface_vegetation,
            vegetation_surface_depth,
            vegetation_build_protection_radius,
            split_landscape_shell,
            emit_landscape_proposals,
            landscape_shell_depth,
            landscape_min_footprint_columns,
            landscape_min_shell_ratio,
            landscape_min_material_ratio,
            landscape_max_structural_ratio,
            soft_preserve_structural_radius,
            stitch,
            stats_mode,
            str(part_path),
            settings_key,
        ))
    if checkpointed:
        print(f"Checkpoint resume: {checkpointed}/{len(region_files)} region parts already complete", flush=True)

    step = time.perf_counter()
    processing_start = time.perf_counter()
    if workers == 1:
        for i, item in enumerate(work_items, start=1):
            result = _process_contextual_raw_mask_region(item)
            results.append(result)
            _print_contextual_progress(i, len(work_items), result, processing_start)
    else:
        with Pool(workers) as pool:
            for i, result in enumerate(pool.imap_unordered(_process_contextual_raw_mask_region, work_items), start=1):
                results.append(result)
                _print_contextual_progress(i, len(work_items), result, processing_start)
    results.sort(key=lambda item: item["region"])
    timings["region_processing_s"] = time.perf_counter() - step

    processed_regions: list[tuple[int, int]] = []
    for result in results:
        region = tuple(result["region"])
        processed_regions.append(region)
        summary = dict(result["summary"])
        summary["proposals"] = 0
        region_summaries.append(summary)
        total_raw_voxels += int(summary["raw_mask_voxels"])
        total_filtered_voxels += int(summary["filtered_noise_voxels"])
        total_remaining_voxels += int(summary["remaining_voxels"])
        total_proposal_candidate_voxels += int(summary["proposal_candidate_voxels"])
        total_landscape_shell_voxels += int(summary.get("landscape_shell_voxels", 0))
        total_object_voxels_after_shell_split += int(summary.get("object_voxels_after_shell_split", 0))
        total_landscape_components_split += int(summary.get("landscape_components_split", 0))
        total_micro_evidence_soft_voxels_suppressed += int(summary.get("micro_evidence_soft_voxels_suppressed", 0))
        for reason, count in summary["noise_filter_reasons"].items():
            reason_totals[reason] = reason_totals.get(reason, 0) + int(count)
        if profile:
            timings["regions"][f"r.{region[0]}.{region[1]}"] = result["timings"]

    step = time.perf_counter()
    border_proposals: list[DiffProposal] = []
    if stitch:
        border_fragments: list[DiffProposal] = []
        print(f"Loading border fragments from {len(processed_regions)} region parts...", flush=True)
        load_start = time.perf_counter()
        for i, region in enumerate(processed_regions, start=1):
            part = load_valid_contextual_part(region_part_paths[region], settings_key)
            if part is None:
                raise RuntimeError(f"Missing or stale contextual part for r.{region[0]}.{region[1]}")
            border_entries = part.get("border_fragments", [])
            border_fragments.extend(diff_proposal_from_json(entry) for entry in border_entries)
            if i == len(processed_regions) or i % 50 == 0:
                elapsed = time.perf_counter() - load_start
                print(
                    f"Loaded border fragments from {i}/{len(processed_regions)} regions: "
                    f"{len(border_fragments)} fragments ({elapsed:.1f}s)",
                    flush=True,
                )
        timings["border_load_s"] = time.perf_counter() - load_start
        print(
            f"Stitching {len(border_fragments)} border fragments across {len(processed_regions)} regions...",
            flush=True,
        )
        border_proposals = stitch_contextual_proposals(
            border_fragments,
            clean_accessor=None,
            target_accessor=None,
            palette=palette,
            air_id=air_id,
            min_changed_voxels=min_changed_voxels,
            min_changed_columns=min_changed_columns,
            max_component_x=max_component_x,
            max_component_z=max_component_z,
            max_y_gap=max_y_gap,
            stats_mode=stats_mode,
            progress=True,
        )
    else:
        print(
            "Cross-region stitching disabled; using per-region finalized proposals only.",
            flush=True,
        )
    timings["stitch_s"] = time.perf_counter() - step
    print(
        f"Border proposals after {'stitching' if stitch else 'thresholding'}: "
        f"{len(border_proposals)} in {timings['stitch_s']:.1f}s",
        flush=True,
    )

    border_json_by_region: dict[tuple[int, int], list[dict]] = {}
    for proposal in border_proposals:
        owner = proposal_region(proposal)
        border_json_by_region.setdefault(owner, []).append(proposal.to_json())

    step = time.perf_counter()
    print(f"Writing proposal JSONL files to {output_dir}...", flush=True)
    proposal_counts: dict[tuple[int, int], int] = {}
    output_regions = sorted(set(processed_regions) | set(border_json_by_region))
    for i, region in enumerate(output_regions, start=1):
        rx, rz = region
        part = load_valid_contextual_part(region_part_paths.get(region, contextual_part_path(parts_dir, region)), settings_key)
        entries = list(part.get("interior_proposals", [])) if part is not None else []
        entries.extend(border_json_by_region.get(region, []))
        entries.sort(key=proposal_json_sort_key)
        with open(output_dir / f"r.{rx}.{rz}.jsonl", "w") as out:
            for index, entry in enumerate(entries):
                out.write(json.dumps(renumber_proposal_json(entry, region, index), separators=(",", ":")) + "\n")
        proposal_counts[region] = len(entries)
        if i == len(output_regions) or i % 50 == 0:
            print(f"Wrote proposal files for {i}/{len(output_regions)} regions", flush=True)
    timings["json_write_s"] = time.perf_counter() - step
    timings["total_s"] = time.perf_counter() - total_start
    print(
        f"Wrote JSONL in {timings['json_write_s']:.1f}s; total elapsed {timings['total_s']:.1f}s",
        flush=True,
    )
    for summary in region_summaries:
        region = tuple(summary["region"])
        summary["proposals"] = proposal_counts.get(region, 0)
    total_proposals = sum(proposal_counts.values())

    config = {
        "format": "mcwiz_diff_proposal_manifest_v1",
        "source": "contextual_raw_mask_cache",
        "filter_rules": CONTEXTUAL_FILTER_RULES,
        "raw_mask_cache_dir": str(raw_mask_cache_dir),
        "raw_mask_cache_version": manifest.get("cache_version", ""),
        "raw_mask_cache_mode": manifest.get("mode", ""),
        "clean_world_dir": str(clean_world_dir),
        "target_world_dir": str(target_world_dir),
        "palette_path": str(palette_path),
        "min_changed_voxels": min_changed_voxels,
        "min_changed_columns": min_changed_columns,
        "max_component_x": max_component_x,
        "max_component_z": max_component_z,
        "column_close_radius": column_close_radius,
        "max_y_gap": max_y_gap,
        "cave_margin": cave_margin,
        "build_protection_radius": build_protection_radius,
        "trial_chamber_expand": trial_chamber_expand,
        "strong_build_only": strong_build_only,
        "suppress_surface_vegetation": suppress_surface_vegetation,
        "vegetation_surface_depth": vegetation_surface_depth,
        "vegetation_build_protection_radius": vegetation_build_protection_radius,
        "split_landscape_shell": split_landscape_shell,
        "emit_landscape_proposals": emit_landscape_proposals,
        "landscape_shell_depth": landscape_shell_depth,
        "landscape_min_footprint_columns": landscape_min_footprint_columns,
        "landscape_min_shell_ratio": landscape_min_shell_ratio,
        "landscape_min_material_ratio": landscape_min_material_ratio,
        "landscape_max_structural_ratio": landscape_max_structural_ratio,
        "soft_preserve_structural_radius": soft_preserve_structural_radius,
        "component_connectivity": "3d_26_connected",
        "workers": workers,
        "backend": backend,
        "backend_used": backend_used,
        "stats_mode": stats_mode,
        "resume": resume,
        "checkpoint_dir": str(parts_dir),
        "checkpointed_regions": checkpointed,
        "cross_region_stitching": stitch,
    }
    if profile:
        config["profile"] = timings
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    summary = {
        "format": "mcwiz_contextual_raw_mask_noise_summary_v1",
        "regions": len(region_files),
        "proposals": total_proposals,
        "raw_mask_voxels": total_raw_voxels,
        "filtered_noise_voxels": total_filtered_voxels,
        "remaining_voxels": total_remaining_voxels,
        "proposal_candidate_voxels": total_proposal_candidate_voxels,
        "landscape_shell_voxels": total_landscape_shell_voxels,
        "object_voxels_after_shell_split": total_object_voxels_after_shell_split,
        "landscape_components_split": total_landscape_components_split,
        "micro_evidence_soft_voxels_suppressed": total_micro_evidence_soft_voxels_suppressed,
        "noise_filter_reasons": dict(sorted(reason_totals.items())),
        "region_summaries": region_summaries,
    }
    if profile:
        summary["profile"] = timings
    (output_dir / "noise_filter_summary.json").write_text(json.dumps(summary, indent=2))
    palette.save(output_dir / "palette.json")
    return {
        "proposals": total_proposals,
        "regions": len(region_files),
        "raw_mask_voxels": total_raw_voxels,
        "filtered_noise_voxels": total_filtered_voxels,
        "remaining_voxels": total_remaining_voxels,
        "proposal_candidate_voxels": total_proposal_candidate_voxels,
        "landscape_shell_voxels": total_landscape_shell_voxels,
        "object_voxels_after_shell_split": total_object_voxels_after_shell_split,
        "landscape_components_split": total_landscape_components_split,
        "micro_evidence_soft_voxels_suppressed": total_micro_evidence_soft_voxels_suppressed,
        "output_dir": str(output_dir),
        "workers": workers,
        "backend_used": backend_used,
        "stats_mode": stats_mode,
    }


def write_raw_mask_tile(
    path: str | Path,
    tile_mask: np.ndarray,
    world_chunk_x: int,
    world_chunk_z: int,
    y_min: int,
) -> None:
    tile_mask = np.asarray(tile_mask, dtype=bool)
    if tile_mask.ndim != 3 or tile_mask.shape[0] != SECTION_SIZE or tile_mask.shape[2] != SECTION_SIZE:
        raise ValueError(f"raw mask tile shape must be (16, Y, 16), got {tile_mask.shape}")
    y_count = int(tile_mask.shape[1])
    packed = np.packbits(tile_mask.transpose(1, 2, 0).reshape(-1), bitorder="little").tobytes()
    compressed = zlib.compress(packed, level=6)
    header = struct.pack(
        ">8siiiiiiii",
        RAW_MASK_TILE_MAGIC,
        RAW_MASK_TILE_VERSION,
        int(world_chunk_x),
        int(world_chunk_z),
        int(y_min),
        y_count,
        int(tile_mask.sum()),
        len(packed),
        len(compressed),
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".tmp-{os.getpid()}-{path.name}")
    try:
        tmp_path.write_bytes(header + compressed)
        tmp_path.replace(path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        finally:
            raise


def read_raw_mask_tile(path: str | Path) -> dict:
    raw = Path(path).read_bytes()
    header_size = struct.calcsize(">8siiiiiiii")
    magic, version, chunk_x, chunk_z, y_min, y_count, included, uncompressed, compressed_len = struct.unpack(
        ">8siiiiiiii", raw[:header_size]
    )
    if magic != RAW_MASK_TILE_MAGIC or version != RAW_MASK_TILE_VERSION:
        raise ValueError("Unsupported raw mask tile")
    compressed = raw[header_size:header_size + compressed_len]
    packed = zlib.decompress(compressed)
    if len(packed) != uncompressed:
        raise ValueError("Raw mask tile decompressed size mismatch")
    flat = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")[:SECTION_SIZE * y_count * SECTION_SIZE]
    mask = flat.reshape((y_count, SECTION_SIZE, SECTION_SIZE)).transpose(2, 0, 1).astype(bool, copy=False)
    return {
        "world_chunk_x": chunk_x,
        "world_chunk_z": chunk_z,
        "y_min": y_min,
        "y_count": y_count,
        "included": included,
        "mask": mask,
    }


def raw_source_mask(diff: RawRegionDiff, component_source: str) -> np.ndarray:
    if component_source == COMPONENT_SOURCE_TARGET_SOLID:
        return diff.added | diff.replaced
    if component_source == COMPONENT_SOURCE_ADDED:
        return diff.added
    if component_source == COMPONENT_SOURCE_REPLACED:
        return diff.replaced
    if component_source == COMPONENT_SOURCE_ALL:
        return diff.added | diff.removed | diff.replaced
    raise ValueError(f"Unsupported component_source: {component_source!r}")


def split_mask_by_y_gaps(mask: np.ndarray, max_y_gap: int) -> Iterable[np.ndarray]:
    y_indices = np.flatnonzero(mask.any(axis=(0, 2)))
    if y_indices.size == 0:
        return []

    parts = []
    start = int(y_indices[0])
    prev = int(y_indices[0])
    for y in y_indices[1:]:
        y = int(y)
        if y - prev - 1 > max_y_gap:
            part = np.zeros(mask.shape, dtype=bool)
            part[:, start:prev + 1, :] = mask[:, start:prev + 1, :]
            parts.append(part)
            start = y
        prev = y
    part = np.zeros(mask.shape, dtype=bool)
    part[:, start:prev + 1, :] = mask[:, start:prev + 1, :]
    parts.append(part)
    return parts


def raw_diff_stats(
    diff: RawRegionDiff,
    mask: np.ndarray,
    world_origin: tuple[int, int, int],
) -> dict:
    stat_region = mask.any(axis=1)[:, None, :] & mask.any(axis=(0, 2))[None, :, None]
    added = int((diff.added & stat_region).sum())
    removed = int((diff.removed & stat_region).sum())
    replaced = int((diff.replaced & stat_region).sum())
    changed = diff.added | diff.removed | diff.replaced
    changed_voxels = int((changed & stat_region).sum())
    changed_columns = int((changed & stat_region).any(axis=1).sum())
    return {
        "world_origin": list(world_origin),
        "changed_voxels": changed_voxels,
        "changed_columns": changed_columns,
        "added_voxels": added,
        "removed_voxels": removed,
        "replaced_voxels": replaced,
        "target_non_air_voxels": added + replaced,
        "clean_non_air_voxels": removed + replaced,
    }


def build_diff_proposals_for_tile(
    clean_volume: np.ndarray,
    target_volume: np.ndarray,
    world_x: int,
    y_start: int,
    world_z: int,
    air_id: int,
    id_prefix: str = "diff",
    min_changed_voxels: int = 8,
    min_changed_columns: int = 2,
    max_component_x: int = 128,
    max_component_z: int = 128,
) -> list[DiffProposal]:
    if clean_volume.shape != target_volume.shape:
        raise ValueError(f"Volume shapes differ: {clean_volume.shape} vs {target_volume.shape}")
    changed = clean_volume != target_volume
    changed_columns = changed.any(axis=1)
    if not changed_columns.any():
        return []

    labeled, num_features = ndimage.label(changed_columns)
    proposals: list[DiffProposal] = []
    component_i = 0
    for label_id in range(1, num_features + 1):
        column_component = labeled == label_id
        if int(column_component.sum()) < min_changed_columns:
            continue
        exact_mask = changed & column_component[:, None, :]
        if int(exact_mask.sum()) < min_changed_voxels:
            continue

        parent_id = f"{id_prefix}-c{component_i:04d}"
        parts = list(split_component_mask(exact_mask, max_component_x, max_component_z))
        for part_i, part_mask in enumerate(parts):
            cropped, origin_local = crop_mask(part_mask)
            if cropped is None or int(cropped.sum()) < min_changed_voxels:
                continue
            local_x, local_y, local_z = origin_local
            world_origin = (world_x + local_x, y_start + local_y, world_z + local_z)
            child_id = parent_id if len(parts) == 1 else f"{parent_id}-p{part_i:03d}"
            stats = diff_stats(
                clean_volume,
                target_volume,
                part_mask,
                air_id=air_id,
                world_origin=world_origin,
            )
            proposals.append(DiffProposal(
                id=child_id,
                parent_id=None if len(parts) == 1 else parent_id,
                origin=world_origin,
                shape=cropped.shape,
                mask=cropped,
                stats=stats,
                category_hint=category_hint(stats),
            ))
        component_i += 1
    return proposals


def split_component_mask(mask: np.ndarray, max_x: int, max_z: int) -> Iterable[np.ndarray]:
    if max_x <= 0 or max_z <= 0:
        raise ValueError("max_x and max_z must be positive")
    coords = np.argwhere(mask)
    if coords.size == 0:
        return []
    x0, _, z0 = coords.min(axis=0)
    x1, _, z1 = coords.max(axis=0)
    parts = []
    for sx in range(int(x0), int(x1) + 1, max_x):
        for sz in range(int(z0), int(z1) + 1, max_z):
            part = np.zeros(mask.shape, dtype=bool)
            part[sx:min(sx + max_x, mask.shape[0]), :, sz:min(sz + max_z, mask.shape[2])] = mask[
                sx:min(sx + max_x, mask.shape[0]),
                :,
                sz:min(sz + max_z, mask.shape[2]),
            ]
            if part.any():
                parts.append(part)
    return parts


def crop_mask(mask: np.ndarray) -> tuple[np.ndarray | None, tuple[int, int, int]]:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None, (0, 0, 0)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    cropped = mask[mins[0]:maxs[0], mins[1]:maxs[1], mins[2]:maxs[2]].copy()
    return cropped, (int(mins[0]), int(mins[1]), int(mins[2]))


def diff_stats(
    clean_volume: np.ndarray,
    target_volume: np.ndarray,
    mask: np.ndarray,
    air_id: int,
    world_origin: tuple[int, int, int],
) -> dict:
    clean = clean_volume[mask]
    target = target_volume[mask]
    added = int(((clean == air_id) & (target != air_id)).sum())
    removed = int(((clean != air_id) & (target == air_id)).sum())
    replaced = int(((clean != air_id) & (target != air_id) & (clean != target)).sum())
    changed_voxels = int(mask.sum())
    changed_columns = int(mask.any(axis=1).sum())
    return {
        "world_origin": list(world_origin),
        "changed_voxels": changed_voxels,
        "changed_columns": changed_columns,
        "added_voxels": added,
        "removed_voxels": removed,
        "replaced_voxels": replaced,
        "target_non_air_voxels": int((target != air_id).sum()),
        "clean_non_air_voxels": int((clean != air_id).sum()),
    }


def category_hint(stats: dict) -> str:
    if stats.get("category_hint_override"):
        return str(stats["category_hint_override"])
    if stats.get("component_layer") == "landscape":
        return "landscape"
    removed = int(stats.get("removed_voxels", 0))
    added = int(stats.get("added_voxels", 0))
    replaced = int(stats.get("replaced_voxels", 0))
    if removed > max(added + replaced, 1) * 2:
        return "excavation"
    if added + replaced > removed * 2 and int(stats.get("changed_columns", 0)) >= 32:
        return "landscape"
    return "unknown_modified"


def encode_mask_bits(mask: np.ndarray) -> str:
    mask = np.asarray(mask, dtype=bool)
    flat = mask.reshape(-1)
    data = bytearray((flat.size + 7) // 8)
    for idx in np.flatnonzero(flat):
        data[int(idx) // 8] |= 1 << (int(idx) % 8)
    return base64.b64encode(bytes(data)).decode("ascii")


def decode_mask_bits(encoded: str, shape: tuple[int, int, int]) -> np.ndarray:
    raw = base64.b64decode(encoded)
    total = int(np.prod(shape))
    out = np.zeros(total, dtype=bool)
    for idx in range(total):
        byte = raw[idx // 8] if idx // 8 < len(raw) else 0
        out[idx] = bool(byte & (1 << (idx % 8)))
    return out.reshape(shape)


def decode_java_mask_bits(encoded: str, shape: tuple[int, int, int]) -> np.ndarray:
    """Decode a mask written by the Paper plugin into a `(width, height, length)` array.

    Java `MaskState.maskBytes()` stores voxel `(x, y, z)` at bit
    `(y * length + z) * width + x`, which is not the order `encode_mask_bits`
    uses. Proposal JSON written by Python carries the same `mask_bit_order`
    string as Java does, so the writer has to be told apart by `format`.
    """
    width, height, length = shape
    total = width * height * length
    raw = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder="little")
    if bits.size < total:
        bits = np.concatenate([bits, np.zeros(total - bits.size, dtype=np.uint8)])
    return bits[:total].astype(bool).reshape(height, length, width).transpose(2, 0, 1)


def build_column_mask(mask: np.ndarray) -> dict:
    mask = np.asarray(mask, dtype=bool)
    width, _, length = mask.shape
    columns = mask.any(axis=1)
    runs: list[list[int]] = []
    for z in range(length):
        run_start = -1
        for x in range(width):
            included = bool(columns[x, z])
            if included and run_start < 0:
                run_start = x
            elif not included and run_start >= 0:
                runs.append([z, run_start, x - 1])
                run_start = -1
        if run_start >= 0:
            runs.append([z, run_start, width - 1])
    return {"encoding": "xz_runs_v1", "width": width, "length": length, "runs": runs}


def build_reviewed_bev_pair_dataset(
    clean_world_dir: str | Path,
    target_world_dir: str | Path,
    review_path: str | Path,
    output_dir: str | Path,
    palette_path: str | Path,
    tile_shape: tuple[int, int, int] = (64, 64, 64),
    x_stride: int = 64,
    z_stride: int = 64,
    y_stride: int = 64,
    y_min: int = -64,
    y_max: int = 320,
    max_regions: int | None = None,
    max_samples: int | None = None,
    feature_mode: str = TARGET_FEATURE_MODE,
    require_clean_coverage: bool = True,
) -> dict:
    """Build BEV pair samples using only verified accepted/hard-rejected diff labels."""
    clean_world_dir = Path(clean_world_dir)
    target_world_dir = Path(target_world_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_mode = validate_feature_mode(feature_mode)

    records = load_review_records(review_path)
    verified = [r for r in records if r.status in {REVIEW_ACCEPTED, REVIEW_REJECTED_HARD}]
    if not verified:
        raise ValueError(f"No accepted or hard-rejected review records found in {review_path}")

    palette = BlockPalette.load(palette_path)
    air_id = palette.get_or_add(BlockState("minecraft:air"))
    extractor = BEVFeatureExtractor.from_palette(palette)

    clean_region_dir = overworld_region_dir(clean_world_dir)
    target_region_dir = overworld_region_dir(target_world_dir)
    target_regions = sorted(target_region_dir.glob("*.mca"))
    common_regions = [r for r in target_regions if (clean_region_dir / r.name).exists()]
    if max_regions is not None:
        common_regions = common_regions[:max_regions]

    manifest: list[dict] = []
    sample_idx = 0
    skipped_unreviewed = 0
    skipped_missing_clean_chunks = 0
    tile_x, tile_y, tile_z = tile_shape
    y_starts = window_starts(y_min, y_max, tile_y, y_stride)

    for target_region_path in common_regions:
        if max_samples is not None and sample_idx >= max_samples:
            break
        clean_region_path = clean_region_dir / target_region_path.name
        region_x, region_z = region_coords(target_region_path)
        target_local_chunks = read_present_local_chunks(target_region_path)
        clean_local_chunks = read_present_local_chunks(clean_region_path)
        clean_chunks = load_region_sections(clean_region_path, palette)
        target_chunks = load_region_sections(target_region_path, palette)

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
                    review = rasterize_review_records(verified, world_x, y_start, world_z, tile_shape)
                    if not review["loss_mask"].any():
                        skipped_unreviewed += 1
                        continue

                    clean_volume = assemble_tile(clean_chunks, local_x, y_start, local_z, tile_shape, air_id=air_id)
                    target_volume = assemble_tile(target_chunks, local_x, y_start, local_z, tile_shape, air_id=air_id)
                    weak = (clean_volume != target_volume).sum(axis=1) >= 1
                    features = build_feature_tensor(
                        clean_volume,
                        target_volume,
                        extractor,
                        y_offset=y_start,
                        feature_mode=feature_mode,
                    )

                    fname = f"reviewed_{sample_idx:06d}.npz"
                    np.savez_compressed(
                        output_dir / fname,
                        features=features.astype(np.float32),
                        weak_mask=weak.astype(np.uint8),
                        label_mask=review["accepted_mask"].astype(np.uint8),
                        accepted_mask=review["accepted_mask"].astype(np.uint8),
                        hard_negative_mask=review["hard_negative_mask"].astype(np.uint8),
                        loss_mask=review["loss_mask"].astype(np.uint8),
                        category_mask=review["category_mask"].astype(np.int16),
                    )
                    manifest.append({
                        "file": fname,
                        "region": target_region_path.name,
                        "world_x": world_x,
                        "world_y": y_start,
                        "world_z": world_z,
                        "shape": list(tile_shape),
                        "accepted_columns": int(review["accepted_mask"].sum()),
                        "hard_negative_columns": int(review["hard_negative_mask"].sum()),
                        "loss_columns": int(review["loss_mask"].sum()),
                        "review_ids": review["review_ids"],
                        "categories": review["categories"],
                    })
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
        "review_path": str(review_path),
        "source": "reviewed_diff_pairs",
        "loss_mask": True,
        "require_clean_coverage": require_clean_coverage,
        "skipped_missing_clean_chunks": skipped_missing_clean_chunks,
    }, indent=2))
    palette.save(output_dir / "palette.json")
    return {
        "samples": len(manifest),
        "regions": len(common_regions),
        "reviews": len(verified),
        "skipped_unreviewed": skipped_unreviewed,
        "skipped_missing_clean_chunks": skipped_missing_clean_chunks,
        "output_dir": str(output_dir),
    }


def load_review_records(path: str | Path) -> list[ReviewRecord]:
    path = Path(path)
    raw_entries: list[tuple[dict, Path]] = []
    if path.is_dir():
        for file in sorted(path.rglob("*.json")):
            try:
                data = json.loads(file.read_text())
                if isinstance(data, list):
                    raw_entries.extend((item, file) for item in data if isinstance(item, dict))
                elif isinstance(data, dict):
                    if "proposals" in data and isinstance(data["proposals"], list):
                        raw_entries.extend((item, file) for item in data["proposals"] if isinstance(item, dict))
                    else:
                        raw_entries.append((data, file))
            except Exception:
                continue
        for file in sorted(path.rglob("*.jsonl")):
            raw_entries.extend(_read_jsonl(file))
    elif path.suffix.lower() == ".jsonl":
        raw_entries.extend(_read_jsonl(path))
    else:
        data = json.loads(path.read_text())
        if isinstance(data, list):
            raw_entries.extend((item, path) for item in data if isinstance(item, dict))
        elif isinstance(data, dict) and "proposals" in data and isinstance(data["proposals"], list):
            raw_entries.extend((item, path) for item in data["proposals"] if isinstance(item, dict))
        elif isinstance(data, dict):
            raw_entries.append((data, path))

    records = []
    for entry, source in raw_entries:
        record = review_record_from_json(entry, source)
        if record is not None:
            records.append(record)
    return records


def _read_jsonl(path: Path) -> list[tuple[dict, Path]]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                rows.append((item, path))
        except Exception:
            continue
    return rows


def review_record_from_json(entry: dict, source: Path) -> ReviewRecord | None:
    source_type = str(entry.get("source_type", "diff_proposal")).strip()
    if source_type and source_type != "diff_proposal":
        return None
    status = str(entry.get("review_status", "")).strip().lower()
    if status not in VERIFIED_REVIEW_STATES and status != REVIEW_PENDING:
        return None
    if status == REVIEW_PENDING or status == REVIEW_REJECTED_IGNORE:
        return None
    origin = entry.get("origin", {})
    dims = entry.get("dimensions", {})
    try:
        shape = (int(dims["width"]), int(dims["height"]), int(dims["length"]))
        if str(entry.get("format", "")) == REVIEWED_DIFF_FORMAT:
            # Exported by the Paper plugin, which uses the Java bit order.
            mask = decode_java_mask_bits(str(entry["mask_bits_base64"]), shape)
        else:
            mask = decode_mask_bits(str(entry["mask_bits_base64"]), shape)
        record_id = str(entry.get("id") or entry.get("session") or source.stem)
        category = str(entry.get("primary_category") or entry.get("category") or "unknown_modified")
        tags = entry.get("tags", [])
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]
        return ReviewRecord(
            id=record_id,
            status=status,
            category=category,
            tags=tuple(str(t) for t in tags),
            origin=(int(origin["x"]), int(origin["y"]), int(origin["z"])),
            shape=shape,
            mask=mask,
            source=str(source),
        )
    except Exception:
        return None


def rasterize_review_records(
    records: list[ReviewRecord],
    world_x: int,
    y_start: int,
    world_z: int,
    tile_shape: tuple[int, int, int],
) -> dict:
    tile_x, tile_y, tile_z = tile_shape
    accepted = np.zeros((tile_x, tile_z), dtype=bool)
    hard_negative = np.zeros((tile_x, tile_z), dtype=bool)
    category_mask = np.zeros((tile_x, tile_z), dtype=np.int16)
    review_ids: set[str] = set()
    categories: set[str] = set()

    tile_min = np.array([world_x, y_start, world_z], dtype=np.int64)
    tile_max = tile_min + np.array(tile_shape, dtype=np.int64) - 1

    for record in records:
        rec_min = np.array(record.origin, dtype=np.int64)
        rec_max = rec_min + np.array(record.shape, dtype=np.int64) - 1
        inter_min = np.maximum(tile_min, rec_min)
        inter_max = np.minimum(tile_max, rec_max)
        if np.any(inter_min > inter_max):
            continue

        tile_slices = tuple(slice(int(inter_min[i] - tile_min[i]), int(inter_max[i] - tile_min[i]) + 1) for i in range(3))
        rec_slices = tuple(slice(int(inter_min[i] - rec_min[i]), int(inter_max[i] - rec_min[i]) + 1) for i in range(3))
        submask = record.mask[rec_slices]
        columns = submask.any(axis=1)
        if not columns.any():
            continue

        x_slice, _, z_slice = tile_slices
        if record.status == REVIEW_ACCEPTED:
            accepted[x_slice, z_slice] |= columns
            category_id = CATEGORY_TO_IDX.get(record.category, CATEGORY_TO_IDX.get("unknown_modified", -1)) + 1
            if category_id > 0:
                target = category_mask[x_slice, z_slice]
                target[columns] = category_id
                category_mask[x_slice, z_slice] = target
            categories.add(record.category)
        elif record.status == REVIEW_REJECTED_HARD:
            hard_negative[x_slice, z_slice] |= columns
        review_ids.add(record.id)

    hard_negative &= ~accepted
    loss_mask = accepted | hard_negative
    return {
        "accepted_mask": accepted,
        "hard_negative_mask": hard_negative,
        "loss_mask": loss_mask,
        "category_mask": category_mask,
        "review_ids": sorted(review_ids),
        "categories": sorted(categories),
    }
