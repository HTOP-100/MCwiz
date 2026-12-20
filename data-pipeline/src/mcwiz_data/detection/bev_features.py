from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy import ndimage

from mcwiz_data.convert.palette import BlockPalette


BEV_FEATURE_NAMES = [
    "top_height",
    "height_residual",
    "height_gradient",
    "solid_fraction",
    "air_cavity_fraction",
    "column_entropy",
    "crafted_fraction",
    "functional_fraction",
    "wood_fraction",
    "processed_stone_fraction",
    "glass_fraction",
    "redstone_fraction",
    "light_fraction",
    "fluid_fraction",
    "vegetation_fraction",
    "farm_fraction",
]


AIR_BLOCKS = {"air", "cave_air", "void_air"}
FLUID_BLOCKS = {"water", "lava", "bubble_column"}

FUNCTIONAL_TOKENS = (
    "chest", "barrel", "shulker_box", "furnace", "smoker", "blast_furnace",
    "crafting_table", "smithing_table", "loom", "stonecutter", "anvil",
    "grindstone", "brewing_stand", "hopper", "dropper", "dispenser",
    "lectern", "cartography_table", "enchanting_table", "bed",
)
REDSTONE_TOKENS = (
    "redstone", "repeater", "comparator", "observer", "piston",
    "dispenser", "dropper", "hopper", "rail", "target",
)
LIGHT_TOKENS = (
    "torch", "lantern", "glowstone", "sea_lantern", "lamp", "candle",
    "shroomlight", "froglight", "end_rod", "beacon", "campfire",
)
WOOD_TOKENS = ("wood_", "_wood", "planks", "log", "stem", "hyphae", "fence", "trapdoor")
PROCESSED_STONE_TOKENS = (
    "bricks", "brick", "polished", "smooth", "cut_", "chiseled",
    "tiles", "pillar", "quartz", "purpur", "deepslate_tile",
)
GLASS_TOKENS = ("glass", "pane")
VEGETATION_TOKENS = ("leaves", "leaf", "grass", "fern", "flower", "moss", "vine", "roots")
FARM_TOKENS = ("wheat", "carrot", "potato", "beetroot", "melon", "pumpkin", "cocoa", "nether_wart", "farmland")
CRAFTED_TOKENS = (
    "planks", "stairs", "slab", "fence", "wall", "door", "trapdoor",
    "glass", "concrete", "wool", "terracotta", "bricks", "brick",
    "polished", "smooth", "cut_", "chiseled", "tiles", "pillar",
    "quartz", "purpur", "copper", "iron_block", "gold_block",
    "lantern", "torch", "lamp", "candle", "chain", "carpet",
    "pane", "button", "pressure_plate",
)

# Feature version 1 matched the tokens above as plain substrings, which put natural blocks into the
# build channels: `bed` matched `bedrock`, `copper` and `redstone` their ores, `smooth` the
# `smooth_basalt` of geodes, `carpet` the `moss_carpet` of lush caves, `stem` the stems of melons
# and huge mushrooms, `wall` the coral wall fans. Version 2 keeps the tokens and takes these blocks
# out of every build group. Vegetation, farm, and fluid groups are the same in both versions.
LEGACY_FEATURE_VERSION = 1
CURRENT_FEATURE_VERSION = 2
# Version 3 is version 2 plus channels that say what a column is made of: one per material of
# `KIND_MATERIALS`, one for every other block that is not air, and one per shape of `KIND_SHAPES`.
# The sixteen channels of version 2 put a torch and a lantern into one channel and a fence and a
# tree trunk into another; measured column by column on PepeLand 9, materials and shapes tell a
# positive column from a negative one clearly better than the sixteen do. It is
# not the default yet: only `build-proposal-bev-pairs --feature-version 3` writes it.
KIND_FEATURE_VERSION = 3
FEATURE_VERSIONS = (LEGACY_FEATURE_VERSION, CURRENT_FEATURE_VERSION, KIND_FEATURE_VERSION)
BUILD_GROUPS = ("functional", "redstone", "light", "wood", "processed_stone", "glass", "crafted")
# The groups behind BEV_FEATURE_NAMES[6:], in that order.
FRACTION_GROUPS = (
    "crafted", "functional", "wood", "processed_stone", "glass", "redstone", "light", "fluid", "vegetation", "farm",
)
KIND_OTHER = "other"
# The materials of `block_material_and_shape` that say most about whether a column of PepeLand 9
# is labelled built, most telling first: by the mutual information between "the column holds it"
# and the label, over 245785 columns of 56 training regions. Some speak for a build (wool,
# concrete, glass), some against (deepslate, bedrock, gravel). The order is the order of the
# channels and a model trained on version 3 depends on it, so change the tuple only together with
# the version number.
KIND_MATERIALS: tuple[str, ...] = (
    "deepslate", "stained_glass", "wood_planks", "wool", "concrete", "polished_andesite", "cobblestone",
    "bedrock", "cobbled_deepslate", "wood_wood", "gravel", "tuff", "stone_bricks", "polished_diorite",
    "glass", "deepslate_bricks", "smooth_stone", "blackstone", "terracotta", "basalt",
    "concrete_powder", "polished_deepslate", "moss_block", "calcite", "smooth_basalt", "azalea_leaves",
    "granite", "wood_log", "warped_wart_block", "mossy_cobblestone", "water", "polished_blackstone",
    "obsidian", "wood_leaves", "polished_blackstone_bricks", "carpet", "wood_hyphae", "diorite",
    "lantern", "beehive", "deepslate_tiles", "sculk", "smooth_sandstone", "amethyst_block",
    "flowering_azalea_leaves", "tuff_bricks", "cut_sandstone", "packed_mud", "sandstone", "rooted_dirt",
    "polished_granite", "iron_bars", "chest", "stone", "dead_horn_coral_block", "iron",
    "waxed_cut_copper", "deepslate_diamond_ore", "dirt", "waxed_exposed_cut_copper", "barrel", "clay",
    "deepslate_redstone_ore", "wood_stem",
)
# What a block is shaped like, whatever it is made of: `stone_brick_stairs` counts for the material
# `stone_bricks` and for the shape `stairs`. A shape is a build in any material, also in one that
# has no channel of its own.
KIND_SHAPES = ("button", "door", "fence", "pane", "pressure_plate", "sign", "slab", "stairs", "trapdoor", "wall")
_SHAPE_SUFFIXES = (
    ("wall_hanging_sign", "sign"), ("hanging_sign", "sign"), ("wall_sign", "sign"), ("sign", "sign"),
    ("pressure_plate", "pressure_plate"), ("fence_gate", "fence"), ("trapdoor", "trapdoor"),
    ("stairs", "stairs"), ("slab", "slab"), ("wall", "wall"), ("fence", "fence"), ("door", "door"),
    ("button", "button"), ("pane", "pane"),
)
NATURAL_LOOKALIKE_BLOCKS = {
    "bedrock", "smooth_basalt", "moss_carpet", "pale_moss_carpet",
    "raw_copper_block", "raw_iron_block", "raw_gold_block",
    "mushroom_stem", "melon_stem", "pumpkin_stem", "attached_melon_stem", "attached_pumpkin_stem",
    "big_dripleaf_stem", "torchflower", "torchflower_crop",
}
NATURAL_LOOKALIKE_TOKENS = ("coral",)


WOOD_SPECIES = (
    "dark_oak", "pale_oak", "oak", "spruce", "birch", "jungle", "acacia", "mangrove", "cherry", "bamboo",
    "crimson", "warped", "poplar",
)
# Trees whose leaves come in several colours since 26.3: `red_poplar_leaves` are a poplar's leaves.
COLOURED_LEAF_SPECIES = ("poplar",)
DYE_COLORS = (
    "light_blue", "light_gray", "white", "orange", "magenta", "yellow", "lime", "pink", "gray", "cyan",
    "purple", "blue", "brown", "green", "red", "black",
)
# Blocks that come in the sixteen dye colours. Only these lose their colour: `red_sand` is no `sand`.
DYED_BLOCKS = {
    "stained_glass", "stained_glass_pane", "concrete", "concrete_powder", "wool", "carpet", "terracotta",
    "glazed_terracotta", "bed", "banner", "wall_banner", "candle", "candle_cake", "shulker_box",
    # 26.3
    "wool_stairs", "wool_slab", "concrete_stairs", "concrete_slab",
}
# What a wood comes as. Only these lose the name of the wood: `warped_wart_block` is no wood.
WOOD_FORMS = {
    "planks", "log", "wood", "stem", "hyphae", "leaves", "sapling", "stairs", "slab", "fence", "fence_gate",
    "door", "trapdoor", "sign", "wall_sign", "hanging_sign", "wall_hanging_sign", "button", "pressure_plate",
    "block", "mosaic", "mosaic_slab", "mosaic_stairs",
    # 1.21.9
    "shelf",
}


def uncoloured_leaves(base: str) -> str:
    """`red_poplar_leaves` as `poplar_leaves`; any other name as it is.

    The game has one leaf block per colour of such a tree, and every one of them
    is the foliage of the same wood.
    """
    if not base.endswith("_leaves"):
        return base
    for species in COLOURED_LEAF_SPECIES:
        suffix = f"_{species}_leaves"
        if base.endswith(suffix) and base[: -len(suffix)] in DYE_COLORS:
            return f"{species}_leaves"
    return base


def block_kind(name: str) -> str:
    """What a block is, whatever its state, its wood, and its dye.

    `minecraft:spruce_trapdoor[half=top]` and `dark_oak_trapdoor` are both
    `wood_trapdoor`, as the palette already calls every kind of planks
    `wood_planks`; `red_concrete` and `lime_concrete` are both `concrete`.
    """
    base = uncoloured_leaves(name.split("[", 1)[0].removeprefix("minecraft:").removeprefix("stripped_"))
    for species in WOOD_SPECIES:
        if base.startswith(species + "_") and base[len(species) + 1:] in WOOD_FORMS:
            return "wood_" + base[len(species) + 1:]
    for color in DYE_COLORS:
        if base.startswith(color + "_") and base[len(color) + 1:] in DYED_BLOCKS:
            return base[len(color) + 1:]
    return base


def block_material_and_shape(name: str) -> tuple[str, str | None]:
    """The material a block is made of and, for a shaped block, its shape out of `KIND_SHAPES`.

    `stone_brick_stairs` is `("stone_bricks", "stairs")`, `oak_fence_gate` is
    `("wood_planks", "fence")`, `glass_pane` is `("glass", "pane")`, and
    `cobblestone` is `("cobblestone", None)`.
    """
    kind = block_kind(name)
    for suffix, shape in _SHAPE_SUFFIXES:
        if kind.endswith("_" + suffix):
            material = kind[: -len(suffix) - 1]
            if material == "wood":
                material = "wood_planks"
            elif material.endswith(("_brick", "_tile")):
                material += "s"
            return material, shape
    return kind, None


@dataclass(frozen=True)
class BEVFeatureConfig:
    """Configuration for bird's-eye-view detector features."""

    smooth_size: int = 15
    entropy_vocab_hint: int = 1024
    world_min_y: int = -64
    world_max_y: int = 320
    # Which block-group rules to use. A model must be served with the version it was trained on.
    feature_version: int = CURRENT_FEATURE_VERSION


class BEVFeatureExtractor:
    """Build bird's-eye-view feature tensors from voxel volumes.

    The detector-v2 idea is to segment built environment in X/Z space. These
    features intentionally describe column organization instead of asking
    whether a block is individually natural.
    """

    def __init__(
        self,
        id_to_block: Mapping[int, str] | None = None,
        config: BEVFeatureConfig | None = None,
    ):
        self.id_to_block = dict(id_to_block or {})
        self.config = config or BEVFeatureConfig()
        if self.config.feature_version not in FEATURE_VERSIONS:
            raise ValueError(
                f"Unknown BEV feature_version: {self.config.feature_version!r}. Expected one of {FEATURE_VERSIONS}"
            )
        self._name_cache: dict[int, str] = {}
        self._flag_cache: dict[str, dict[int, bool]] = {}
        self._tables: _BlockTables | None = None

    @classmethod
    def from_palette(cls, palette: BlockPalette, config: BEVFeatureConfig | None = None) -> "BEVFeatureExtractor":
        return cls(palette.id_to_block, config=config)

    @classmethod
    def from_palette_path(cls, palette_path: str | Path, config: BEVFeatureConfig | None = None) -> "BEVFeatureExtractor":
        return cls.from_palette(BlockPalette.load(palette_path), config=config)

    @property
    def num_features(self) -> int:
        return len(feature_names_for_version(self.config.feature_version))

    def extract(self, blocks: np.ndarray, y_offset: int = 0) -> np.ndarray:
        """Return a `(C, X, Z)` float32 feature tensor.

        Args:
            blocks: `(X, Y, Z)` integer block-id volume.
            y_offset: absolute Y of `blocks[:, 0, :]`.

        `C` is `num_features`: the sixteen channels of `BEV_FEATURE_NAMES`, and
        from version 3 on the channels of the block kinds after them.
        """
        base, kind_counts = self.extract_parts(blocks, y_offset=y_offset)
        if kind_counts is None:
            return base
        return np.concatenate([base, kind_channels(kind_counts, blocks.shape[1])], axis=0)

    def extract_parts(self, blocks: np.ndarray, y_offset: int = 0) -> tuple[np.ndarray, np.ndarray | None]:
        """The sixteen channels as float32, and per block kind the number of blocks in each column.

        The counts are `(kind_plane_count(), X, Z)` uint8: a plane per material
        of `KIND_MATERIALS`, one for every other block that is not air, and a
        plane per shape of `KIND_SHAPES`; `None` before version 3. A dataset
        keeps the counts as they are, one byte each, and `kind_channels` turns
        them into the channels a model reads.
        """
        if blocks.ndim != 3:
            raise ValueError(f"blocks must be 3D `(X, Y, Z)`, got shape {blocks.shape}")

        blocks = np.asarray(blocks)
        x_size, y_size, z_size = blocks.shape
        tables = self._tables_for(blocks)
        solid = tables.solid[blocks]

        top_y = top_solid_y(solid)
        has_solid = top_y >= 0
        top_norm = np.zeros((x_size, z_size), dtype=np.float32)
        world_span = max(self.config.world_max_y - self.config.world_min_y, 1)
        top_abs_y = top_y + y_offset
        top_norm[has_solid] = np.clip(
            (top_abs_y[has_solid] - self.config.world_min_y) / world_span,
            0.0,
            1.0,
        )

        local_top = np.maximum(top_y, 0).astype(np.float32)
        smooth = ndimage.uniform_filter(local_top, size=self.config.smooth_size, mode="nearest")
        residual = np.zeros_like(local_top, dtype=np.float32)
        residual[has_solid] = (local_top[has_solid] - smooth[has_solid]) / max(y_size, 1)

        gx = ndimage.sobel(local_top, axis=0, mode="nearest")
        gz = ndimage.sobel(local_top, axis=1, mode="nearest")
        gradient = np.sqrt(gx * gx + gz * gz).astype(np.float32) / max(y_size * 8.0, 1.0)

        solid_fraction = solid.mean(axis=1).astype(np.float32)

        y_indices = np.arange(y_size, dtype=np.int32).reshape(1, y_size, 1)
        under_surface = y_indices <= top_y[:, None, :]
        air_under_surface = (~solid) & under_surface
        column_depth = np.maximum(top_y + 1, 1).astype(np.float32)
        cavity_fraction = air_under_surface.sum(axis=1).astype(np.float32) / column_depth
        cavity_fraction[~has_solid] = 0.0

        entropy = self._column_entropy(blocks)

        # One count per column and block class instead of one pass over the tile per group: the
        # classes are the distinct combinations of groups and kind among the blocks of the palette.
        classes = tables.block_class[blocks]
        column = (np.arange(x_size, dtype=np.int64)[:, None] * z_size + np.arange(z_size, dtype=np.int64)[None, :])
        counts = np.bincount(
            (column[:, None, :] * tables.classes + classes).reshape(-1),
            minlength=x_size * z_size * tables.classes,
        ).reshape(x_size, z_size, tables.classes).astype(np.float64)
        # Whole numbers far below 2**53, so the float products are exact and BLAS can do them.
        fractions = ((counts @ tables.class_groups) / float(y_size)).astype(np.float32)

        features = [top_norm, residual, gradient, solid_fraction, cavity_fraction, entropy]
        features.extend(fractions[:, :, index] for index in range(len(FRACTION_GROUPS)))
        base = np.stack(features, axis=0).astype(np.float32)
        if self.config.feature_version < KIND_FEATURE_VERSION:
            return base, None
        kind_counts = np.minimum(counts @ tables.class_kinds, 255).astype(np.uint8)
        return base, np.ascontiguousarray(kind_counts.transpose(2, 0, 1))

    def _tables_for(self, blocks: np.ndarray) -> "_BlockTables":
        """Lookup tables by block id, built once and again when a tile holds an id beyond them.

        The extractor keeps its own copy of the palette, as it always did: a
        block the palette learns after the extractor was made stays unknown
        to it, which is why callers build the extractor after loading a region.
        """
        top_id = int(blocks.max()) if blocks.size else 0
        tables = self._tables
        if tables is None or top_id >= tables.solid.size:
            size = max(top_id, max(self.id_to_block, default=0)) + 1
            tables = self._tables = self._build_tables(size)
        return tables

    def _build_tables(self, size: int) -> "_BlockTables":
        material_index = {material: index for index, material in enumerate(KIND_MATERIALS)}
        shape_index = {shape: len(KIND_MATERIALS) + 1 + index for index, shape in enumerate(KIND_SHAPES)}
        with_kinds = self.config.feature_version >= KIND_FEATURE_VERSION
        solid = np.ones(size, dtype=bool)
        block_class = np.zeros(size, dtype=np.int64)
        class_of: dict[tuple, int] = {}
        for block_id in range(size):
            name = self._base_name(block_id)
            is_air = name in AIR_BLOCKS
            solid[block_id] = not is_air
            groups = tuple(self._is_group(block_id, group) for group in FRACTION_GROUPS)
            planes: tuple[int, ...] = ()
            if with_kinds and not is_air:
                material, shape = block_material_and_shape(str(self.id_to_block.get(block_id, name)))
                planes = (material_index.get(material, len(KIND_MATERIALS)),)
                if shape is not None:
                    planes += (shape_index[shape],)
            block_class[block_id] = class_of.setdefault((groups, planes), len(class_of))
        class_groups = np.zeros((len(class_of), len(FRACTION_GROUPS)), dtype=np.float64)
        class_kinds = np.zeros((len(class_of), kind_plane_count()), dtype=np.float64)
        for (groups, planes), index in class_of.items():
            class_groups[index] = groups
            class_kinds[index, list(planes)] = 1
        return _BlockTables(
            solid=solid, block_class=block_class, classes=len(class_of), class_groups=class_groups,
            class_kinds=class_kinds,
        )

    def _column_entropy(self, blocks: np.ndarray) -> np.ndarray:
        y_size = blocks.shape[1]
        if y_size <= 1:
            return np.zeros((blocks.shape[0], blocks.shape[2]), dtype=np.float32)

        # Fast entropy proxy: human structures tend to create many vertical
        # material transitions, while natural columns are usually layered.
        changes = blocks[:, 1:, :] != blocks[:, :-1, :]
        return changes.mean(axis=1).astype(np.float32)

    def _is_group(self, block_id: int, group: str) -> bool:
        cache = self._flag_cache.setdefault(group, {})
        if block_id not in cache:
            name = self._base_name(block_id)
            cache[block_id] = _matches_group(name, group, self.config.feature_version)
        return cache[block_id]

    def _base_name(self, block_id: int) -> str:
        if block_id not in self._name_cache:
            raw = self.id_to_block.get(block_id, "air" if block_id == 0 else f"unknown_{block_id}")
            name = raw.split("[", 1)[0].removeprefix("minecraft:")
            self._name_cache[block_id] = name
        return self._name_cache[block_id]


@dataclass(frozen=True)
class _BlockTables:
    """What `BEVFeatureExtractor` needs to know about each block id, as arrays indexed by the id."""

    solid: np.ndarray           # bool: not air
    block_class: np.ndarray     # index of the block's combination of groups and kind
    classes: int
    class_groups: np.ndarray    # (classes, len(FRACTION_GROUPS)) 0/1
    class_kinds: np.ndarray     # (classes, kind_plane_count()) 0/1, all zero for air


def feature_names_for_version(feature_version: int) -> list[str]:
    """Channel names of `BEVFeatureExtractor.extract` for one feature version."""
    names = list(BEV_FEATURE_NAMES)
    if feature_version >= KIND_FEATURE_VERSION:
        names += [f"material:{material}" for material in KIND_MATERIALS] + [f"material:{KIND_OTHER}"]
        names += [f"shape:{shape}" for shape in KIND_SHAPES]
    return names


def kind_plane_count() -> int:
    """Planes of counts in version 3: the materials, every other block, and the shapes."""
    return len(KIND_MATERIALS) + 1 + len(KIND_SHAPES)


def kind_channels(kind_counts: np.ndarray, window_height: int) -> np.ndarray:
    """Counts of blocks per kind and column, as the float32 channels a model reads.

    `log1p(count) / log1p(window_height)`: 0 for none and 1 for a column made
    of the kind, with the first few blocks counting most. One lantern in a
    64-block window is 0.17, not the 0.016 of a plain fraction, so a channel
    says clearly whether the kind is there at all.
    """
    if kind_counts.dtype == np.uint8:
        # A stored count is one byte, so 256 values cover it: looking them up
        # takes 0.9 ms per tile, the logarithm of every column 3.8 ms.
        return _kind_channel_table(int(window_height))[kind_counts]
    return (np.log1p(kind_counts.astype(np.float32)) / np.log1p(float(window_height))).astype(np.float32)


@lru_cache(maxsize=8)
def _kind_channel_table(window_height: int) -> np.ndarray:
    table = (np.log1p(np.arange(256, dtype=np.float32)) / np.log1p(float(window_height))).astype(np.float32)
    table.setflags(write=False)
    return table


def top_solid_y(solid_mask: np.ndarray) -> np.ndarray:
    """Return highest solid Y per X/Z column, or -1 if the column is empty."""
    if solid_mask.ndim != 3:
        raise ValueError(f"solid_mask must be 3D, got {solid_mask.shape}")
    y_size = solid_mask.shape[1]
    has_solid = solid_mask.any(axis=1)
    reverse_first = solid_mask[:, ::-1, :].argmax(axis=1)
    top = y_size - 1 - reverse_first
    top = top.astype(np.int32)
    top[~has_solid] = -1
    return top


def feature_version_of(config: Mapping | None) -> int:
    """Feature version a dataset or model config was written with.

    Configs written before versions existed have no `feature_version` key; they
    used the substring rules of version 1.
    """
    return int((config or {}).get("feature_version", LEGACY_FEATURE_VERSION))


def feature_config_for(config: Mapping | None) -> BEVFeatureConfig:
    """Extractor settings that reproduce the features a dataset or model config was built with."""
    return BEVFeatureConfig(feature_version=feature_version_of(config))


def is_natural_lookalike(name: str) -> bool:
    """True for a natural block whose name happens to contain a build token."""
    return (
        name in NATURAL_LOOKALIKE_BLOCKS
        or name.endswith("_ore")
        or any(token in name for token in NATURAL_LOOKALIKE_TOKENS)
    )


def _matches_group(name: str, group: str, feature_version: int = CURRENT_FEATURE_VERSION) -> bool:
    if group == "fluid":
        return name in FLUID_BLOCKS
    if group == "vegetation":
        return _contains_any(name, VEGETATION_TOKENS)
    if group == "farm":
        return _contains_any(name, FARM_TOKENS)
    if group not in BUILD_GROUPS:
        raise ValueError(f"Unknown BEV feature group: {group}")
    if feature_version != LEGACY_FEATURE_VERSION and is_natural_lookalike(name):
        return False
    if group == "functional":
        return _contains_any(name, FUNCTIONAL_TOKENS)
    if group == "redstone":
        return _contains_any(name, REDSTONE_TOKENS)
    if group == "light":
        return _contains_any(name, LIGHT_TOKENS)
    if group == "wood":
        return _contains_any(name, WOOD_TOKENS)
    if group == "processed_stone":
        return _contains_any(name, PROCESSED_STONE_TOKENS)
    if group == "glass":
        return _contains_any(name, GLASS_TOKENS)
    return (
        _contains_any(name, CRAFTED_TOKENS)
        or _contains_any(name, FUNCTIONAL_TOKENS)
        or _contains_any(name, REDSTONE_TOKENS)
        or _contains_any(name, LIGHT_TOKENS)
    )


def _contains_any(name: str, tokens: tuple[str, ...]) -> bool:
    return any(token in name for token in tokens)
