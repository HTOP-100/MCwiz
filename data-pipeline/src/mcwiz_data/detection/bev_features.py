from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class BEVFeatureConfig:
    """Configuration for bird's-eye-view detector features."""

    smooth_size: int = 15
    entropy_vocab_hint: int = 1024
    world_min_y: int = -64
    world_max_y: int = 320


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
        self._name_cache: dict[int, str] = {}
        self._flag_cache: dict[str, dict[int, bool]] = {}

    @classmethod
    def from_palette(cls, palette: BlockPalette, config: BEVFeatureConfig | None = None) -> "BEVFeatureExtractor":
        return cls(palette.id_to_block, config=config)

    @classmethod
    def from_palette_path(cls, palette_path: str | Path, config: BEVFeatureConfig | None = None) -> "BEVFeatureExtractor":
        return cls.from_palette(BlockPalette.load(palette_path), config=config)

    @property
    def num_features(self) -> int:
        return len(BEV_FEATURE_NAMES)

    def extract(self, blocks: np.ndarray, y_offset: int = 0) -> np.ndarray:
        """Return a `(C, X, Z)` float32 feature tensor.

        Args:
            blocks: `(X, Y, Z)` integer block-id volume.
            y_offset: absolute Y of `blocks[:, 0, :]`.
        """
        if blocks.ndim != 3:
            raise ValueError(f"blocks must be 3D `(X, Y, Z)`, got shape {blocks.shape}")

        blocks = np.asarray(blocks)
        x_size, y_size, z_size = blocks.shape
        solid = self._solid_mask(blocks)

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

        features = [
            top_norm,
            residual,
            gradient,
            solid_fraction,
            cavity_fraction,
            entropy,
            self._fraction(blocks, "crafted"),
            self._fraction(blocks, "functional"),
            self._fraction(blocks, "wood"),
            self._fraction(blocks, "processed_stone"),
            self._fraction(blocks, "glass"),
            self._fraction(blocks, "redstone"),
            self._fraction(blocks, "light"),
            self._fraction(blocks, "fluid"),
            self._fraction(blocks, "vegetation"),
            self._fraction(blocks, "farm"),
        ]
        return np.stack(features, axis=0).astype(np.float32)

    def _solid_mask(self, blocks: np.ndarray) -> np.ndarray:
        flat = blocks.reshape(-1)
        out = np.ones(flat.shape, dtype=bool)
        for block_id in np.unique(flat):
            out[flat == block_id] = self._base_name(int(block_id)) not in AIR_BLOCKS
        return out.reshape(blocks.shape)

    def _fraction(self, blocks: np.ndarray, group: str) -> np.ndarray:
        flat = blocks.reshape(-1)
        mask = np.zeros(flat.shape, dtype=bool)
        for block_id in np.unique(flat):
            if self._is_group(int(block_id), group):
                mask[flat == block_id] = True
        return mask.reshape(blocks.shape).mean(axis=1).astype(np.float32)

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
            cache[block_id] = _matches_group(name, group)
        return cache[block_id]

    def _base_name(self, block_id: int) -> str:
        if block_id not in self._name_cache:
            raw = self.id_to_block.get(block_id, "air" if block_id == 0 else f"unknown_{block_id}")
            name = raw.split("[", 1)[0].removeprefix("minecraft:")
            self._name_cache[block_id] = name
        return self._name_cache[block_id]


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


def _matches_group(name: str, group: str) -> bool:
    if group == "fluid":
        return name in FLUID_BLOCKS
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
    if group == "vegetation":
        return _contains_any(name, VEGETATION_TOKENS)
    if group == "farm":
        return _contains_any(name, FARM_TOKENS)
    if group == "crafted":
        return (
            _contains_any(name, CRAFTED_TOKENS)
            or _matches_group(name, "functional")
            or _matches_group(name, "redstone")
            or _matches_group(name, "light")
        )
    raise ValueError(f"Unknown BEV feature group: {group}")


def _contains_any(name: str, tokens: tuple[str, ...]) -> bool:
    return any(token in name for token in tokens)
