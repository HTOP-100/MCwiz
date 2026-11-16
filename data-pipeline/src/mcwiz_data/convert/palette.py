from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass, field

from mcwiz_data.io.unified import BlockState


IGNORED_PROPERTIES = {"waterlogged", "powered", "lit", "open", "in_wall", "snowy"}

MATERIAL_GROUPS = {
    "oak_planks": "wood_planks", "spruce_planks": "wood_planks",
    "birch_planks": "wood_planks", "jungle_planks": "wood_planks",
    "acacia_planks": "wood_planks", "dark_oak_planks": "wood_planks",
    "mangrove_planks": "wood_planks", "cherry_planks": "wood_planks",
    "bamboo_planks": "wood_planks", "crimson_planks": "wood_planks",
    "warped_planks": "wood_planks",
    "oak_log": "wood_log", "spruce_log": "wood_log",
    "birch_log": "wood_log", "jungle_log": "wood_log",
    "acacia_log": "wood_log", "dark_oak_log": "wood_log",
    "mangrove_log": "wood_log", "cherry_log": "wood_log",
    "oak_stairs": "wood_stairs", "spruce_stairs": "wood_stairs",
    "birch_stairs": "wood_stairs", "jungle_stairs": "wood_stairs",
    "acacia_stairs": "wood_stairs", "dark_oak_stairs": "wood_stairs",
    "oak_slab": "wood_slab", "spruce_slab": "wood_slab",
    "birch_slab": "wood_slab", "jungle_slab": "wood_slab",
    "acacia_slab": "wood_slab", "dark_oak_slab": "wood_slab",
    "oak_fence": "wood_fence", "spruce_fence": "wood_fence",
    "birch_fence": "wood_fence", "jungle_fence": "wood_fence",
    "white_wool": "wool", "orange_wool": "wool", "magenta_wool": "wool",
    "light_blue_wool": "wool", "yellow_wool": "wool", "lime_wool": "wool",
    "pink_wool": "wool", "gray_wool": "wool", "cyan_wool": "wool",
    "purple_wool": "wool", "blue_wool": "wool", "brown_wool": "wool",
    "green_wool": "wool", "red_wool": "wool", "black_wool": "wool",
    "white_concrete": "concrete", "orange_concrete": "concrete",
    "magenta_concrete": "concrete", "light_blue_concrete": "concrete",
    "white_stained_glass": "stained_glass",
    "orange_stained_glass": "stained_glass",
}


@dataclass
class BlockPalette:
    block_to_id: dict[str, int] = field(default_factory=dict)
    id_to_block: dict[int, str] = field(default_factory=dict)
    group_variants: bool = True

    def get_or_add(self, block_state: BlockState) -> int:
        key = self._normalize(block_state)
        if key not in self.block_to_id:
            idx = len(self.block_to_id)
            self.block_to_id[key] = idx
            self.id_to_block[idx] = key
        return self.block_to_id[key]

    def _normalize(self, block_state: BlockState) -> str:
        base = block_state.base_name()

        if self.group_variants and base in MATERIAL_GROUPS:
            base = MATERIAL_GROUPS[base]

        props = {
            k: v for k, v in block_state.properties.items()
            if k not in IGNORED_PROPERTIES
        }

        if props:
            props_str = ",".join(f"{k}={v}" for k, v in sorted(props.items()))
            return f"{base}[{props_str}]"
        return base

    def __len__(self) -> int:
        return len(self.block_to_id)

    def save(self, path: str | Path) -> None:
        data = {
            "block_to_id": self.block_to_id,
            "group_variants": self.group_variants,
        }
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> BlockPalette:
        data = json.loads(Path(path).read_text())
        palette = cls(group_variants=data.get("group_variants", True))
        palette.block_to_id = data["block_to_id"]
        palette.id_to_block = {int(v): k for k, v in palette.block_to_id.items()}
        return palette
