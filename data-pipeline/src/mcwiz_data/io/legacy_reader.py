from __future__ import annotations

import nbtlib
import numpy as np

from mcwiz_data.io.unified import BlockState, Structure

LEGACY_BLOCK_NAMES = {
    0: "minecraft:air", 1: "minecraft:stone", 2: "minecraft:grass_block",
    3: "minecraft:dirt", 4: "minecraft:cobblestone", 5: "minecraft:oak_planks",
    6: "minecraft:oak_sapling", 7: "minecraft:bedrock", 8: "minecraft:water",
    9: "minecraft:water", 10: "minecraft:lava", 11: "minecraft:lava",
    12: "minecraft:sand", 13: "minecraft:gravel", 14: "minecraft:gold_ore",
    15: "minecraft:iron_ore", 16: "minecraft:coal_ore", 17: "minecraft:oak_log",
    18: "minecraft:oak_leaves", 19: "minecraft:sponge", 20: "minecraft:glass",
    24: "minecraft:sandstone", 35: "minecraft:white_wool",
    43: "minecraft:smooth_stone_slab", 44: "minecraft:stone_slab",
    45: "minecraft:bricks", 46: "minecraft:tnt", 47: "minecraft:bookshelf",
    48: "minecraft:mossy_cobblestone", 49: "minecraft:obsidian",
    50: "minecraft:torch", 53: "minecraft:oak_stairs",
    54: "minecraft:chest", 56: "minecraft:diamond_ore",
    57: "minecraft:diamond_block", 58: "minecraft:crafting_table",
    61: "minecraft:furnace", 65: "minecraft:ladder",
    67: "minecraft:cobblestone_stairs", 79: "minecraft:ice",
    80: "minecraft:snow_block", 85: "minecraft:oak_fence",
    89: "minecraft:glowstone", 98: "minecraft:stone_bricks",
    112: "minecraft:nether_bricks", 121: "minecraft:end_stone",
    152: "minecraft:redstone_block", 155: "minecraft:quartz_block",
}


def read_legacy_schematic(path: str) -> Structure:
    nbt_file = nbtlib.load(path)
    root = nbt_file

    if "" in root:
        root = root[""]
    if "Schematic" in root:
        root = root["Schematic"]

    width = int(root.get("Width", 0))
    height = int(root.get("Height", 0))
    length = int(root.get("Length", 0))

    block_ids = np.array([int(b) & 0xFF for b in root.get("Blocks", [])], dtype=np.int32)

    unique_ids = set(block_ids.tolist())
    id_to_palette_idx: dict[int, int] = {}
    palette: list[BlockState] = []

    for block_id in sorted(unique_ids):
        name = LEGACY_BLOCK_NAMES.get(block_id, f"minecraft:unknown_{block_id}")
        id_to_palette_idx[block_id] = len(palette)
        palette.append(BlockState(name=name))

    blocks = np.vectorize(id_to_palette_idx.get)(block_ids).astype(np.int32)
    # Legacy format uses YZX ordering
    blocks = blocks.reshape((height, length, width))
    blocks = blocks.transpose((2, 0, 1))  # → (width, height, length)

    return Structure(
        width=width, height=height, length=length,
        palette=palette, blocks=blocks,
        source_file=path,
    )
