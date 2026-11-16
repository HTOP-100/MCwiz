from __future__ import annotations

import nbtlib
import numpy as np

from mcwiz_data.io.unified import BlockState, Structure


def read_litematic(path: str) -> list[Structure]:
    nbt_file = nbtlib.load(path)
    root = nbt_file

    if "" in root:
        root = root[""]

    regions = root.get("Regions") or root.get("regions", {})
    structures = []

    for region_name, region in regions.items():
        palette_nbt = region.get("BlockStatePalette", [])
        palette = []
        for entry in palette_nbt:
            name = str(entry.get("Name", "minecraft:air"))
            properties = {}
            if "Properties" in entry:
                for k, v in entry["Properties"].items():
                    properties[k] = str(v)
            palette.append(BlockState(name=name, properties=properties))

        size = region.get("Size", {})
        width = abs(int(size.get("x", 0)))
        height = abs(int(size.get("y", 0)))
        length = abs(int(size.get("z", 0)))

        if width == 0 or height == 0 or length == 0:
            continue

        block_states = region.get("BlockStates", [])
        blocks = _unpack_litematic_blocks(
            block_states, palette_size=len(palette),
            width=width, height=height, length=length
        )

        structures.append(Structure(
            width=width, height=height, length=length,
            palette=palette, blocks=blocks,
            source_file=path,
            metadata={"region_name": region_name},
        ))

    return structures


def _unpack_litematic_blocks(
    block_states: list, palette_size: int,
    width: int, height: int, length: int
) -> np.ndarray:
    total_blocks = width * height * length
    bits_per_block = max(2, (palette_size - 1).bit_length())
    mask = (1 << bits_per_block) - 1

    longs = [int(v) for v in block_states]
    # Convert signed int64 to unsigned
    unsigned = [(v + (1 << 64) if v < 0 else v) for v in longs]

    blocks = np.zeros(total_blocks, dtype=np.int32)
    for i in range(total_blocks):
        bit_pos = i * bits_per_block
        long_idx = bit_pos // 64
        bit_idx = bit_pos % 64

        if long_idx >= len(unsigned):
            break

        value = (unsigned[long_idx] >> bit_idx) & mask

        if bit_idx + bits_per_block > 64 and long_idx + 1 < len(unsigned):
            overflow_bits = bits_per_block - (64 - bit_idx)
            value |= (unsigned[long_idx + 1] & ((1 << overflow_bits) - 1)) << (64 - bit_idx)

        blocks[i] = value

    return blocks.reshape((width, height, length))
