from __future__ import annotations

import nbtlib
import numpy as np

from mcwiz_data.io.unified import BlockState, Structure


def read_sponge_schematic(path: str) -> Structure:
    nbt_file = nbtlib.load(path)
    root = nbt_file

    if "" in root:
        root = root[""]
    if "Schematic" in root:
        root = root["Schematic"]

    width = int(root.get("Width", 0))
    height = int(root.get("Height", 0))
    length = int(root.get("Length", 0))

    palette_nbt = root.get("Palette", {})
    palette_size = int(root.get("PaletteMax", len(palette_nbt)))

    palette = [BlockState(name="minecraft:air")] * palette_size
    for block_str, idx in palette_nbt.items():
        palette[int(idx)] = BlockState.from_string(str(block_str))

    block_data = root.get("BlockData", [])
    blocks = _decode_varint_blocks(block_data, width, height, length)

    return Structure(
        width=width, height=height, length=length,
        palette=palette, blocks=blocks,
        source_file=path,
    )


def _decode_varint_blocks(
    block_data: list | bytes, width: int, height: int, length: int
) -> np.ndarray:
    total = width * height * length
    blocks = np.zeros(total, dtype=np.int32)

    raw = bytes(int(b) & 0xFF for b in block_data)
    idx = 0
    block_idx = 0

    while idx < len(raw) and block_idx < total:
        value = 0
        shift = 0
        while True:
            b = raw[idx]
            idx += 1
            value |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                break
            shift += 7
        blocks[block_idx] = value
        block_idx += 1

    return blocks.reshape((width, height, length))
