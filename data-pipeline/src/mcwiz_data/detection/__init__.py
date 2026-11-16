from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Iterator

import numpy as np

from mcwiz_data.io.unified import BlockState, Structure


SECTION_HEIGHT = 16
CHUNKS_PER_REGION = 32


def iter_region_chunks(region_path: str | Path) -> Iterator[dict]:
    """Iterate over all chunks in a .mca region file, yielding raw NBT chunk data."""
    import nbtlib
    from io import BytesIO

    region_path = Path(region_path)
    data = region_path.read_bytes()

    for cx in range(CHUNKS_PER_REGION):
        for cz in range(CHUNKS_PER_REGION):
            header_offset = 4 * (cx + cz * CHUNKS_PER_REGION)
            raw = struct.unpack_from(">I", data, header_offset)[0]
            if raw == 0:
                continue

            sector_offset = (raw >> 8) * 4096
            sector_count = (raw & 0xFF)

            if sector_offset + 4 > len(data):
                continue

            length = struct.unpack_from(">I", data, sector_offset)[0]
            compression = data[sector_offset + 4]

            chunk_data = data[sector_offset + 5: sector_offset + 4 + length]

            if compression == 2:  # zlib
                try:
                    decompressed = zlib.decompress(chunk_data)
                except zlib.error:
                    continue
            else:
                continue

            try:
                nbt = nbtlib.File.parse(BytesIO(decompressed))
                yield {"cx": cx, "cz": cz, "nbt": nbt}
            except Exception:
                continue
