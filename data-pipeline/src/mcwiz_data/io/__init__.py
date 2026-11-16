from __future__ import annotations

from pathlib import Path

from mcwiz_data.io.unified import BlockState, Structure
from mcwiz_data.io.litematic_reader import read_litematic
from mcwiz_data.io.sponge_reader import read_sponge_schematic
from mcwiz_data.io.legacy_reader import read_legacy_schematic


def read_schematic(path: str | Path) -> list[Structure]:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".litematic":
        return read_litematic(str(path))
    elif suffix == ".schem":
        return [read_sponge_schematic(str(path))]
    elif suffix == ".schematic":
        return [read_legacy_schematic(str(path))]
    else:
        raise ValueError(f"Unsupported schematic format: {suffix}")
