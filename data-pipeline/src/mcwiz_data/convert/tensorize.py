from __future__ import annotations

from pathlib import Path
import numpy as np

from mcwiz_data.io.unified import Structure
from mcwiz_data.convert.palette import BlockPalette


def tensorize(structure: Structure, palette: BlockPalette) -> np.ndarray:
    w, h, l = structure.shape
    tensor = np.zeros((w, h, l), dtype=np.int32)

    for local_idx, block_state in enumerate(structure.palette):
        global_idx = palette.get_or_add(block_state)
        mask = structure.blocks == local_idx
        tensor[mask] = global_idx

    return tensor


def save_tensor(tensor: np.ndarray, path: str | Path) -> None:
    np.save(str(path), tensor)


def load_tensor(path: str | Path) -> np.ndarray:
    return np.load(str(path))
