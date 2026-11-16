from __future__ import annotations

import numpy as np


def rotate_90(tensor: np.ndarray, k: int = 1) -> np.ndarray:
    return np.rot90(tensor, k=k, axes=(0, 2)).copy()


def flip_x(tensor: np.ndarray) -> np.ndarray:
    return np.flip(tensor, axis=0).copy()


def flip_z(tensor: np.ndarray) -> np.ndarray:
    return np.flip(tensor, axis=2).copy()


def random_block_dropout(tensor: np.ndarray, rate: float = 0.05, air_id: int = 0) -> np.ndarray:
    result = tensor.copy()
    mask = np.random.random(result.shape) < rate
    non_air = result != air_id
    result[mask & non_air] = air_id
    return result


def random_symmetry(tensor: np.ndarray) -> np.ndarray:
    k = np.random.randint(0, 4)
    tensor = rotate_90(tensor, k)
    if np.random.random() > 0.5:
        tensor = flip_x(tensor)
    return tensor


def pad_to_size(tensor: np.ndarray, target: tuple[int, int, int], air_id: int = 0) -> np.ndarray:
    tw, th, tl = target
    w, h, l = tensor.shape
    if w >= tw and h >= th and l >= tl:
        return tensor[:tw, :th, :tl]

    result = np.full((tw, th, tl), air_id, dtype=tensor.dtype)
    ew, eh, el = min(w, tw), min(h, th), min(l, tl)
    result[:ew, :eh, :el] = tensor[:ew, :eh, :el]
    return result
