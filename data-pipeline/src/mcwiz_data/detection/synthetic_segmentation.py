from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from mcwiz_data.detection.bev_features import BEVFeatureExtractor, top_solid_y


@dataclass(frozen=True)
class PasteResult:
    volume: np.ndarray
    mask: np.ndarray
    bounds: tuple[int, int, int, int, int, int] | None


class SyntheticBEVSegmentationDataset(Dataset):
    """Synthetic built-area segmentation dataset.

    It pastes labeled structure tensors into clean terrain volumes and returns
    BEV features plus an exact X/Z built-area mask. This is the first training
    loop for the new detector: get recall from cheap synthetic masks, then add
    Hermitcraft hard negatives and corrections later.
    """

    def __init__(
        self,
        terrain_dir: str | Path,
        structure_dir: str | Path,
        palette_path: str | Path | None = None,
        samples_per_epoch: int = 1000,
        tile_shape: tuple[int, int, int] = (64, 64, 64),
        max_structures: int = 3,
        air_id: int = 0,
        seed: int = 42,
    ):
        self.terrain_dir = Path(terrain_dir)
        self.structure_dir = Path(structure_dir)
        self.samples_per_epoch = samples_per_epoch
        self.tile_shape = tile_shape
        self.max_structures = max_structures
        self.air_id = air_id
        self.seed = seed
        self.epoch = 0

        self.terrain_entries = _load_manifest(self.terrain_dir)
        self.structure_entries = _load_manifest(self.structure_dir)
        if not self.terrain_entries:
            raise ValueError(f"No terrain samples found in {self.terrain_dir}")
        if not self.structure_entries:
            raise ValueError(f"No structure samples found in {self.structure_dir}")

        self.extractor = (
            BEVFeatureExtractor.from_palette_path(palette_path)
            if palette_path else BEVFeatureExtractor()
        )

    def __len__(self) -> int:
        return self.samples_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng(self.seed + self.epoch * self.samples_per_epoch + idx)
        terrain, y_offset = self._load_random_terrain(rng)
        terrain, crop_offsets = fit_volume_with_offsets(terrain, self.tile_shape, fill_id=self.air_id, rng=rng)
        y_offset += crop_offsets[1]

        mask = np.zeros((self.tile_shape[0], self.tile_shape[2]), dtype=np.float32)
        volume = terrain.copy()

        count = int(rng.integers(1, self.max_structures + 1))
        for _ in range(count):
            structure = self._load_random_structure(rng)
            structure = random_y_rotation(structure, rng)
            result = paste_structure_on_terrain(volume, structure, air_id=self.air_id, rng=rng)
            volume = result.volume
            mask = np.maximum(mask, result.mask.astype(np.float32))

        features = self.extractor.extract(volume, y_offset=y_offset)
        return {
            "features": torch.from_numpy(features).float(),
            "mask": torch.from_numpy(mask[None, :, :]).float(),
        }

    def _load_random_terrain(self, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        entry = self.terrain_entries[int(rng.integers(len(self.terrain_entries)))]
        return _load_sample_with_y_offset(self.terrain_dir / entry["file"], fallback_y_offset=entry.get("y_offset", 0))

    def _load_random_structure(self, rng: np.random.Generator) -> np.ndarray:
        entry = self.structure_entries[int(rng.integers(len(self.structure_entries)))]
        return _load_sample(self.structure_dir / entry["file"])


def paste_structure_on_terrain(
    terrain: np.ndarray,
    structure: np.ndarray,
    air_id: int = 0,
    rng: np.random.Generator | None = None,
) -> PasteResult:
    """Paste one structure into a terrain volume and return an X/Z mask."""
    rng = rng or np.random.default_rng()
    terrain = np.asarray(terrain).copy()
    structure = np.asarray(structure)
    if terrain.ndim != 3 or structure.ndim != 3:
        raise ValueError("terrain and structure must both be 3D arrays")

    tx, ty, tz = terrain.shape
    sx, sy, sz = structure.shape
    if sx <= 0 or sy <= 0 or sz <= 0:
        return PasteResult(terrain, np.zeros((tx, tz), dtype=bool), None)

    sx = min(sx, tx)
    sy = min(sy, ty)
    sz = min(sz, tz)
    structure = structure[:sx, :sy, :sz]

    x0 = int(rng.integers(0, tx - sx + 1))
    z0 = int(rng.integers(0, tz - sz + 1))
    x1 = x0 + sx
    z1 = z0 + sz

    solid = terrain != air_id
    top = top_solid_y(solid)
    surface = top[x0:x1, z0:z1]
    base_y = int(np.percentile(surface[surface >= 0], 75)) + 1 if np.any(surface >= 0) else 0
    y0 = max(0, min(base_y, ty - sy))
    y1 = y0 + sy

    non_air = structure != air_id
    target = terrain[x0:x1, y0:y1, z0:z1]
    target[non_air] = structure[non_air]
    terrain[x0:x1, y0:y1, z0:z1] = target

    mask = np.zeros((tx, tz), dtype=bool)
    mask[x0:x1, z0:z1] = non_air.any(axis=1)
    return PasteResult(terrain, mask, (x0, y0, z0, x1 - 1, y1 - 1, z1 - 1))


def fit_volume(
    volume: np.ndarray,
    shape: tuple[int, int, int],
    fill_id: int = 0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Random-crop or pad a volume to a fixed shape."""
    return fit_volume_with_offsets(volume, shape, fill_id=fill_id, rng=rng)[0]


def fit_volume_with_offsets(
    volume: np.ndarray,
    shape: tuple[int, int, int],
    fill_id: int = 0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Random-crop or pad a volume and return source crop offsets."""
    rng = rng or np.random.default_rng()
    volume = np.asarray(volume)
    out = np.full(shape, fill_id, dtype=volume.dtype)

    src_slices = []
    dst_slices = []
    offsets = []
    for dim, target in enumerate(shape):
        current = volume.shape[dim]
        if current > target:
            start = int(rng.integers(0, current - target + 1))
            src_slices.append(slice(start, start + target))
            dst_slices.append(slice(0, target))
            offsets.append(start)
        else:
            src_slices.append(slice(0, current))
            dst_slices.append(slice(0, current))
            offsets.append(0)

    out[tuple(dst_slices)] = volume[tuple(src_slices)]
    return out, tuple(offsets)


def random_y_rotation(volume: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Rotate a volume around the Y axis by 0, 90, 180, or 270 degrees."""
    rng = rng or np.random.default_rng()
    turns = int(rng.integers(0, 4))
    return np.rot90(volume, k=turns, axes=(0, 2)).copy()


def _load_manifest(path: Path) -> list[dict]:
    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    files = sorted(list(path.glob("*.npz")) + list(path.glob("*.npy")))
    return [{"file": f.name} for f in files]


def _load_sample(path: Path) -> np.ndarray:
    if path.suffix == ".npz":
        data = np.load(path)
        if "blocks" in data:
            return data["blocks"].astype(np.int32, copy=False)
        first = data.files[0]
        return data[first].astype(np.int32, copy=False)
    return np.load(path).astype(np.int32, copy=False)


def _load_sample_with_y_offset(path: Path, fallback_y_offset: int = 0) -> tuple[np.ndarray, int]:
    if path.suffix == ".npz":
        data = np.load(path)
        if "blocks" in data:
            blocks = data["blocks"].astype(np.int32, copy=False)
        else:
            blocks = data[data.files[0]].astype(np.int32, copy=False)
        y_offset = int(data["y_offset"]) if "y_offset" in data else int(fallback_y_offset)
        return blocks, y_offset
    return np.load(path).astype(np.int32, copy=False), int(fallback_y_offset)
