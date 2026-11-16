from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from mcwiz_data.dataset.augmentation import random_symmetry, random_block_dropout, pad_to_size


CATEGORIES = [
    "residential", "storage", "productive",
    "logistical", "commercial", "decorative", "administrative",
    "infrastructure", "landscape", "excavation", "agriculture",
    "redstone_technical", "industrial", "transport", "event_prop",
    "pixel_art", "mixed_site", "unknown_modified",
]
CATEGORY_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}


class VoxelDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        max_size: tuple[int, int, int] = (64, 64, 64),
        augment: bool = True,
        split_indices: Optional[list[int]] = None,
    ):
        self.data_dir = Path(data_dir)
        self.max_size = max_size
        self.augment = augment

        manifest_path = self.data_dir / "manifest.json"
        with open(manifest_path) as f:
            self.manifest = json.load(f)

        if split_indices is not None:
            self.manifest = [self.manifest[i] for i in split_indices]

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict:
        entry = self.manifest[idx]
        tensor = np.load(self.data_dir / entry["file"])

        tensor = pad_to_size(tensor, self.max_size, air_id=0)

        if self.augment:
            tensor = random_symmetry(tensor)
            tensor = random_block_dropout(tensor, rate=0.03)

        block_tensor = torch.from_numpy(tensor).long()

        label_idx = CATEGORY_TO_IDX.get(entry.get("label", ""), -1)

        return {
            "blocks": block_tensor,
            "label": label_idx,
            "file": entry["file"],
        }
