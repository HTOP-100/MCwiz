from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def create_splits(
    data_dir: str | Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[int]]:
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())

    rng = np.random.default_rng(seed)
    indices = np.arange(len(manifest))
    rng.shuffle(indices)

    n = len(indices)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    splits = {
        "train": indices[:train_end].tolist(),
        "val": indices[train_end:val_end].tolist(),
        "test": indices[val_end:].tolist(),
    }

    (data_dir / "splits.json").write_text(json.dumps(splits, indent=2))
    return splits
