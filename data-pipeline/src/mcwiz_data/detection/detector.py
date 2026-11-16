from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from mcwiz_data.detection.model import TerrainAutoencoder


@dataclass
class StructureProposal:
    """A detected deviation from natural terrain."""
    min_pos: tuple[int, int, int]
    max_pos: tuple[int, int, int]
    volume: int
    mean_anomaly: float
    max_anomaly: float

    @property
    def dimensions(self) -> tuple[int, int, int]:
        return (
            self.max_pos[0] - self.min_pos[0] + 1,
            self.max_pos[1] - self.min_pos[1] + 1,
            self.max_pos[2] - self.min_pos[2] + 1,
        )


class StructureDetector:
    """Detects player-built structures by finding deviations from natural terrain.

    Uses a trained autoencoder to score each voxel's "naturalness",
    then clusters high-anomaly regions into structure proposals.
    """

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path,
        device: str = "auto",
        threshold: float = 3.0,
        min_volume: int = 20,
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.threshold = threshold
        self.min_volume = min_volume

        config = json.loads(Path(config_path).read_text())
        self.model = TerrainAutoencoder(
            vocab_size=config["vocab_size"],
            embed_dim=config["embed_dim"],
            latent_dim=config["latent_dim"],
        )
        self.model.load_state_dict(_load_state_dict(model_path, device))
        self.model.to(device)
        self.model.eval()

    def detect(self, blocks: np.ndarray) -> list[StructureProposal]:
        """Detect structures in a block array.

        Args:
            blocks: (D, H, W) int32 array of global palette block IDs

        Returns:
            List of StructureProposal for each detected deviation cluster
        """
        tensor = torch.from_numpy(blocks).long().unsqueeze(0).to(self.device)
        scores = self.model.anomaly_score(tensor).squeeze(0).cpu().numpy()

        # Threshold to binary mask
        mask = scores > self.threshold

        # Connected component labeling
        labeled, num_features = ndimage.label(mask)

        proposals = []
        for label_id in range(1, num_features + 1):
            component = labeled == label_id
            volume = int(component.sum())

            if volume < self.min_volume:
                continue

            coords = np.argwhere(component)
            min_pos = tuple(coords.min(axis=0).tolist())
            max_pos = tuple(coords.max(axis=0).tolist())

            component_scores = scores[component]
            proposals.append(StructureProposal(
                min_pos=min_pos,
                max_pos=max_pos,
                volume=volume,
                mean_anomaly=float(component_scores.mean()),
                max_anomaly=float(component_scores.max()),
            ))

        proposals.sort(key=lambda p: p.mean_anomaly, reverse=True)
        return proposals


def _load_state_dict(model_path: str | Path, device: str):
    try:
        return torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(model_path, map_location=device)

    def score_region(self, blocks: np.ndarray) -> np.ndarray:
        """Get raw per-voxel anomaly scores without thresholding.

        Useful for visualization and threshold tuning.
        """
        tensor = torch.from_numpy(blocks).long().unsqueeze(0).to(self.device)
        return self.model.anomaly_score(tensor).squeeze(0).cpu().numpy()
