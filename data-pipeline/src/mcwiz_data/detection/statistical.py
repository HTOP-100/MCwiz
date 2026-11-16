from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class BiomeBaselineModel:
    """Mixture-of-biome-experts statistical anomaly detector.

    Each biome has its own expected block frequency distribution per Y-band.
    Anomaly = divergence from the biome-specific baseline.

    This catches large-scale anomalies that the local neural model misses:
    - World-edit operations (wrong blocks for the biome)
    - Spammed structures (abnormal frequency spikes)
    - Biome-inappropriate blocks (snow in desert)
    """

    def __init__(self, y_band_size: int = 16, num_y_bands: int = 24):
        self.y_band_size = y_band_size
        self.num_y_bands = num_y_bands
        # baselines[biome_id][y_band] = np.array of shape (vocab_size,)
        # representing P(block | biome, y_band)
        self.baselines: dict[int, dict[int, np.ndarray]] = {}
        self.vocab_size: int = 0
        self.sample_counts: dict[int, dict[int, int]] = {}

    def train(self, data_dir: str | Path) -> None:
        """Build per-biome per-Y-band block frequency baselines from training data."""
        data_dir = Path(data_dir)
        manifest = json.loads((data_dir / "manifest.json").read_text())
        palette = json.loads((data_dir / "palette.json").read_text())
        self.vocab_size = max(palette["block_to_id"].values()) + 1

        print(f"Building biome baselines from {len(manifest)} samples...")

        # Accumulate block counts per biome per Y-band
        counts: dict[int, dict[int, np.ndarray]] = {}
        sample_counts: dict[int, dict[int, int]] = {}

        for i, entry in enumerate(manifest):
            fname = entry["file"]
            biome_id = entry.get("biome_id", 0)
            y_offset = entry.get("y_offset", 0)

            if fname.endswith(".npz"):
                data = np.load(data_dir / fname)
                blocks = data["blocks"]
            else:
                blocks = np.load(data_dir / fname)

            if biome_id not in counts:
                counts[biome_id] = {}
                sample_counts[biome_id] = {}

            # Process each Y-band within this sample
            # blocks shape: (D=16, H=32, W=16)
            H = blocks.shape[1]
            for local_y in range(0, H, self.y_band_size):
                abs_y = y_offset + local_y
                y_band = self._y_to_band(abs_y)

                slab = blocks[:, local_y:local_y + self.y_band_size, :]
                hist = np.bincount(slab.ravel(), minlength=self.vocab_size)

                if y_band not in counts[biome_id]:
                    counts[biome_id][y_band] = np.zeros(self.vocab_size, dtype=np.float64)
                    sample_counts[biome_id][y_band] = 0

                counts[biome_id][y_band] += hist
                sample_counts[biome_id][y_band] += 1

            if (i + 1) % 1000 == 0:
                print(f"  Processed {i+1}/{len(manifest)} samples")

        # Normalize to probabilities with Laplace smoothing
        for biome_id in counts:
            self.baselines[biome_id] = {}
            for y_band in counts[biome_id]:
                total = counts[biome_id][y_band].sum()
                # Laplace smoothing: add 1 to each bin
                smoothed = counts[biome_id][y_band] + 1.0
                self.baselines[biome_id][y_band] = smoothed / smoothed.sum()

        self.sample_counts = sample_counts

        total_biomes = len(self.baselines)
        total_bands = sum(len(b) for b in self.baselines.values())
        print(f"Built baselines: {total_biomes} biomes, {total_bands} Y-band experts")

    def score_chunk(self, blocks: np.ndarray, y_offset: int, biome_id: int) -> float:
        """Score a chunk's divergence from its biome baseline.

        Returns KL divergence (higher = more anomalous).
        """
        if biome_id not in self.baselines:
            return 0.0

        total_divergence = 0.0
        num_bands = 0
        H = blocks.shape[1]

        for local_y in range(0, H, self.y_band_size):
            abs_y = y_offset + local_y
            y_band = self._y_to_band(abs_y)

            if y_band not in self.baselines[biome_id]:
                continue

            slab = blocks[:, local_y:local_y + self.y_band_size, :]
            hist = np.bincount(slab.ravel(), minlength=self.vocab_size).astype(np.float64)
            total = hist.sum()
            if total == 0:
                continue

            # Observed distribution
            observed = hist / total
            expected = self.baselines[biome_id][y_band]

            # Symmetric KL divergence (Jensen-Shannon style)
            m = 0.5 * (observed + expected)
            # Avoid log(0) by only computing where both are > 0
            mask = (observed > 0) & (m > 0)
            kl_obs = np.sum(observed[mask] * np.log(observed[mask] / m[mask]))
            mask2 = (expected > 0) & (m > 0)
            kl_exp = np.sum(expected[mask2] * np.log(expected[mask2] / m[mask2]))
            jsd = 0.5 * (kl_obs + kl_exp)

            total_divergence += jsd
            num_bands += 1

        return total_divergence / max(num_bands, 1)

    def score_region_blocks(self, blocks: np.ndarray, y_offset: int, biome_id: int) -> dict:
        """Score with detailed breakdown per Y-band."""
        if biome_id not in self.baselines:
            return {"total": 0.0, "bands": {}}

        bands = {}
        H = blocks.shape[1]

        for local_y in range(0, H, self.y_band_size):
            abs_y = y_offset + local_y
            y_band = self._y_to_band(abs_y)

            if y_band not in self.baselines[biome_id]:
                continue

            slab = blocks[:, local_y:local_y + self.y_band_size, :]
            hist = np.bincount(slab.ravel(), minlength=self.vocab_size).astype(np.float64)
            total = hist.sum()
            if total == 0:
                continue

            observed = hist / total
            expected = self.baselines[biome_id][y_band]

            # Find the most anomalous blocks (biggest positive deviation)
            deviation = observed - expected
            top_anomalous = np.argsort(deviation)[-5:][::-1]

            bands[y_band] = {
                "deviation_blocks": top_anomalous.tolist(),
                "deviation_amounts": deviation[top_anomalous].tolist(),
            }

        total = self.score_chunk(blocks, y_offset, biome_id)
        return {"total": total, "bands": bands}

    def _y_to_band(self, abs_y: int) -> int:
        """Convert absolute Y to band index. Y=-64 → band 0, Y=320 → band 23."""
        return max(0, min(self.num_y_bands - 1, (abs_y + 64) // self.y_band_size))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save baselines as npz per biome
        meta = {
            "vocab_size": self.vocab_size,
            "y_band_size": self.y_band_size,
            "num_y_bands": self.num_y_bands,
            "biome_ids": list(self.baselines.keys()),
        }
        (path / "meta.json").write_text(json.dumps(meta, indent=2))

        for biome_id, bands in self.baselines.items():
            arrays = {}
            for y_band, dist in bands.items():
                arrays[f"band_{y_band}"] = dist
            np.savez_compressed(path / f"biome_{biome_id}.npz", **arrays)

        print(f"Saved statistical model to {path}")

    @classmethod
    def load(cls, path: str | Path) -> "BiomeBaselineModel":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())

        model = cls(y_band_size=meta["y_band_size"], num_y_bands=meta["num_y_bands"])
        model.vocab_size = meta["vocab_size"]

        for biome_id in meta["biome_ids"]:
            data = np.load(path / f"biome_{biome_id}.npz")
            model.baselines[biome_id] = {}
            for key in data.files:
                y_band = int(key.split("_")[1])
                model.baselines[biome_id][y_band] = data[key]

        return model
