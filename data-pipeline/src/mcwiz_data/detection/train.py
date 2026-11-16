from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from mcwiz_data.detection.model import TerrainAutoencoder


class TerrainDataset(Dataset):
    """Dataset of natural terrain samples with Y-level and biome metadata."""

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        manifest = json.loads((self.data_dir / "manifest.json").read_text())
        self.entries = manifest

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        entry = self.entries[idx]
        fname = entry["file"]

        if fname.endswith(".npz"):
            data = np.load(self.data_dir / fname)
            blocks = torch.from_numpy(data["blocks"]).long()
            y_offset = int(data["y_offset"])
            biome_id = int(data["biome_id"])
        else:
            # Legacy .npy format (no Y/biome info)
            blocks = torch.from_numpy(np.load(self.data_dir / fname)).long()
            y_offset = entry.get("y_offset", 64)
            biome_id = entry.get("biome_id", 0)

        return {
            "blocks": blocks,
            "y_offset": torch.tensor(y_offset, dtype=torch.long),
            "biome_id": torch.tensor(biome_id, dtype=torch.long),
        }


def train_detector(
    data_dir: str | Path,
    output_dir: str | Path,
    vocab_size: int = 0,
    embed_dim: int = 32,
    latent_dim: int = 128,
    num_biomes: int = 64,
    epochs: int = 50,
    batch_size: int = 8,
    lr: float = 1e-3,
    device: str = "auto",
) -> dict:
    """Train the Y/biome-conditioned terrain autoencoder."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if vocab_size <= 0:
        palette_path = data_dir / "palette.json"
        if palette_path.exists():
            palette_data = json.loads(palette_path.read_text())
            vocab_size = max(palette_data["block_to_id"].values()) + 1
            print(f"Auto-detected vocab_size={vocab_size} from palette")
        else:
            vocab_size = 1024

    # Auto-detect num_biomes from biome map
    biome_map_path = data_dir / "biome_map.json"
    if biome_map_path.exists():
        biome_map = json.loads(biome_map_path.read_text())
        num_biomes = max(len(biome_map) + 1, num_biomes)
        print(f"Found {len(biome_map)} biomes in training data")

    dataset = TerrainDataset(data_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    print(f"Training on {len(dataset)} samples, device={device}")

    model = TerrainAutoencoder(
        vocab_size=vocab_size, embed_dim=embed_dim,
        latent_dim=latent_dim, num_biomes=num_biomes,
    )
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for batch in loader:
            blocks = batch["blocks"].to(device)
            y_offset = batch["y_offset"].to(device)
            biome_id = batch["biome_id"].to(device)

            logits = model(blocks, y_offset, biome_id)
            loss = F.cross_entropy(logits, blocks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(num_batches, 1)
        history.append({"epoch": epoch, "loss": avg_loss})

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} — loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), output_dir / "terrain_autoencoder.pt")
    config = {
        "vocab_size": vocab_size,
        "embed_dim": embed_dim,
        "latent_dim": latent_dim,
        "num_biomes": num_biomes,
        "epochs": epochs,
        "final_loss": history[-1]["loss"] if history else None,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    (output_dir / "history.json").write_text(json.dumps(history, indent=2))

    return {"final_loss": config["final_loss"], "model_path": str(output_dir / "terrain_autoencoder.pt")}
