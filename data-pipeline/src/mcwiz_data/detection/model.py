from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TerrainAutoencoder(nn.Module):
    """3D convolutional autoencoder for natural terrain reconstruction.

    V2: Conditioned on absolute Y-level and biome for true entropy modeling.
    Learns P(block | local_context, Y, biome) — the full conditional distribution.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        latent_dim: int = 128,
        num_biomes: int = 64,
        biome_embed_dim: int = 8,
        y_embed_dim: int = 8,
        max_y_sections: int = 48,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_biomes = num_biomes
        self.max_y_sections = max_y_sections

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.biome_embedding = nn.Embedding(num_biomes, biome_embed_dim)

        # Learned Y positional encoding per vertical position in the cube
        # Each of the 32 Y-slices gets an encoding based on absolute Y
        self.y_embedding = nn.Embedding(max_y_sections * 16, y_embed_dim)

        input_channels = embed_dim + biome_embed_dim + y_embed_dim

        # Encoder: (B, input_channels, 16, 32, 16) → (B, latent_dim, 2, 4, 2)
        self.encoder = nn.Sequential(
            nn.Conv3d(input_channels, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, latent_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(latent_dim),
            nn.ReLU(inplace=True),
        )

        # Decoder: (B, latent_dim, 2, 4, 2) → (B, input_channels, 16, 32, 16)
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(latent_dim, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(64, embed_dim, kernel_size=3, stride=2, padding=1, output_padding=1),
        )

        self.head = nn.Conv3d(embed_dim, vocab_size, kernel_size=1)

    def forward(self, blocks: torch.Tensor, y_offset: torch.Tensor, biome_id: torch.Tensor) -> torch.Tensor:
        """
        Args:
            blocks: (B, D, H, W) long tensor of block IDs
            y_offset: (B,) int tensor — absolute Y of the bottom of this cube (in blocks)
            biome_id: (B,) int tensor — biome index
        Returns:
            logits: (B, vocab_size, D, H, W)
        """
        B, D, H, W = blocks.shape

        # Block embedding: (B, D, H, W) → (B, embed_dim, D, H, W)
        block_embed = self.embedding(blocks).permute(0, 4, 1, 2, 3)

        # Biome embedding: (B,) → (B, biome_embed_dim, 1, 1, 1) → broadcast
        biome_embed = self.biome_embedding(biome_id)
        biome_embed = biome_embed.view(B, -1, 1, 1, 1).expand(-1, -1, D, H, W)

        # Y positional encoding: each Y-slice gets encoding based on absolute Y
        y_positions = y_offset.unsqueeze(1) + torch.arange(H, device=blocks.device).unsqueeze(0)
        y_positions = y_positions.clamp(0, self.max_y_sections * 16 - 1)
        y_embed = self.y_embedding(y_positions)  # (B, H, y_embed_dim)
        y_embed = y_embed.permute(0, 2, 1).unsqueeze(2).unsqueeze(4)  # (B, y_embed_dim, 1, H, 1)
        y_embed = y_embed.expand(-1, -1, D, -1, W)

        # Concatenate all conditioning signals
        x = torch.cat([block_embed, biome_embed, y_embed], dim=1)

        latent = self.encoder(x)
        decoded = self.decoder(latent)
        decoded = self._match_size(decoded, (D, H, W))

        logits = self.head(decoded)
        return logits

    def anomaly_score(self, blocks: torch.Tensor, y_offset: torch.Tensor, biome_id: torch.Tensor) -> torch.Tensor:
        """Per-voxel anomaly scores. Higher = more unexpected given Y and biome."""
        with torch.no_grad():
            logits = self.forward(blocks, y_offset, biome_id)
            log_probs = F.log_softmax(logits, dim=1)
            blocks_expanded = blocks.unsqueeze(1)
            actual_log_prob = log_probs.gather(1, blocks_expanded).squeeze(1)
            return -actual_log_prob

    def _match_size(self, tensor: torch.Tensor, target_size: tuple) -> torch.Tensor:
        slices = [slice(None), slice(None)]
        for current, target in zip(tensor.shape[2:], target_size):
            slices.append(slice(0, target) if current >= target else slice(None))
        return tensor[tuple(slices)]

