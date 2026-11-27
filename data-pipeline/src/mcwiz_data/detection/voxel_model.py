"""Second detector stage: a 3D U-Net that tells, block by block, who made a block.

The first stage (`seg_model.BEVUNet`) marks columns from above. This model looks
at the voxels of the tiles it marked and labels every block as natural, part of
a generated structure, or placed by a player, so that a tile holding no player
block can be dropped.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


VOXEL_CLASSES = ("natural", "generated", "player")
CLASS_NATURAL = 0
CLASS_GENERATED = 1
CLASS_PLAYER = 2
IGNORE_LABEL = 255
AIR_INDEX = 0
OTHER_INDEX = 1
GROUP_NORM_GROUPS = 8
# Three poolings halve every side three times.
SIDE_MULTIPLE = 8
WORLD_Y_CHANNELS = 3
# A missed player block costs four times a missed natural one, like `pos_weight` in the first stage.
DEFAULT_CLASS_WEIGHTS = (1.0, 1.0, 4.0)


class VoxelConvBlock(nn.Module):
    """Two 3x3x3 convolutions, each followed by GroupNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = math.gcd(GROUP_NORM_GROUPS, out_channels)
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DilatedResidualBlock(nn.Module):
    """Residual pair of dilated 3x3x3 convolutions for tile-wide context at the bottleneck."""

    def __init__(self, channels: int, dilation: int = 2):
        super().__init__()
        groups = math.gcd(GROUP_NORM_GROUPS, channels)
        self.net = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(groups, channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


def encode_world_y(world_y: torch.Tensor, spatial_shape: tuple[int, int, int], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Three smooth vertical coordinate channels `(B, 3, X, Y, Z)` from the world Y of index 0 of each tile.

    Channels:
    - `(y - 64) / 128`: continuous world height centered at sea level;
    - `tanh((y - 62) / 16)`: sea-level transition (underground vs surface/sky);
    - `tanh(y / 16)`: deepslate transition around Y=0.
    """
    sx, sy, sz = spatial_shape
    y0 = torch.as_tensor(world_y, dtype=torch.float32, device=device).reshape(-1)
    y = y0[:, None] + torch.arange(sy, dtype=torch.float32, device=device)[None, :]
    channels = torch.stack([
        (y - 64.0) / 128.0,
        torch.tanh((y - 62.0) / 16.0),
        torch.tanh(y / 16.0),
    ], dim=1)  # (B, 3, Y)
    return channels[:, :, None, :, None].expand(-1, -1, sx, -1, sz).to(dtype=dtype)


class VoxelUNet(nn.Module):
    """3D U-Net from block kinds to per-voxel logits of `classes` classes.

    The input is the kind index of every voxel, shaped `(B, X, Y, Z)`, and goes
    through a learned embedding: one channel per kind would make the first
    convolution as wide as the vocabulary. When `use_world_y` is True, three
    vertical coordinate channels derived from each tile's `world_y` are
    concatenated to the embedding so the network knows sea level, deepslate
    depth, and build height. When `dilated_bottleneck` is True, a residual
    dilated 3x3x3 block at the bottleneck expands the receptive field across
    the entire tile for negligible cost. Every side must be divisible by 8. A
    kind index outside the vocabulary is read as the "other" kind, so a block
    the vocabulary does not know cannot crash the embedding.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 16,
        base_channels: int = 16,
        classes: int = 3,
        use_world_y: bool = False,
        dilated_bottleneck: bool = False,
    ):
        super().__init__()
        if vocab_size <= OTHER_INDEX:
            raise ValueError(f"vocab_size must hold air and the other kind, got {vocab_size}")
        self.vocab_size = int(vocab_size)
        self.use_world_y = bool(use_world_y)
        self.dilated_bottleneck = bool(dilated_bottleneck)
        c = base_channels
        self.embed = nn.Embedding(self.vocab_size, embed_dim)
        in_channels = embed_dim + (WORLD_Y_CHANNELS if self.use_world_y else 0)
        self.enc1 = VoxelConvBlock(in_channels, c)
        self.enc2 = VoxelConvBlock(c, c * 2)
        self.enc3 = VoxelConvBlock(c * 2, c * 4)
        self.bottleneck = VoxelConvBlock(c * 4, c * 8)
        self.bottleneck_context = DilatedResidualBlock(c * 8, dilation=2) if self.dilated_bottleneck else None

        self.up3 = nn.ConvTranspose3d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec3 = VoxelConvBlock(c * 8, c * 4)
        self.up2 = nn.ConvTranspose3d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = VoxelConvBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose3d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = VoxelConvBlock(c * 2, c)
        self.head = nn.Conv3d(c, classes, kernel_size=1)

    def forward(self, kinds: torch.Tensor, world_y: torch.Tensor | None = None) -> torch.Tensor:
        if kinds.ndim != 4:
            raise ValueError(f"VoxelUNet expects kinds shaped (B, X, Y, Z), got {tuple(kinds.shape)}")
        sides = tuple(int(side) for side in kinds.shape[1:])
        if any(side % SIDE_MULTIPLE for side in sides):
            raise ValueError(f"Every side of a voxel tile must be divisible by {SIDE_MULTIPLE}, got {sides}")
        kinds = kinds.long()
        kinds = kinds.masked_fill((kinds < 0) | (kinds >= self.vocab_size), OTHER_INDEX)
        x = self.embed(kinds).permute(0, 4, 1, 2, 3).contiguous()
        if self.use_world_y:
            if world_y is None:
                raise ValueError("world_y must be supplied when VoxelUNet was built with use_world_y=True")
            y_feat = encode_world_y(world_y, sides, dtype=x.dtype, device=x.device)
            if y_feat.shape[0] != x.shape[0]:
                raise ValueError(f"world_y batch size {y_feat.shape[0]} does not match kinds batch size {x.shape[0]}")
            x = torch.cat([x, y_feat], dim=1)

        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool3d(e1, 2))
        e3 = self.enc3(F.max_pool3d(e2, 2))
        b = self.bottleneck(F.max_pool3d(e3, 2))
        if self.bottleneck_context is not None:
            b = self.bottleneck_context(b)

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def core_view(tensor: torch.Tensor, margin: int) -> torch.Tensor:
    """The core of a batch of tiles: the last three axes without `margin` voxels on either side."""
    if margin <= 0:
        return tensor
    return tensor[..., margin:-margin, margin:-margin, margin:-margin]


def scored_voxels(
    kinds: torch.Tensor,
    labels: torch.Tensor,
    margin: int,
    classes: int = len(VOXEL_CLASSES),
) -> torch.Tensor:
    """Boolean mask over the core of the voxels that the loss and the metrics count.

    Air is left out: it is natural by definition and outnumbers everything else
    a hundred to one. So is every label outside the classes, which covers the
    ignore value 255. The margin is context for the convolutions only.
    """
    core_kinds = core_view(kinds, margin)
    core_labels = core_view(labels, margin)
    return (core_kinds != AIR_INDEX) & (core_labels >= 0) & (core_labels < classes)


def voxel_loss(
    logits: torch.Tensor,
    kinds: torch.Tensor,
    labels: torch.Tensor,
    margin: int,
    class_weights: Sequence[float] | torch.Tensor = DEFAULT_CLASS_WEIGHTS,
    eps: float = 1e-6,
    generated_dice_weight: float = 0.0,
) -> torch.Tensor:
    """Weighted cross-entropy plus per-tile Dice on player (and optionally generated) over scored voxels.

    `logits` are `(B, classes, X, Y, Z)` over the whole tile, `kinds` and
    `labels` `(B, X, Y, Z)`. The cross-entropy is divided by the number of
    scored voxels, not by the sum of their weights: with the latter a batch
    holding nothing but player voxels would weigh them like natural ones. A
    batch without any voxel to score gives a zero that still has a gradient.
    Adding Dice on `CLASS_GENERATED` (`generated_dice_weight > 0`) prevents
    small surface vanilla structures (villages, outposts, igloos, shipwrecks)
    sitting on top of ~100k terrain blocks from being diluted 200x in CE.
    """
    classes = int(logits.shape[1])
    weights = torch.as_tensor(class_weights, dtype=torch.float32, device=logits.device)
    if weights.numel() != classes:
        raise ValueError(f"{weights.numel()} class weights for {classes} classes")
    scored = scored_voxels(kinds, labels, margin, classes=classes)
    # Unscored voxels get some valid class so that cross_entropy accepts them; the mask removes them.
    target = core_view(labels, margin).long().masked_fill(~scored, CLASS_NATURAL)
    core_logits = core_view(logits, margin).float()
    scored_weight = scored.to(core_logits.dtype)

    cross_entropy = F.cross_entropy(core_logits, target, reduction="none")
    cross_entropy = (cross_entropy * weights[target] * scored_weight).sum() / scored_weight.sum().clamp_min(1.0)

    all_probs = torch.softmax(core_logits, dim=1)
    probs = all_probs[:, CLASS_PLAYER] * scored_weight
    truth = (target == CLASS_PLAYER).to(probs.dtype) * scored_weight
    dims = tuple(range(1, probs.ndim))
    intersection = (probs * truth).sum(dim=dims)
    truth_sum = truth.sum(dim=dims)
    dice = (2 * intersection + eps) / (probs.sum(dim=dims) + truth_sum + eps)
    # As in `seg_model.dice_loss`: a tile without player voxels would add a constant 1 and no
    # gradient, so it counts as 0, and the divisor stays the batch size.
    has_player = (truth_sum > 0).to(dice.dtype)
    dice_term = ((1 - dice) * has_player).sum() / dice.numel()
    if generated_dice_weight > 0.0:
        g_probs = all_probs[:, CLASS_GENERATED] * scored_weight
        g_truth = (target == CLASS_GENERATED).to(g_probs.dtype) * scored_weight
        g_intersection = (g_probs * g_truth).sum(dim=dims)
        g_truth_sum = g_truth.sum(dim=dims)
        g_dice = (2 * g_intersection + eps) / (g_probs.sum(dim=dims) + g_truth_sum + eps)
        has_generated = (g_truth_sum > 0).to(g_dice.dtype)
        dice_term = dice_term + float(generated_dice_weight) * (
            ((1 - g_dice) * has_generated).sum() / g_dice.numel()
        )
    return cross_entropy + dice_term
