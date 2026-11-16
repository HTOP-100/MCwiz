from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


NORM_BATCH = "batch"
NORM_GROUP = "group"
NORMS = (NORM_BATCH, NORM_GROUP)
GROUP_NORM_GROUPS = 8


def make_norm(norm: str, channels: int) -> nn.Module:
    """Normalization layer for a conv block.

    BatchNorm makes the model depend on batch statistics during training and on
    running averages afterwards. BEV tiles are so heterogeneous (deep stone,
    open sky, dense builds) that the two disagree: held-out precision swung
    between 0.27 and 0.76 from epoch to epoch. GroupNorm has no such split.
    """
    if norm == NORM_BATCH:
        return nn.BatchNorm2d(channels)
    if norm == NORM_GROUP:
        return nn.GroupNorm(math.gcd(GROUP_NORM_GROUPS, channels), channels)
    raise ValueError(f"Unknown norm: {norm!r}. Expected one of: {', '.join(NORMS)}")


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm: str = NORM_BATCH):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            make_norm(norm, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            make_norm(norm, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BEVUNet(nn.Module):
    """Small U-Net for X/Z built-area segmentation.

    `norm` defaults to BatchNorm so checkpoints saved before the option existed
    still load; their config has no `norm` key.
    """

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 32,
        out_channels: int = 1,
        norm: str = NORM_BATCH,
    ):
        super().__init__()
        c = base_channels
        self.norm = norm
        self.enc1 = ConvBlock(in_channels, c, norm)
        self.enc2 = ConvBlock(c, c * 2, norm)
        self.enc3 = ConvBlock(c * 2, c * 4, norm)
        self.bottleneck = ConvBlock(c * 4, c * 8, norm)

        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(c * 8, c * 4, norm)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2, norm)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(c * 2, c, norm)
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = self.up3(b)
        d3 = _match_spatial(d3, e3)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = _match_spatial(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = _match_spatial(d1, e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.head(d1)


def dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    if loss_mask is not None:
        probs = probs * loss_mask
        target = target * loss_mask
    dims = tuple(range(1, probs.ndim))
    intersection = (probs * target).sum(dim=dims)
    target_sum = target.sum(dim=dims)
    union = probs.sum(dim=dims) + target_sum
    dice = (2 * intersection + eps) / (union + eps)
    # A sample without positives scores a Dice of about 0 whatever the model predicts: it adds a
    # constant 1 to the loss and no gradient. Such samples count as 0 instead. The divisor stays the
    # batch size, so the weight of this term against BCE is what it was before.
    has_positive = (target_sum > 0).to(dice.dtype)
    return ((1 - dice) * has_positive).sum() / dice.numel()


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
    loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(
        logits,
        target,
        pos_weight=pos_weight,
        reduction="none" if loss_mask is not None else "mean",
    )
    if loss_mask is not None:
        bce = (bce * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
    return bce + dice_loss(logits, target, loss_mask=loss_mask)


def _match_spatial(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    target_h, target_w = ref.shape[-2:]
    if x.shape[-2:] == (target_h, target_w):
        return x
    return F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
