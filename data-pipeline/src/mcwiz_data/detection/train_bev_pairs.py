from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from mcwiz_data.detection.bev_features import BEV_FEATURE_NAMES
from mcwiz_data.detection.paired_bev import PAIRED_FEATURE_NAMES, TARGET_FEATURE_MODE, validate_feature_mode
from mcwiz_data.detection.seg_model import NORM_GROUP, BEVUNet, segmentation_loss


TargetMode = Literal["weak", "label", "combined"]
FeatureMode = Literal["target", "paired"]
SplitBy = Literal["sample", "region"]


class PairedBEVDataset(Dataset):
    """Dataset produced by `build-bev-pairs`.

    Target modes:
    - weak: train on clean-vs-target modification masks.
    - label: train only on label-mod structure boxes.
    - combined: positive if either weak or label mask is positive.
    If a reviewed dataset includes hard_negative_mask, those columns remain negative
    in all target modes and loss_mask controls which columns contribute to loss.

    `min_proposal_voxels` drops small proposals from the labels: columns whose
    proposal has fewer voxels are neither positive nor negative, they get no
    loss. It needs the `proposal_voxels` arrays written by
    `build-proposal-bev-pairs`.
    """

    def __init__(
        self,
        data_dir: str | Path,
        target_mode: TargetMode = "combined",
        feature_mode: FeatureMode = TARGET_FEATURE_MODE,
        min_proposal_voxels: int = 0,
    ):
        self.data_dir = Path(data_dir)
        self.target_mode = target_mode
        self.feature_mode = validate_feature_mode(feature_mode)
        self.min_proposal_voxels = int(min_proposal_voxels)

        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No manifest.json in {self.data_dir}")
        self.manifest = json.loads(manifest_path.read_text())
        if not self.manifest:
            raise ValueError(f"No paired BEV samples listed in {manifest_path}")

        config_path = self.data_dir / "config.json"
        self.config = json.loads(config_path.read_text()) if config_path.exists() else {}
        self.source_feature_names = self.config.get("feature_names", PAIRED_FEATURE_NAMES)
        self.feature_names = self._feature_names_for_training()
        self.has_proposal_voxels = bool(self.config.get("proposal_voxels"))
        if self.min_proposal_voxels > 0 and not self.has_proposal_voxels:
            raise ValueError(
                f"min_proposal_voxels needs per-column proposal sizes, but {self.data_dir} has none. "
                "Rebuild it with build-proposal-bev-pairs."
            )

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict:
        entry = self.manifest[idx]
        data = np.load(self.data_dir / entry["file"])
        features = self._select_features(data["features"].astype(np.float32, copy=False))
        mask = self._select_mask(data).astype(np.float32)
        if "loss_mask" in data:
            loss_mask = data["loss_mask"].astype(np.float32)
        else:
            loss_mask = np.ones(mask.shape, dtype=np.float32)
        item = {
            "file": entry["file"],
        }
        if self.has_proposal_voxels:
            proposal_voxels = data["proposal_voxels"].astype(np.int64)
            if self.min_proposal_voxels > 0:
                small = (proposal_voxels > 0) & (proposal_voxels < self.min_proposal_voxels)
                mask[small] = 0.0
                loss_mask[small] = 0.0
            # Always the unfiltered sizes, so an evaluation can still see the small proposals.
            item["proposal_voxels"] = torch.from_numpy(proposal_voxels[None, :, :])
        item["features"] = torch.from_numpy(features).float()
        item["mask"] = torch.from_numpy(mask[None, :, :]).float()
        item["loss_mask"] = torch.from_numpy(loss_mask[None, :, :]).float()
        return item

    def _select_mask(self, data) -> np.ndarray:
        weak = data["weak_mask"].astype(bool)
        label = data["label_mask"].astype(bool)
        if self.target_mode == "weak":
            target = weak
        elif self.target_mode == "label":
            target = label
        elif self.target_mode == "combined":
            target = weak | label
        else:
            raise ValueError(f"Unknown target_mode: {self.target_mode}")

        if "hard_negative_mask" in data:
            hard_negative = data["hard_negative_mask"].astype(bool)
            target = target & ~hard_negative
        return target

    def _select_features(self, features: np.ndarray) -> np.ndarray:
        if self.feature_mode == "paired":
            if features.shape[0] != len(PAIRED_FEATURE_NAMES):
                raise ValueError(
                    f"feature_mode='paired' requires {len(PAIRED_FEATURE_NAMES)} clean/target/delta channels, "
                    f"but this sample has {features.shape[0]} channels."
                )
            return features

        if features.shape[0] == len(BEV_FEATURE_NAMES):
            return features
        if features.shape[0] == len(PAIRED_FEATURE_NAMES):
            return features[:len(BEV_FEATURE_NAMES)]

        raise ValueError(
            f"Cannot select target BEV features from tensor with {features.shape[0]} channels. "
            f"Expected {len(BEV_FEATURE_NAMES)} target channels or {len(PAIRED_FEATURE_NAMES)} paired channels."
        )

    def _feature_names_for_training(self) -> list[str]:
        if self.feature_mode == "paired":
            return list(self.source_feature_names)
        return list(BEV_FEATURE_NAMES)


def train_bev_pairs(
    data_dir: str | Path,
    output_dir: str | Path,
    target_mode: TargetMode = "combined",
    base_channels: int = 32,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-3,
    val_ratio: float = 0.15,
    pos_weight: float = 4.0,
    feature_mode: FeatureMode = TARGET_FEATURE_MODE,
    seed: int = 42,
    device: str = "auto",
    split_by: SplitBy = "sample",
    norm: str = NORM_GROUP,
    min_proposal_voxels: int = 0,
    val_regions: Iterable[str] | None = None,
) -> dict:
    """Train BEV U-Net from clean-vs-target paired BEV samples.

    `split_by="region"` holds out whole Anvil regions for validation. Tiles of
    one build land in the same split, so the validation score is not inflated
    by neighbouring tiles of a build the model already saw. Pass `val_regions`
    to hold out the same regions as an earlier model, which keeps scores
    comparable and keeps a hand-reviewed region out of training.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_mode = validate_feature_mode(feature_mode)
    dataset = PairedBEVDataset(
        data_dir,
        target_mode=target_mode,
        feature_mode=feature_mode,
        min_proposal_voxels=min_proposal_voxels,
    )
    requested_val_regions = list(val_regions) if val_regions is not None else None
    val_regions = []
    if requested_val_regions is not None and split_by != "region":
        raise ValueError("val_regions needs split_by='region'")
    if split_by == "region" and requested_val_regions is not None:
        train_indices, val_indices, val_regions = _split_indices_by_named_regions(
            dataset.manifest, requested_val_regions
        )
    elif split_by == "region":
        train_indices, val_indices, val_regions = _split_indices_by_region(
            dataset.manifest, val_ratio=val_ratio, seed=seed
        )
    elif split_by == "sample":
        train_indices, val_indices = _split_indices(len(dataset), val_ratio=val_ratio, seed=seed)
    else:
        raise ValueError(f"Unknown split_by: {split_by!r}. Expected 'sample' or 'region'")

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    ) if val_indices else None

    sample = dataset[0]
    in_channels = int(sample["features"].shape[0])
    model = BEVUNet(in_channels=in_channels, base_channels=base_channels, norm=norm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device) if pos_weight > 0 else None

    history = []
    best_score = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_metrics: dict[str, float] = {}
    for epoch in range(epochs):
        train_metrics = _run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            pos_weight=pos_weight_tensor,
        )
        val_metrics = None
        if val_loader is not None:
            val_metrics = _run_epoch(
                model=model,
                loader=val_loader,
                device=device,
                optimizer=None,
                pos_weight=pos_weight_tensor,
            )
        scheduler.step()

        row = {f"train_{key}": value for key, value in train_metrics.items()}
        row["epoch"] = epoch
        if val_metrics is not None:
            row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)

        score_metrics = val_metrics or train_metrics
        score = float(score_metrics["iou"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = dict(score_metrics)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        msg = (
            f"Epoch {epoch + 1}/{epochs} - train_loss: {train_metrics['loss']:.4f} "
            f"- train_iou: {train_metrics['iou']:.4f} - train_f1: {train_metrics['f1']:.4f}"
        )
        if val_metrics is not None:
            msg += (
                f" - val_loss: {val_metrics['loss']:.4f} "
                f"- val_iou: {val_metrics['iou']:.4f} - val_f1: {val_metrics['f1']:.4f}"
            )
        print(msg)

    if best_state is not None:
        model.load_state_dict(best_state)

    model_path = output_dir / "bev_unet.pt"
    torch.save(model.state_dict(), model_path)

    source_config = dataset.config
    config = {
        "architecture": "paired_bev_unet",
        "feature_mode": feature_mode,
        "feature_names": dataset.feature_names,
        "source_feature_names": dataset.source_feature_names,
        "in_channels": in_channels,
        "base_channels": base_channels,
        "norm": norm,
        "tile_shape": source_config.get("tile_shape"),
        "target_mode": target_mode,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "val_ratio": val_ratio,
        "split_by": split_by,
        "val_regions": val_regions,
        "pos_weight": pos_weight,
        "min_proposal_voxels": int(min_proposal_voxels),
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
        "best_epoch": best_epoch,
        "best_metric": "val_iou" if val_indices else "train_iou",
        "best_score": best_score if history else None,
        "best_metrics": best_metrics,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "final_val_loss": history[-1].get("val_loss") if history else None,
        "final_train_iou": history[-1].get("train_iou") if history else None,
        "final_val_iou": history[-1].get("val_iou") if history else None,
        "source_data_dir": str(data_dir),
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    (output_dir / "history.json").write_text(json.dumps(history, indent=2))

    return {
        "final_train_loss": config["final_train_loss"],
        "final_val_loss": config["final_val_loss"],
        "best_epoch": best_epoch,
        "best_metric": config["best_metric"],
        "best_metrics": best_metrics,
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
        "val_regions": val_regions,
        "model_path": str(model_path),
        "config_path": str(output_dir / "config.json"),
    }


def _run_epoch(
    model: BEVUNet,
    loader: DataLoader,
    device: str,
    optimizer: torch.optim.Optimizer | None,
    pos_weight: torch.Tensor | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    batches = 0
    tp = 0
    fp = 0
    fn = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            features = batch["features"].to(device)
            mask = batch["mask"].to(device)
            loss_mask = batch.get("loss_mask")
            if loss_mask is not None:
                loss_mask = loss_mask.to(device)
            logits = model(features)
            loss = segmentation_loss(logits, mask, pos_weight=pos_weight, loss_mask=loss_mask)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item())
            batches += 1
            batch_tp, batch_fp, batch_fn = _confusion_counts(logits, mask, loss_mask=loss_mask)
            tp += batch_tp
            fp += batch_fp
            fn += batch_fn

    metrics = _segmentation_metrics(tp=tp, fp=fp, fn=fn)
    metrics["loss"] = total_loss / max(batches, 1)
    return metrics


def _confusion_counts(
    logits: torch.Tensor,
    target: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    threshold: float = 0.5,
) -> tuple[int, int, int]:
    with torch.no_grad():
        pred = torch.sigmoid(logits) >= threshold
        truth = target >= 0.5
        valid = torch.ones_like(truth, dtype=torch.bool) if loss_mask is None else loss_mask > 0
        pred = pred & valid
        truth = truth & valid
        tp = int((pred & truth).sum().item())
        fp = int((pred & ~truth & valid).sum().item())
        fn = int((~pred & truth & valid).sum().item())
    return tp, fp, fn


def _segmentation_metrics(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision_den = tp + fp
    recall_den = tp + fn
    union = tp + fp + fn
    f1_den = (2 * tp) + fp + fn
    return {
        "precision": float(tp / precision_den) if precision_den else 1.0,
        "recall": float(tp / recall_den) if recall_den else 1.0,
        "f1": float((2 * tp) / f1_den) if f1_den else 1.0,
        "iou": float(tp / union) if union else 1.0,
    }


def _split_indices(n: int, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    indices = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    if n < 2 or val_ratio <= 0:
        return indices.tolist(), []

    val_count = int(round(n * val_ratio))
    val_count = max(1, min(val_count, n - 1))
    val_indices = indices[:val_count].tolist()
    train_indices = indices[val_count:].tolist()
    return train_indices, val_indices


def _split_indices_by_region(
    manifest: list[dict],
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int], list[str]]:
    """Split samples so that every Anvil region is entirely train or entirely val."""
    by_region: dict[str, list[int]] = {}
    for index, entry in enumerate(manifest):
        region = entry.get("region")
        if not region:
            raise ValueError("split_by='region' requires a 'region' field on every manifest entry")
        by_region.setdefault(str(region), []).append(index)

    if val_ratio <= 0:
        return list(range(len(manifest))), [], []
    if len(by_region) < 2:
        raise ValueError("split_by='region' needs samples from at least 2 regions")

    region_names = sorted(by_region)
    rng = np.random.default_rng(seed)
    rng.shuffle(region_names)

    wanted = max(1, int(round(len(manifest) * val_ratio)))
    val_regions: list[str] = []
    val_indices: list[int] = []
    # Always leave at least one region for training.
    for region in region_names[:-1]:
        if len(val_indices) >= wanted:
            break
        val_regions.append(region)
        val_indices.extend(by_region[region])

    held_out = set(val_regions)
    train_indices = [index for region in region_names if region not in held_out for index in by_region[region]]
    return sorted(train_indices), sorted(val_indices), sorted(val_regions)


def _split_indices_by_named_regions(
    manifest: list[dict],
    val_regions: Iterable[str],
) -> tuple[list[int], list[int], list[str]]:
    """Hold out exactly the named regions; every other region trains."""
    wanted = {normalize_region_name(str(region)) for region in val_regions}
    train_indices: list[int] = []
    val_indices: list[int] = []
    used: set[str] = set()
    for index, entry in enumerate(manifest):
        region = entry.get("region")
        if not region:
            raise ValueError("split_by='region' requires a 'region' field on every manifest entry")
        if normalize_region_name(str(region)) in wanted:
            val_indices.append(index)
            used.add(str(region))
        else:
            train_indices.append(index)
    if not val_indices:
        raise ValueError("None of the requested validation regions has samples in this dataset")
    if not train_indices:
        raise ValueError("The requested validation regions cover every sample; nothing is left to train on")
    return train_indices, val_indices, sorted(used)


def normalize_region_name(region: str) -> str:
    """`r.-3.-4`, `r.-3.-4.mca` and `-3,-4` all name the same region."""
    text = region.strip()
    if text.endswith(".mca"):
        text = text[:-4]
    if text.startswith("r."):
        text = text[2:]
    return "r." + text.replace(",", ".")
