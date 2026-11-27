from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mcwiz_data.detection.bev_features import BEV_FEATURE_NAMES, CURRENT_FEATURE_VERSION
from mcwiz_data.detection.seg_model import BEVUNet, segmentation_loss
from mcwiz_data.detection.synthetic_segmentation import SyntheticBEVSegmentationDataset


def train_bev_detector(
    terrain_dir: str | Path,
    structure_dir: str | Path,
    output_dir: str | Path,
    palette_path: str | Path | None = None,
    samples_per_epoch: int = 1000,
    tile_shape: tuple[int, int, int] = (64, 64, 64),
    max_structures: int = 3,
    base_channels: int = 32,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-3,
    val_ratio: float = 0.15,
    pos_weight: float = 4.0,
    seed: int = 42,
    device: str = "auto",
) -> dict:
    """Train the first BEV built-area segmentation detector."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = SyntheticBEVSegmentationDataset(
        terrain_dir=terrain_dir,
        structure_dir=structure_dir,
        palette_path=palette_path,
        samples_per_epoch=samples_per_epoch,
        tile_shape=tile_shape,
        max_structures=max_structures,
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_samples = int(round(samples_per_epoch * val_ratio)) if val_ratio > 0 else 0
    val_samples = max(1, val_samples) if samples_per_epoch > 1 and val_ratio > 0 else 0
    val_dataset = None
    val_loader = None
    if val_samples:
        val_dataset = SyntheticBEVSegmentationDataset(
            terrain_dir=terrain_dir,
            structure_dir=structure_dir,
            palette_path=palette_path,
            samples_per_epoch=val_samples,
            tile_shape=tile_shape,
            max_structures=max_structures,
            seed=seed + 1_000_000,
        )
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = BEVUNet(
        in_channels=len(BEV_FEATURE_NAMES),
        base_channels=base_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device) if pos_weight > 0 else None

    history = []
    best_score = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    for epoch in range(epochs):
        dataset.set_epoch(epoch)
        train_metrics = _run_epoch(
            model=model,
            loader=loader,
            device=device,
            optimizer=optimizer,
            pos_weight=pos_weight_tensor,
        )
        val_metrics = None
        if val_dataset is not None and val_loader is not None:
            val_dataset.set_epoch(0)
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

    config = {
        "architecture": "bev_unet",
        "feature_names": BEV_FEATURE_NAMES,
        "feature_version": CURRENT_FEATURE_VERSION,
        "in_channels": len(BEV_FEATURE_NAMES),
        "base_channels": base_channels,
        "tile_shape": list(tile_shape),
        "max_structures": max_structures,
        "samples_per_epoch": samples_per_epoch,
        "epochs": epochs,
        "val_ratio": val_ratio,
        "val_samples_per_epoch": val_samples,
        "pos_weight": pos_weight,
        "best_epoch": best_epoch,
        "best_metric": "val_iou" if val_samples else "train_iou",
        "best_score": best_score if history else None,
        "final_loss": history[-1]["train_loss"] if history else None,
        "final_val_loss": history[-1].get("val_loss") if history else None,
        "final_train_iou": history[-1].get("train_iou") if history else None,
        "final_val_iou": history[-1].get("val_iou") if history else None,
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    (output_dir / "history.json").write_text(json.dumps(history, indent=2))

    return {
        "final_loss": config["final_loss"],
        "final_val_loss": config["final_val_loss"],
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

            logits = model(features)
            loss = segmentation_loss(logits, mask, pos_weight=pos_weight)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item())
            batches += 1
            batch_tp, batch_fp, batch_fn = _confusion_counts(logits, mask)
            tp += batch_tp
            fp += batch_fp
            fn += batch_fn

    metrics = _segmentation_metrics(tp=tp, fp=fp, fn=fn)
    metrics["loss"] = total_loss / max(batches, 1)
    return metrics


def _confusion_counts(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[int, int, int]:
    with torch.no_grad():
        pred = torch.sigmoid(logits) >= threshold
        truth = target >= 0.5
        tp = int((pred & truth).sum().item())
        fp = int((pred & ~truth).sum().item())
        fn = int((~pred & truth).sum().item())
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
