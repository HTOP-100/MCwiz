"""Evaluate a BEV model on the regions it did not train on."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from mcwiz_data.detection.bev_features import BEV_FEATURE_NAMES, feature_version_of
from mcwiz_data.detection.seg_model import NORM_BATCH, BEVUNet
from mcwiz_data.detection.train_bev_pairs import PairedBEVDataset, normalize_region_name


RULE_BASELINE_NAME = "rule:crafted_or_functional"
# Lower bounds of the proposal-size buckets, in voxels of the whole proposal.
PROPOSAL_VOXEL_BUCKETS = (1, 16, 32, 64, 128, 256, 1024, 4096)
# Lower bounds of the buckets for "labelled positive columns in one tile".
TILE_POSITIVE_BUCKETS = (1, 16, 64, 256, 1024)


def evaluate_bev_pairs(
    data_dir: str | Path,
    model_dir: str | Path,
    regions: Iterable[str] | None = None,
    thresholds: Iterable[float] = (0.3, 0.5, 0.7, 0.9),
    min_blob_columns: int = 16,
    output_path: str | Path | None = None,
    device: str = "auto",
    min_proposal_voxels: int | None = None,
    hard_negatives: bool | None = None,
    noise_negatives: bool | None = None,
) -> dict:
    """Column-level metrics of a trained BEV model on selected regions.

    By default the regions are the `val_regions` stored in the model config,
    i.e. the regions held out by `train-bev-pairs --split-by region`. Columns
    outside `loss_mask` have no label and are reported separately.

    `min_proposal_voxels` defaults to the limit the model was trained with.
    Pass it explicitly to score an older model against the same labels as a
    newer one. Recall by proposal size always covers every proposal, also the
    ones below the limit, so the table shows what a limit would cut off.

    `hard_negatives` and `noise_negatives` choose the labels the same way and
    default to what the model was trained with. `hard_negatives` also decides
    whether the `hard_negative` samples are scored, so set both explicitly to
    compare two models on the same tiles and labels.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(data_dir)
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    thresholds = sorted({float(value) for value in thresholds})
    if min_proposal_voxels is None:
        min_proposal_voxels = int(config.get("min_proposal_voxels", 0))
    if hard_negatives is None:
        hard_negatives = bool(config.get("hard_negatives", True))
    if noise_negatives is None:
        noise_negatives = bool(config.get("noise_negatives", False))

    dataset = PairedBEVDataset(
        data_dir,
        target_mode=config.get("target_mode", "combined"),
        feature_mode=config.get("feature_mode", "target"),
        min_proposal_voxels=min_proposal_voxels,
        hard_negatives=hard_negatives,
        noise_negatives=noise_negatives,
        structure_channel=bool(config.get("structure_channel", False)),
    )
    if feature_version_of(dataset.config) != feature_version_of(config):
        raise ValueError(
            f"{data_dir} holds features of version {feature_version_of(dataset.config)}, "
            f"but {model_dir} was trained on version {feature_version_of(config)}"
        )
    if regions is None:
        regions = config.get("val_regions") or []
    wanted = {normalize_region_name(region) for region in regions}
    if wanted:
        indices = [
            index for index, entry in enumerate(dataset.manifest)
            if normalize_region_name(str(entry.get("region", ""))) in wanted
        ]
    else:
        indices = list(range(len(dataset)))
    if not indices:
        raise ValueError(f"No samples from regions {sorted(wanted)} in {data_dir}")

    model = BEVUNet(
        in_channels=int(config["in_channels"]),
        base_channels=int(config.get("base_channels", 32)),
        norm=config.get("norm", NORM_BATCH),
    )
    model.load_state_dict(torch.load(model_dir / "bev_unet.pt", map_location=device))
    model.to(device).eval()

    rule_channels = [
        dataset.feature_names.index(name)
        for name in ("crafted_fraction", "functional_fraction")
        if name in dataset.feature_names
    ] if list(dataset.feature_names)[:len(BEV_FEATURE_NAMES)] == list(BEV_FEATURE_NAMES) else []

    counts = {f"model@{threshold:g}": [0, 0, 0] for threshold in thresholds}
    if rule_channels:
        counts[RULE_BASELINE_NAME] = [0, 0, 0]
    positive_columns = 0
    negative_columns = 0
    unlabeled_columns = 0
    unlabeled_predicted = 0
    background_tiles = 0
    background_tiles_with_blob = 0
    # [columns, predicted positive] per proposal-size bucket; [tp, fp, fn, tiles] per tile bucket.
    size_counts = [[0, 0] for _ in PROPOSAL_VOXEL_BUCKETS]
    tile_counts = [[0, 0, 0, 0] for _ in TILE_POSITIVE_BUCKETS]
    # [tp, fp, fn, tiles] per Y window, keyed by the lowest Y of the window.
    window_counts: dict[int, list[int]] = {}

    with torch.no_grad():
        for index in indices:
            item = dataset[index]
            features = item["features"]
            truth = item["mask"][0].numpy() >= 0.5
            valid = item["loss_mask"][0].numpy() > 0
            probs = torch.sigmoid(model(features[None].to(device)))[0, 0].cpu().numpy()

            positive_columns += int((truth & valid).sum())
            negative_columns += int((~truth & valid).sum())
            for threshold in thresholds:
                _accumulate(counts[f"model@{threshold:g}"], probs >= threshold, truth, valid)
            if rule_channels:
                rule = np.zeros(truth.shape, dtype=bool)
                for channel in rule_channels:
                    rule |= features[channel].numpy() > 0
                _accumulate(counts[RULE_BASELINE_NAME], rule, truth, valid)

            predicted = probs >= 0.5
            world_y = dataset.manifest[index].get("world_y")
            if world_y is not None:
                window = window_counts.setdefault(int(world_y), [0, 0, 0, 0])
                _accumulate(window, predicted, truth, valid)
                window[3] += 1
            unlabeled_columns += int((~valid).sum())
            unlabeled_predicted += int((predicted & ~valid).sum())
            tile_positives = int((truth & valid).sum())
            if tile_positives == 0:
                background_tiles += 1
                if int((predicted & valid).sum()) >= min_blob_columns:
                    background_tiles_with_blob += 1
            else:
                bucket = tile_counts[_bucket_index(TILE_POSITIVE_BUCKETS, tile_positives)]
                _accumulate(bucket, predicted, truth, valid)
                bucket[3] += 1

            if "proposal_voxels" in item:
                sizes = item["proposal_voxels"][0].numpy()
                bucket_of = np.searchsorted(PROPOSAL_VOXEL_BUCKETS, sizes, side="right") - 1
                for bucket_index in np.unique(bucket_of[sizes > 0]):
                    in_bucket = (bucket_of == bucket_index) & (sizes > 0)
                    size_counts[int(bucket_index)][0] += int(in_bucket.sum())
                    size_counts[int(bucket_index)][1] += int((predicted & in_bucket).sum())

    result = {
        "data_dir": str(data_dir),
        "model_dir": str(model_dir),
        "regions": sorted(wanted),
        "held_out": bool(wanted) and wanted <= {normalize_region_name(r) for r in config.get("val_regions") or []},
        "samples": len(indices),
        "min_proposal_voxels": int(min_proposal_voxels),
        "hard_negatives": bool(hard_negatives),
        "noise_negatives": bool(noise_negatives),
        "positive_columns": positive_columns,
        "negative_columns": negative_columns,
        "metrics": {name: _metrics(*values) for name, values in counts.items()},
        "unlabeled_columns": unlabeled_columns,
        "unlabeled_predicted_positive_ratio": (
            unlabeled_predicted / unlabeled_columns if unlabeled_columns else None
        ),
        "background_tiles": background_tiles,
        "background_tiles_with_false_blob": background_tiles_with_blob,
        "min_blob_columns": min_blob_columns,
        "by_tile_positive_columns": [
            {
                "min_columns": lower,
                "max_columns": _bucket_upper(TILE_POSITIVE_BUCKETS, position),
                "tiles": values[3],
                **_metrics(values[0], values[1], values[2]),
            }
            for position, (lower, values) in enumerate(zip(TILE_POSITIVE_BUCKETS, tile_counts))
            if values[3]
        ],
        "by_y_window": [
            {"y_min": y, "tiles": values[3], **_metrics(values[0], values[1], values[2])}
            for y, values in sorted(window_counts.items())
        ],
        "recall_by_proposal_voxels": [
            {
                "min_voxels": lower,
                "max_voxels": _bucket_upper(PROPOSAL_VOXEL_BUCKETS, position),
                "columns": values[0],
                "recall": values[1] / values[0],
            }
            for position, (lower, values) in enumerate(zip(PROPOSAL_VOXEL_BUCKETS, size_counts))
            if values[0]
        ],
    }
    if output_path is None:
        output_path = model_dir / "eval.json"
    Path(output_path).write_text(json.dumps(result, indent=2))
    result["output_path"] = str(output_path)
    return result


def _bucket_index(lower_bounds: tuple[int, ...], value: int) -> int:
    return int(np.searchsorted(lower_bounds, value, side="right") - 1)


def _bucket_upper(lower_bounds: tuple[int, ...], position: int) -> int | None:
    """Inclusive upper bound of a bucket, or None for the open-ended last one."""
    return lower_bounds[position + 1] - 1 if position + 1 < len(lower_bounds) else None


def _accumulate(counts: list[int], predicted: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> None:
    counts[0] += int((predicted & truth & valid).sum())
    counts[1] += int((predicted & ~truth & valid).sum())
    counts[2] += int((~predicted & truth & valid).sum())


def _metrics(tp: int, fp: int, fn: int) -> dict[str, float]:
    return {
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
    }
