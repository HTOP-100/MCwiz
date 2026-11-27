from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from mcwiz_data.detection.bev_features import (
    BEV_FEATURE_NAMES,
    KIND_FEATURE_VERSION,
    feature_names_for_version,
    feature_version_of,
    kind_channels,
)
from mcwiz_data.detection.paired_bev import PAIRED_FEATURE_NAMES, TARGET_FEATURE_MODE, validate_feature_mode
from mcwiz_data.detection.proposal_bev_pairs import SAMPLE_KIND_HARD_NEGATIVE, STRUCTURE_FEATURE_NAME
from mcwiz_data.detection.seg_model import NORM_GROUP, BEVUNet, segmentation_loss


TargetMode = Literal["weak", "label", "combined"]
FeatureMode = Literal["target", "paired"]
SplitBy = Literal["sample", "region"]

PACKED_DIR = "packed"
PACKED_INDEX = "packed.json"
# Arrays of a sample that training or evaluation reads, and the type they are packed as.
PACKED_KEYS = {
    "features": np.float32,
    # Feature version 3: blocks per kind and column, one byte each; the channels are made from them on reading.
    "kind_counts": np.uint8,
    "weak_mask": np.uint8,
    "label_mask": np.uint8,
    "hard_negative_mask": np.uint8,
    "loss_mask": np.uint8,
    "proposal_voxels": np.uint32,
    "significant_mask": np.uint8,
    "structure_mask": np.uint8,
}


def _manifest_digest(data_dir: Path) -> str:
    return hashlib.sha1((data_dir / "manifest.json").read_bytes()).hexdigest()


def pack_bev_pair_dataset(data_dir: str | Path, workers: int = 4) -> dict:
    """Copy the samples of a dataset into one uncompressed array per key.

    A dataset is one compressed `.npz` per tile. Reading and inflating eight of
    them for every batch takes longer than the GPU needs for the batch, so the
    GPU idles half of the time. The packed arrays under `<data_dir>/packed` are
    memory-mapped instead: a sample is a slice, and `PairedBEVDataset` uses
    them whenever they match the manifest.

    The features take 4 bytes per value uncompressed, about 14 GB for the full
    PepeLand 9 dataset.
    """
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    if not manifest:
        raise ValueError(f"No samples listed in {data_dir / 'manifest.json'}")
    packed_dir = data_dir / PACKED_DIR
    packed_dir.mkdir(exist_ok=True)
    index_path = packed_dir / PACKED_INDEX
    # Without the index the arrays are not used, so a pack that is interrupted leaves nothing half-valid.
    index_path.unlink(missing_ok=True)

    with np.load(data_dir / manifest[0]["file"]) as first:
        shapes = {key: first[key].shape for key in PACKED_KEYS if key in first}
    arrays = {
        key: np.lib.format.open_memmap(
            packed_dir / f"{key}.npy", mode="w+", dtype=PACKED_KEYS[key], shape=(len(manifest), *shape)
        )
        for key, shape in shapes.items()
    }

    def copy(position: int) -> None:
        with np.load(data_dir / manifest[position]["file"]) as data:
            for key, shape in shapes.items():
                value = data[key]
                if value.shape != shape:
                    raise ValueError(
                        f"{manifest[position]['file']}: {key} has shape {value.shape}, expected {shape}"
                    )
                arrays[key][position] = value

    start_time = time.perf_counter()
    if workers <= 1:
        for position in range(len(manifest)):
            copy(position)
    else:
        from concurrent.futures import ThreadPoolExecutor

        # Inflating releases the GIL, and every sample writes its own rows.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(copy, range(len(manifest)), chunksize=64))
    for array in arrays.values():
        array.flush()
    del arrays

    index = {
        "samples": len(manifest),
        "manifest_sha1": _manifest_digest(data_dir),
        "keys": {key: {"dtype": np.dtype(PACKED_KEYS[key]).name, "shape": list(shape)} for key, shape in shapes.items()},
    }
    index_path.write_text(json.dumps(index, indent=2))
    return {
        "samples": len(manifest),
        "keys": sorted(shapes),
        "bytes": sum((packed_dir / f"{key}.npy").stat().st_size for key in shapes),
        "seconds": time.perf_counter() - start_time,
        "packed_dir": str(packed_dir),
    }


class PackedRows:
    """The rows of one packed `.npy` file, read with plain file reads.

    A memory map of the file is simpler and just as fast while the file cache
    holds the whole dataset. Once it does not, a row costs dozens of page
    faults, each waiting for the disk by itself: three runs side by side on a
    13 GB dataset, with 0.3 GB of memory left for the cache, caused 21,000 to
    48,000 page reads per second. One read per row leaves the caching to the
    system and does not depend on it: a single run then reads 98 MB per second
    for about 39 steps per second, with the same 2.3 GB of memory available.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        mapped = np.load(self.path, mmap_mode="r")
        self.shape, self.dtype, self._offset = mapped.shape, mapped.dtype, int(mapped.offset)
        del mapped
        self._row_bytes = int(np.prod(self.shape[1:], dtype=np.int64)) * self.dtype.itemsize
        self._file = None

    def __len__(self) -> int:
        return int(self.shape[0])

    def __getitem__(self, position: int) -> np.ndarray:
        position = int(position)
        if not 0 <= position < self.shape[0]:
            raise IndexError(f"row {position} of {self.shape[0]} in {self.path.name}")
        if self._file is None:
            self._file = open(self.path, "rb", buffering=0)
        row = np.empty(self.shape[1:], dtype=self.dtype)
        self._file.seek(self._offset + position * self._row_bytes)
        if self._file.readinto(memoryview(row).cast("B")) != self._row_bytes:
            raise OSError(f"{self.path} ends before row {position}")
        return row

    def __getstate__(self) -> dict:
        # A file handle does not survive pickling; a copy in another process opens its own.
        return {**self.__dict__, "_file": None}


def open_packed_arrays(data_dir: str | Path) -> dict[str, PackedRows] | None:
    """Open the packed arrays of a dataset, or return None when there are none to trust.

    The arrays are bound to the manifest they were packed from; after a rebuild
    of the dataset they are ignored until `pack-bev-pairs` is run again.
    """
    data_dir = Path(data_dir)
    index_path = data_dir / PACKED_DIR / PACKED_INDEX
    if not index_path.exists():
        return None
    index = json.loads(index_path.read_text())
    if index.get("manifest_sha1") != _manifest_digest(data_dir):
        print(f"Ignoring {index_path.parent}: it was packed from another manifest. Run pack-bev-pairs again.")
        return None
    return {key: PackedRows(data_dir / PACKED_DIR / f"{key}.npy") for key in index["keys"]}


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

    Three switches use the extra masks of `build-proposal-bev-pairs`; each can
    be set by itself, so the effect of one can be measured on one dataset:

    - `hard_negatives` (on by default): columns of `hard_negative_mask` are
      negative and get loss, and samples of the kind `hard_negative` are used.
      Switched off, the mask is not read and those samples are left out.
    - `noise_negatives`: a column that differs from the clean world only by
      natural noise is negative instead of ignored. It needs `significant_mask`.
    - `structure_channel`: `structure_mask` is appended as one more input
      channel, the boxes of generated structure pieces.

    `exclude_tags` leaves out the samples whose manifest entry carries one of
    these `tags`. A dataset merged from several sources marks its samples that
    way, so that runs with and without one source can share one set of packed
    arrays and differ in nothing else.

    `hard_negative_weight` is what a column of `hard_negative_mask` counts for
    in the loss, written into `loss_mask` in place of 1. With the positive
    weight of 4 that `train-bev-pairs` uses, a kind of object that is a build
    one time in seven is marked at threshold 0.4; a weight of 4 here makes a
    confirmed false positive count as much as a build. Metrics only ask
    whether `loss_mask` is above zero, so they stay unweighted.
    """

    def __init__(
        self,
        data_dir: str | Path,
        target_mode: TargetMode = "combined",
        feature_mode: FeatureMode = TARGET_FEATURE_MODE,
        min_proposal_voxels: int = 0,
        hard_negatives: bool = True,
        noise_negatives: bool = False,
        structure_channel: bool = False,
        exclude_tags: Iterable[str] = (),
        hard_negative_weight: float = 1.0,
    ):
        self.data_dir = Path(data_dir)
        self.target_mode = target_mode
        self.feature_mode = validate_feature_mode(feature_mode)
        self.min_proposal_voxels = int(min_proposal_voxels)
        self.hard_negatives = bool(hard_negatives)
        self.hard_negative_weight = float(hard_negative_weight)
        if self.hard_negative_weight <= 0:
            raise ValueError("hard_negative_weight must be above zero; use hard_negatives=False to leave them out")
        if self.hard_negative_weight != 1.0 and not self.hard_negatives:
            raise ValueError("hard_negative_weight needs hard_negatives")
        self.noise_negatives = bool(noise_negatives)
        self.structure_channel = bool(structure_channel)
        self.exclude_tags = sorted(set(exclude_tags))

        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No manifest.json in {self.data_dir}")
        self.manifest = json.loads(manifest_path.read_text())
        # Row of each kept sample in the packed arrays, which follow the full manifest.
        self._positions = list(range(len(self.manifest)))
        if not self.hard_negatives or self.exclude_tags:
            excluded = set(self.exclude_tags)
            self._positions = [
                position for position, entry in enumerate(self.manifest)
                if (self.hard_negatives or entry.get("kind") != SAMPLE_KIND_HARD_NEGATIVE)
                and not excluded.intersection(entry.get("tags") or ())
            ]
            self.manifest = [self.manifest[position] for position in self._positions]
        if not self.manifest:
            raise ValueError(f"No paired BEV samples listed in {manifest_path}")
        self._packed = open_packed_arrays(self.data_dir)

        config_path = self.data_dir / "config.json"
        self.config = json.loads(config_path.read_text()) if config_path.exists() else {}
        self.source_feature_names = self.config.get("feature_names", PAIRED_FEATURE_NAMES)
        self.has_proposal_voxels = bool(self.config.get("proposal_voxels"))
        if self.min_proposal_voxels > 0 and not self.has_proposal_voxels:
            raise ValueError(
                f"min_proposal_voxels needs per-column proposal sizes, but {self.data_dir} has none. "
                "Rebuild it with build-proposal-bev-pairs."
            )
        if self.noise_negatives and not self.config.get("significant_mask"):
            raise ValueError(
                f"noise_negatives needs the significant_mask arrays, but {self.data_dir} has none. "
                "Rebuild it with build-proposal-bev-pairs."
            )
        if self.noise_negatives and self.target_mode != "label":
            raise ValueError("noise_negatives only makes sense with target_mode='label'")
        if self.structure_channel and not self.config.get("structure_mask"):
            raise ValueError(
                f"structure_channel needs the structure_mask arrays, but {self.data_dir} has none. "
                "Rebuild it with build-proposal-bev-pairs --structures."
            )
        if self.structure_channel and self.feature_mode != TARGET_FEATURE_MODE:
            raise ValueError("structure_channel is only available with feature_mode='target'")
        # Version 3 keeps the counts per block kind beside the sixteen channels.
        self.kind_features = feature_version_of(self.config) >= KIND_FEATURE_VERSION
        if self.kind_features and self.feature_mode != TARGET_FEATURE_MODE:
            raise ValueError("feature version 3 is only available with feature_mode='target'")
        self.window_height = int((self.config.get("tile_shape") or [64, 64, 64])[1])
        self.feature_names = self._feature_names_for_training()

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict:
        entry = self.manifest[idx]
        if self._packed is not None:
            position = self._positions[idx]
            data = {key: array[position] for key, array in self._packed.items()}
        else:
            data = np.load(self.data_dir / entry["file"])
        features = self._select_features(data["features"].astype(np.float32, copy=False))
        if self.kind_features:
            features = np.concatenate([features, kind_channels(data["kind_counts"], self.window_height)], axis=0)
        if self.structure_channel:
            features = np.concatenate([features, data["structure_mask"].astype(np.float32)[None]], axis=0)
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
        if self.noise_negatives:
            # Changed, in no proposal of any size, and nothing in it a player could have done.
            noise_only = (
                data["weak_mask"].astype(bool)
                & ~data["significant_mask"].astype(bool)
                & ~data["label_mask"].astype(bool)
            )
            loss_mask[noise_only] = 1.0
        if self.hard_negatives and "hard_negative_mask" in data:
            # Last, so a confirmed false positive stays negative even inside a small proposal.
            hard_negative = data["hard_negative_mask"].astype(bool)
            mask[hard_negative] = 0.0
            loss_mask[hard_negative] = self.hard_negative_weight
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

        if self.hard_negatives and "hard_negative_mask" in data:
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
        names = feature_names_for_version(feature_version_of(self.config))
        return names + ([STRUCTURE_FEATURE_NAME] if self.structure_channel else [])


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
    hard_negatives: bool = True,
    noise_negatives: bool = False,
    structure_channel: bool = False,
    exclude_tags: Iterable[str] = (),
    hard_negative_weight: float = 1.0,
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
    on_gpu = str(device).startswith("cuda")
    if on_gpu:
        # Every batch has the same shape, so the fastest convolution algorithm can be picked once.
        torch.backends.cudnn.benchmark = True

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_mode = validate_feature_mode(feature_mode)
    dataset = PairedBEVDataset(
        data_dir,
        target_mode=target_mode,
        feature_mode=feature_mode,
        min_proposal_voxels=min_proposal_voxels,
        hard_negatives=hard_negatives,
        noise_negatives=noise_negatives,
        structure_channel=structure_channel,
        exclude_tags=exclude_tags,
        hard_negative_weight=hard_negative_weight,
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
        pin_memory=on_gpu,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=on_gpu,
    ) if val_indices else None
    if dataset._packed is None:
        print(f"Reading one .npz per sample; run pack-bev-pairs on {data_dir} to train several times faster")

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
        # Redirected to a file, the output is block buffered; without this a run looks dead until it ends.
        print(msg, flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)

    model_path = output_dir / "bev_unet.pt"
    torch.save(model.state_dict(), model_path)

    source_config = dataset.config
    config = {
        "architecture": "paired_bev_unet",
        "feature_mode": feature_mode,
        "feature_version": feature_version_of(source_config),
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
        "hard_negatives": bool(hard_negatives),
        "hard_negative_weight": dataset.hard_negative_weight,
        "noise_negatives": bool(noise_negatives),
        "structure_channel": bool(structure_channel),
        "exclude_tags": dataset.exclude_tags,
        "seed": seed,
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
    batches = 0
    # Summed on the device and read once per epoch: reading a value back after every step makes
    # the CPU wait for the GPU instead of preparing the next batch.
    total_loss = torch.zeros((), device=device)
    counts = torch.zeros(3, dtype=torch.long, device=device)

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            features = batch["features"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            loss_mask = batch.get("loss_mask")
            if loss_mask is not None:
                loss_mask = loss_mask.to(device, non_blocking=True)
            logits = model(features)
            loss = segmentation_loss(logits, mask, pos_weight=pos_weight, loss_mask=loss_mask)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.detach()
            batches += 1
            counts += _confusion_tensor(logits, mask, loss_mask=loss_mask)

    tp, fp, fn = (int(value) for value in counts.tolist())
    metrics = _segmentation_metrics(tp=tp, fp=fp, fn=fn)
    metrics["loss"] = float(total_loss.item()) / max(batches, 1)
    return metrics


def _confusion_tensor(
    logits: torch.Tensor,
    target: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    threshold: float = 0.5,
) -> torch.Tensor:
    """`[tp, fp, fn]` as a tensor on the device of `logits`."""
    with torch.no_grad():
        pred = torch.sigmoid(logits) >= threshold
        truth = target >= 0.5
        valid = torch.ones_like(truth, dtype=torch.bool) if loss_mask is None else loss_mask > 0
        pred = pred & valid
        truth = truth & valid
        return torch.stack([(pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()])


def _confusion_counts(
    logits: torch.Tensor,
    target: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    threshold: float = 0.5,
) -> tuple[int, int, int]:
    tp, fp, fn = _confusion_tensor(logits, target, loss_mask=loss_mask, threshold=threshold).tolist()
    return int(tp), int(fp), int(fn)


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
