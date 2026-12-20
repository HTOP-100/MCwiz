"""Dataset, training, and tile-level evaluation of the voxel model, the second detector stage.

The data are the tiles written in the format `mcwiz_voxel_tiles_v1`: one
compressed `.npz` per tile with the arrays `kinds` and `labels` (both shaped
`(X, Y, Z)`, a core plus a margin of context on every side) and `marked` (the
columns of the core that the first stage marked), a `manifest.json` listing
the tiles, and a `config.json` naming the vocabulary, the core shape, and the
margin.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from mcwiz_data.detection.kind_vocabulary import alias_table, compatible_vocabularies
from mcwiz_data.detection.train_bev_pairs import (
    _split_indices_by_named_regions,
    _split_indices_by_region,
    normalize_region_name,
)
from mcwiz_data.detection.voxel_model import (
    AIR_INDEX,
    CLASS_GENERATED,
    CLASS_NATURAL,
    CLASS_PLAYER,
    DEFAULT_CLASS_WEIGHTS,
    OTHER_INDEX,
    VOXEL_CLASSES,
    VoxelUNet,
    core_view,
    scored_voxels,
    voxel_loss,
)


VOXEL_TILES_FORMAT = "mcwiz_voxel_tiles_v1"
ARCHITECTURE = "voxel_unet"
MODEL_FILE = "voxel_unet.pt"
EVAL_FILE = "eval_voxel_tiles.json"
# The model keeps a tile when it calls at least this many of its blocks player.
TILE_KEEP_THRESHOLDS = (1, 2, 4, 8, 16, 32)
# Lower bounds of the build-size buckets above the smallest one, in player voxels of the core.
BUILD_SIZE_BOUNDS = (16, 64, 256, 1024)
# Abundant underground or trivial single-chest structures excluded from rare-structure oversampling.
OVERSAMPLE_EXCLUDED_STRUCTURES = frozenset({"mineshaft", "buried_treasure"})
# Geometry gate for material-naturalization augmentation: only true 3D structures are
# naturalized, never flat floors, thin ground-hugging roads, or small block-only builds
# that would turn into ambiguous natural terrain if their materials were replaced.
# A build qualifies either by volumetric/walled thickness (`voxels / footprint >= 2.5`)
# OR by being a 3D hollow shell suspended over air (terraformed mountains, domes,
# curved roofs: thickness 1-2, vertical p90-p10 >= 5, and >= 35% of voxels over air).
NATURALIZE_MIN_VOXELS = 500
NATURALIZE_MIN_HEIGHT = 6
NATURALIZE_MIN_FOOTPRINT = 6
NATURALIZE_MIN_THICKNESS = 2.5
NATURALIZE_MIN_SHELL_Y_SPREAD = 5.0
NATURALIZE_MIN_AIR_BELOW_SHARE = 0.35
NATURALIZE_MIN_AIR_EXPOSED = 150
NATURALIZE_MODES: tuple[str, ...] = ("monolith", "capped", "patches", "hybrid")
# Favor hybrid (crafted anchors remain) over 100%-natural modes to avoid false positives on wild terrain.
NATURALIZE_MODE_WEIGHTS: tuple[float, ...] = (0.15, 0.15, 0.15, 0.55)
# A terrain block belongs in a palette as soon as the model is shown it as nature. Measured on
# voxel_v3 (2026-11-27, `material_transfer.py`): a build of strong geometry rebuilt in one material
# keeps 93% of its blocks as a player's for the materials listed here and 66% for natural ones that
# are not, down to 9% for ice and 33% for red sand; shape alone does not carry over to a material
# the model knows only as nature. A kind the vocabulary lacks is left out of its palette: under
# a vocabulary from before 26.2 the sulfur palette is one more palette of plain rock.
NATURALIZE_PALETTES: tuple[tuple[str, ...], ...] = (
    ("stone", "andesite", "tuff", "gravel", "diorite", "cobblestone", "calcite", "deepslate"),
    ("stone", "dirt", "grass_block", "andesite", "gravel", "coarse_dirt", "moss_block"),
    ("deepslate", "tuff", "stone", "andesite", "basalt"),
    ("sandstone", "sand", "terracotta", "stone", "red_sandstone", "red_sand"),
    ("snow_block", "stone", "andesite", "packed_ice", "ice", "blue_ice", "diorite"),
    ("sulfur", "cinnabar", "potent_sulfur", "stone", "deepslate"),
    ("pale_moss_block", "stone", "dirt", "grass_block", "moss_block", "coarse_dirt"),
)
# (top_cap, body, optional_subsurface_under_cap) for capped-terraform naturalization.
NATURALIZE_CAPPED_PAIRS: tuple[tuple[str, str, str | None], ...] = (
    ("grass_block", "stone", "dirt"),
    ("grass_block", "dirt", None),
    ("snow_block", "stone", "andesite"),
    ("moss_block", "stone", "tuff"),
    ("sand", "sandstone", None),
    ("pale_moss_block", "stone", "dirt"),
    ("red_sand", "red_sandstone", None),
)


def _build_natural_palettes(vocab: Sequence[str]) -> list[list[int]]:
    """Vocabulary index lists for each natural-terrain palette with at least 2 present kinds."""
    index = {kind: i for i, kind in enumerate(vocab)}
    palettes = []
    for names in NATURALIZE_PALETTES:
        ids = [index[name] for name in names if name in index]
        if len(ids) >= 2:
            palettes.append(ids)
    return palettes


def _build_capped_palettes(vocab: Sequence[str]) -> list[tuple[int, int, int | None]]:
    """Vocabulary index tuples `(cap_id, body_id, sub_id)` for capped-terraform naturalization."""
    index = {kind: i for i, kind in enumerate(vocab)}
    pairs: list[tuple[int, int, int | None]] = []
    for cap, body, sub in NATURALIZE_CAPPED_PAIRS:
        if cap in index and body in index:
            sub_id = index[sub] if (sub is not None and sub in index) else None
            pairs.append((index[cap], index[body], sub_id))
    return pairs


def _is_geometrically_strong_build(kinds: np.ndarray, labels: np.ndarray, margin: int) -> bool:
    """True when the tile's player blocks form a substantial 3D structure or hollow 3D shell."""
    if margin > 0:
        core_slice = (slice(margin, -margin),) * 3
        core_player = labels[core_slice] == CLASS_PLAYER
    else:
        core_player = labels == CLASS_PLAYER
    count = int(core_player.sum())
    if count < NATURALIZE_MIN_VOXELS:
        return False
    xs, ys, zs = np.nonzero(core_player)
    if (
        int(xs.max() - xs.min()) + 1 < NATURALIZE_MIN_FOOTPRINT
        or int(ys.max() - ys.min()) + 1 < NATURALIZE_MIN_HEIGHT
        or int(zs.max() - zs.min()) + 1 < NATURALIZE_MIN_FOOTPRINT
    ):
        return False
    air = kinds == AIR_INDEX
    footprint = int(core_player.any(axis=1).sum())
    is_thick = (count / max(footprint, 1)) >= NATURALIZE_MIN_THICKNESS
    if not is_thick:
        # Thin 1-2 block hollow shells (terraformed mountains, domes, curved roofs) qualify
        # only when their bulk spans meaningful height (killing flat floors + poles) AND
        # a large share sits over air (killing sloped roads/carpets draped on solid ground).
        y_spread = float(np.percentile(ys, 90) - np.percentile(ys, 10))
        if y_spread < NATURALIZE_MIN_SHELL_Y_SPREAD:
            return False
        if margin > 0:
            air_below = air[margin:-margin, margin - 1 : -margin - 1, margin:-margin]
        else:
            air_below = np.zeros_like(core_player)
            air_below[:, 1:, :] = air[:, :-1, :]
        if int((core_player & air_below).sum()) / count < NATURALIZE_MIN_AIR_BELOW_SHARE:
            return False
    # Require a meaningful visible surface or hollow interior adjacent to air.
    air_adj = np.zeros_like(air)
    air_adj[1:, :, :] |= air[:-1, :, :]
    air_adj[:-1, :, :] |= air[1:, :, :]
    air_adj[:, 1:, :] |= air[:, :-1, :]
    air_adj[:, :-1, :] |= air[:, 1:, :]
    air_adj[:, :, 1:] |= air[:, :, :-1]
    air_adj[:, :, :-1] |= air[:, :, 1:]
    core_air_adj = air_adj[core_slice] if margin > 0 else air_adj
    return int((core_player & core_air_adj).sum()) >= NATURALIZE_MIN_AIR_EXPOSED


def _pick_naturalize_mode() -> str:
    """Weighted draw over `NATURALIZE_MODES` using `torch.rand` so DataLoader worker seeding applies."""
    draw = float(torch.rand(()).item())
    acc = 0.0
    for mode, weight in zip(NATURALIZE_MODES, NATURALIZE_MODE_WEIGHTS):
        acc += weight
        if draw < acc:
            return mode
    return NATURALIZE_MODES[-1]


def _naturalize_player_materials(
    kinds: np.ndarray,
    labels: np.ndarray,
    margin: int,
    palettes: Sequence[Sequence[int]],
    capped_palettes: Sequence[tuple[int, int, int | None]] = (),
    mode: str | None = None,
) -> np.ndarray:
    """Remap player block kinds into natural terrain on geometrically strong 3D builds.

    Only solid voxels labelled `CLASS_PLAYER` are remapped; natural and generated blocks
    stay untouched, and `labels` are unchanged. Four low-entropy regimes prevent the model
    from cheating on salt-and-pepper noise (weighted 55% hybrid, 15% each pure-natural):
    - `monolith`: single natural block (pure geometry, zero material entropy);
    - `capped`: terrain body + top surface cap where `y + 1 == air` (terraformed mountains);
    - `patches`: coarse 3D veins (~8-10 block scale) of 2-3 cohesive natural blocks;
    - `hybrid`: consistent `src_kind -> dst_kind` remap of 50-80% of player block kinds.
    """
    if not palettes or not _is_geometrically_strong_build(kinds, labels, margin):
        return kinds
    player_mask = (labels == CLASS_PLAYER) & (kinds != AIR_INDEX)
    if not player_mask.any():
        return kinds

    chosen_mode = mode if mode is not None else _pick_naturalize_mode()
    if chosen_mode == "capped" and not capped_palettes:
        chosen_mode = "monolith"

    out = kinds.copy()
    if chosen_mode == "monolith":
        palette = palettes[int(torch.randint(len(palettes), ()).item())]
        dst_kind = palette[int(torch.randint(len(palette), ()).item())]
        out[player_mask] = dst_kind
        return out

    if chosen_mode == "capped":
        cap_id, body_id, sub_id = capped_palettes[int(torch.randint(len(capped_palettes), ()).item())]
        air = kinds == AIR_INDEX
        air_above = np.zeros_like(air)
        air_above[:, :-1, :] = air[:, 1:, :]
        cap_mask = player_mask & air_above
        out[player_mask] = body_id
        if sub_id is not None:
            below_cap = np.zeros_like(cap_mask)
            below_cap[:, :-1, :] = cap_mask[:, 1:, :]
            out[player_mask & below_cap & ~cap_mask] = sub_id
        out[cap_mask] = cap_id
        return out

    if chosen_mode == "patches":
        palette = palettes[int(torch.randint(len(palettes), ()).item())]
        n_kinds = min(len(palette), 2 + int(torch.randint(2, ()).item()))  # 2 or 3 cohesive blocks
        perm = torch.randperm(len(palette)).tolist()[:n_kinds]
        chosen_dsts = [palette[i] for i in perm]
        coarse_shape = tuple(max(3, side // 10) for side in kinds.shape)
        coarse = torch.rand((1, 1, *coarse_shape), dtype=torch.float32)
        field = F.interpolate(coarse, size=kinds.shape, mode="trilinear", align_corners=False)[0, 0].numpy()
        vals = field[player_mask]
        edges = np.quantile(vals, np.linspace(0.0, 1.0, n_kinds + 1)[1:-1])
        band_idx = np.digitize(vals, edges)
        remapped = np.empty_like(vals, dtype=out.dtype)
        for i, dst_kind in enumerate(chosen_dsts):
            remapped[band_idx == i] = dst_kind
        out[player_mask] = remapped
        return out

    # Default / "hybrid": consistent src_kind -> dst_kind remap of 50-80% of unique player kinds.
    unique_kinds = [int(k) for k in np.unique(kinds[player_mask])]
    palette = palettes[int(torch.randint(len(palettes), ()).item())]
    if len(unique_kinds) <= 2:
        chosen_kinds = unique_kinds
    else:
        frac = 0.5 + 0.3 * float(torch.rand(()).item())
        keep_n = max(1, min(len(unique_kinds), int(round(len(unique_kinds) * frac))))
        perm = torch.randperm(len(unique_kinds)).tolist()[:keep_n]
        chosen_kinds = [unique_kinds[i] for i in perm]
    for src_kind in chosen_kinds:
        dst_kind = palette[int(torch.randint(len(palette), ()).item())]
        out[player_mask & (kinds == src_kind)] = dst_kind
    return out


class VoxelTileDataset(Dataset):
    """Tiles of a `mcwiz_voxel_tiles_v1` dataset.

    An item is a dict of `kinds` and `labels`, both int64 tensors of the full
    tile shape (core plus margin), `world_y` (the world Y of voxel index 0 of
    the padded tile), and `index`, the position of the tile in `self.manifest`.
    Every access opens the tile's `.npz`, inflates it, and closes it again. That
    costs a few milliseconds per tile, which is why the trainer reads with
    DataLoader workers; the dataset therefore holds no open file handle and
    pickles into a spawned worker process.

    `augment` turns a tile by a random multiple of 90 degrees about the vertical
    axis and mirrors it in X half of the time, kinds and labels alike. Block
    kinds carry only horizontal-invariant signals, so the result is a tile that
    could exist. Y is never flipped: up and down are not interchangeable in a
    world.

    `naturalize_prob` (when > 0) probabilistically remaps the block kinds of
    geometrically strong 3D player builds into natural terrain palettes so the
    network learns 3D structure (hollow faces, statues, walls) instead of
    relying solely on crafted materials.

    `exclude_tags` leaves out the tiles whose manifest entry carries one of
    these `tags`.
    """

    def __init__(
        self,
        data_dir: str | Path,
        exclude_tags: Iterable[str] = (),
        augment: bool = False,
        naturalize_prob: float = 0.0,
        kind_aliases: Mapping[str, str] | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.augment = bool(augment)
        self.naturalize_prob = float(naturalize_prob)
        self.exclude_tags = sorted(set(exclude_tags))
        self.kind_aliases = dict(kind_aliases or {})

        config_path = self.data_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"No config.json in {self.data_dir}")
        self.config = json.loads(config_path.read_text())
        if self.config.get("format") != VOXEL_TILES_FORMAT:
            raise ValueError(
                f"{self.data_dir} has format {self.config.get('format')!r}, expected {VOXEL_TILES_FORMAT!r}"
            )
        if tuple(self.config.get("classes") or ()) != VOXEL_CLASSES:
            raise ValueError(f"{self.data_dir} has classes {self.config.get('classes')}, expected {list(VOXEL_CLASSES)}")
        if int(self.config.get("air_index", AIR_INDEX)) != AIR_INDEX or int(
            self.config.get("other_index", OTHER_INDEX)
        ) != OTHER_INDEX:
            raise ValueError(f"{self.data_dir} must keep air at index {AIR_INDEX} and other at {OTHER_INDEX}")
        self.vocab = [str(name) for name in self.config["vocab"]]
        # Tiles keep the kinds of the world they were cut from; a model trained with aliases
        # reads `chain` as `iron_chain`, so the indices are mapped as a tile is loaded.
        self._kind_remap = alias_table(self.vocab, self.kind_aliases)
        self._natural_palettes = _build_natural_palettes(self.vocab)
        self._capped_palettes = _build_capped_palettes(self.vocab)
        self.margin = int(self.config["margin"])
        self.core_shape = tuple(int(side) for side in self.config["core_shape"])
        self.tile_shape = tuple(side + 2 * self.margin for side in self.core_shape)

        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No manifest.json in {self.data_dir}")
        excluded = set(self.exclude_tags)
        self.manifest = [
            entry for entry in json.loads(manifest_path.read_text())
            if not excluded.intersection(entry.get("tags") or ())
        ]
        if not self.manifest:
            raise ValueError(f"No voxel tiles listed in {manifest_path}")

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict:
        entry = self.manifest[idx]
        with np.load(self.data_dir / entry["file"]) as data:
            kinds = data["kinds"]
            labels = data["labels"]
        if kinds.shape != self.tile_shape or labels.shape != self.tile_shape:
            raise ValueError(
                f"{entry['file']}: kinds {kinds.shape} and labels {labels.shape}, expected {self.tile_shape}"
            )
        if self._kind_remap is not None:
            # A tile cut with a longer vocabulary than this dataset's config names holds indices the table lacks.
            kinds = np.where(kinds < self._kind_remap.size, self._kind_remap[np.minimum(kinds, self._kind_remap.size - 1)], kinds)
        if self.augment:
            kinds, labels = _augment(kinds, labels)
        if self.naturalize_prob > 0.0 and self._natural_palettes:
            listed_player = entry.get("player_voxels")
            if listed_player is None or int(listed_player) >= NATURALIZE_MIN_VOXELS:
                if float(torch.rand(()).item()) < self.naturalize_prob:
                    kinds = _naturalize_player_materials(
                        kinds, labels, self.margin, self._natural_palettes, self._capped_palettes,
                    )
        return {
            "kinds": torch.from_numpy(np.ascontiguousarray(kinds, dtype=np.int64)),
            "labels": torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64)),
            "world_y": int(entry.get("world_y", 0)) - self.margin,
            "index": idx,
        }


def _augment(kinds: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same random quarter turns about Y and the same random mirror in X for both arrays."""
    # Drawn from torch, which the DataLoader seeds per worker from its own generator.
    if kinds.shape[0] == kinds.shape[2]:
        turns = int(torch.randint(4, ()).item())
    else:
        # A quarter turn swaps X and Z, which only keeps the shape of a tile that is square from above.
        turns = 2 * int(torch.randint(2, ()).item())
    mirror = bool(torch.randint(2, ()).item())
    turned = []
    for array in (kinds, labels):
        array = np.rot90(array, turns, axes=(0, 2))
        if mirror:
            array = array[::-1]
        turned.append(array)
    return turned[0], turned[1]


def _structure_sample_weights(
    manifest: Sequence[dict],
    train_indices: Sequence[int],
    target_per_kind: int,
    max_weight: float = 15.0,
) -> tuple[list[float], dict[str, dict]]:
    """Per-tile sampling weights that upsample rare/surface vanilla structures up to `target_per_kind`."""
    n = len(train_indices)
    if target_per_kind <= 0 or n == 0:
        return [1.0] * n, {}
    max_w = max(float(max_weight), 1.0)
    counts: dict[str, int] = {}
    tile_kinds: list[list[str]] = []
    for idx in train_indices:
        entry = manifest[idx]
        if int(entry.get("generated_voxels") or 0) <= 0:
            tile_kinds.append([])
            continue
        kinds = [k for k in (entry.get("structure_kinds") or ()) if k not in OVERSAMPLE_EXCLUDED_STRUCTURES]
        tile_kinds.append(kinds)
        for k in kinds:
            counts[k] = counts.get(k, 0) + 1
    weights: list[float] = []
    for kinds in tile_kinds:
        if not kinds:
            weights.append(1.0)
        else:
            w = max(min(max_w, max(1.0, float(target_per_kind) / counts[k])) for k in kinds)
            weights.append(float(w))
    total_w = sum(weights) or 1.0
    stats: dict[str, dict] = {}
    for k in sorted(counts):
        kind_w_sum = sum(w for w, kinds in zip(weights, tile_kinds) if k in kinds)
        stats[k] = {
            "tiles": counts[k],
            "weight": round(min(max_w, max(1.0, float(target_per_kind) / counts[k])), 2),
            "expected_draws_per_epoch": round(kind_w_sum * n / total_w, 1),
        }
    return weights, stats


def train_voxel(
    data_dir: str | Path,
    output_dir: str | Path,
    epochs: int = 20,
    batch_size: int = 4,
    lr: float = 1e-3,
    base_channels: int = 16,
    embed_dim: int = 16,
    class_weights: Sequence[float] = DEFAULT_CLASS_WEIGHTS,
    val_regions: Iterable[str] | None = None,
    val_ratio: float = 0.15,
    seed: int = 42,
    device: str = "auto",
    num_workers: int = 0,
    amp: bool = True,
    exclude_tags: Iterable[str] = (),
    max_samples: int | None = None,
    use_world_y: bool = True,
    dilated_bottleneck: bool = True,
    naturalize_prob: float = 0.1,
    generated_dice_weight: float = 1.0,
    structure_oversample_target: int = 0,
    structure_oversample_max_weight: float = 15.0,
    tag_weights: Mapping[str, float] | None = None,
    init_from: str | Path | None = None,
    kind_aliases: Mapping[str, str] | None = None,
) -> dict:
    """Train `VoxelUNet` on a voxel tile dataset and keep the epoch with the best player IoU.

    `kind_aliases` (old kind to new kind, e.g. `voxel_tiles.KIND_ALIASES`) makes
    the model read a block under one name whatever game version saved it. They
    are written to `config.json`, and serving and evaluation apply the same ones.

    Validation holds out whole Anvil regions: the named `val_regions`, or a
    seeded draw of regions covering about `val_ratio` of the tiles. The score
    that picks the epoch is the IoU of the player class over the scored voxels
    of the validation tiles, or of the training tiles when there are none.
    `max_samples` trains on a seeded subset of the tiles, for smoke tests.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    on_gpu = str(device).startswith("cuda")
    if on_gpu:
        # Every batch has the same shape, so the fastest convolution algorithm can be picked once.
        torch.backends.cudnn.benchmark = True
    use_amp = bool(amp) and on_gpu
    torch.manual_seed(seed)

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = VoxelTileDataset(
        data_dir, exclude_tags=exclude_tags, augment=True, naturalize_prob=naturalize_prob,
        kind_aliases=kind_aliases,
    )
    val_dataset = copy.copy(train_dataset)
    val_dataset.augment = False
    val_dataset.naturalize_prob = 0.0

    positions = list(range(len(train_dataset)))
    if max_samples is not None and int(max_samples) < len(positions):
        chosen = np.random.default_rng(seed).choice(len(positions), size=int(max_samples), replace=False)
        positions = sorted(int(position) for position in chosen)
    manifest = [train_dataset.manifest[position] for position in positions]
    train_part, val_part, held_out = _split_tiles(manifest, val_regions=val_regions, val_ratio=val_ratio, seed=seed)
    train_indices = [positions[index] for index in train_part]
    val_indices = [positions[index] for index in val_part]
    if not train_indices:
        raise ValueError("No training tiles are left after the validation split")

    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": on_gpu,
        # Starting a worker on Windows means importing torch again, seconds per worker and epoch.
        "persistent_workers": num_workers > 0,
    }
    sample_weights, oversample_stats = _structure_sample_weights(
        train_dataset.manifest,
        train_indices,
        target_per_kind=int(structure_oversample_target),
        max_weight=float(structure_oversample_max_weight),
    )
    normalized_tag_weights = {str(k): float(v) for k, v in (tag_weights or {}).items() if float(v) > 0}
    tag_oversample_stats: dict[str, dict] = {}
    if normalized_tag_weights:
        tag_counts: dict[str, int] = {}
        for pos, idx in enumerate(train_indices):
            entry_tags = train_dataset.manifest[idx].get("tags") or ()
            for t in entry_tags:
                if t in normalized_tag_weights:
                    tag_counts[t] = tag_counts.get(t, 0) + 1
                    sample_weights[pos] = max(sample_weights[pos], normalized_tag_weights[t])
        total_w = sum(sample_weights) or 1.0
        n_train = len(train_indices)
        for t in sorted(tag_counts):
            t_w_sum = sum(
                w for w, idx in zip(sample_weights, train_indices)
                if t in (train_dataset.manifest[idx].get("tags") or ())
            )
            tag_oversample_stats[t] = {
                "tiles": tag_counts[t],
                "weight": round(normalized_tag_weights[t], 2),
                "expected_draws_per_epoch": round(t_w_sum * n_train / total_w, 1),
            }
        if tag_oversample_stats:
            summary = ", ".join(
                f"{t}:{info['tiles']}x{info['weight']}->{info['expected_draws_per_epoch']:.0f}"
                for t, info in tag_oversample_stats.items()
            )
            print(f"Tag oversampling: {summary}", flush=True)

    use_oversample = any(w != 1.0 for w in sample_weights)
    if use_oversample:
        sampler = WeightedRandomSampler(
            torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_indices),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )
        boosted = [
            f"{k}:{info['tiles']}x{info['weight']}->{info['expected_draws_per_epoch']:.0f}"
            for k, info in oversample_stats.items()
            if info["weight"] > 1.0
        ]
        if boosted:
            print(
                f"Structure oversampling (target={structure_oversample_target}, max_w={structure_oversample_max_weight}): "
                + ", ".join(boosted),
                flush=True,
            )
        train_loader = DataLoader(Subset(train_dataset, train_indices), sampler=sampler, **loader_options)
    else:
        train_loader = DataLoader(
            Subset(train_dataset, train_indices),
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
            **loader_options,
        )
    val_loader = DataLoader(Subset(val_dataset, val_indices), shuffle=False, **loader_options) if val_indices else None

    model = VoxelUNet(
        vocab_size=train_dataset.vocab_size,
        embed_dim=embed_dim,
        base_channels=base_channels,
        classes=len(VOXEL_CLASSES),
        use_world_y=use_world_y,
        dilated_bottleneck=dilated_bottleneck,
    ).to(device)
    if init_from is not None:
        init_dir = Path(init_from)
        init_cfg_path = init_dir / "config.json"
        init_weights_path = init_dir / MODEL_FILE
        if not init_cfg_path.exists() or not init_weights_path.exists():
            raise FileNotFoundError(f"init_from directory {init_dir} must contain config.json and {MODEL_FILE}")
        init_cfg = json.loads(init_cfg_path.read_text())
        if init_cfg.get("architecture") != ARCHITECTURE:
            raise ValueError(f"init_from architecture {init_cfg.get('architecture')!r} != {ARCHITECTURE!r}")
        for field, expected in (
            ("embed_dim", embed_dim),
            ("base_channels", base_channels),
            ("use_world_y", bool(use_world_y)),
            ("dilated_bottleneck", bool(dilated_bottleneck)),
            ("margin", train_dataset.margin),
            ("core_shape", list(train_dataset.core_shape)),
        ):
            if init_cfg.get(field) != expected:
                raise ValueError(f"init_from {field}={init_cfg.get(field)!r} does not match {expected!r}")
        init_vocab = [str(name) for name in (init_cfg.get("vocab") or ())]
        if not compatible_vocabularies(init_vocab, train_dataset.vocab) or len(init_vocab) > len(train_dataset.vocab):
            raise ValueError("init_from vocabulary must be a prefix of (or equal to) the dataset vocabulary")
        init_state = torch.load(init_weights_path, map_location=device, weights_only=True)
        if len(init_vocab) < len(train_dataset.vocab):
            old_embed = init_state["embed.weight"]
            new_embed = model.embed.weight.detach().clone()
            new_embed[: old_embed.shape[0]] = old_embed
            init_state["embed.weight"] = new_embed
        model.load_state_dict(init_state)
        print(f"Initialized weights from {init_dir} (vocab {len(init_vocab)} -> {len(train_dataset.vocab)})", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    weights = torch.tensor([float(value) for value in class_weights], dtype=torch.float32, device=device)
    margin = train_dataset.margin

    model_path = output_dir / MODEL_FILE
    base_config = {
        "architecture": ARCHITECTURE,
        "vocab_size": train_dataset.vocab_size,
        # The index of a kind is only meaningful with this list; a model must be served with it.
        "vocab": train_dataset.vocab,
        "kind_aliases": dict(train_dataset.kind_aliases),
        "air_index": AIR_INDEX,
        "other_index": OTHER_INDEX,
        "embed_dim": embed_dim,
        "base_channels": base_channels,
        "use_world_y": bool(use_world_y),
        "dilated_bottleneck": bool(dilated_bottleneck),
        "naturalize_prob": float(naturalize_prob),
        # The kinds the augmentation rebuilt builds in; a later change of the lists shows here.
        "naturalize_kinds": sorted(
            {name for names in NATURALIZE_PALETTES for name in names if name in train_dataset.vocab}
            | {name for pair in NATURALIZE_CAPPED_PAIRS for name in pair if name and name in train_dataset.vocab}
        ) if naturalize_prob > 0 else [],
        "generated_dice_weight": float(generated_dice_weight),
        "structure_oversample_target": int(structure_oversample_target),
        "structure_oversample_max_weight": float(structure_oversample_max_weight),
        "structure_oversample_stats": oversample_stats,
        "tag_weights": normalized_tag_weights,
        "tag_oversample_stats": tag_oversample_stats,
        "init_from": str(init_from) if init_from is not None else None,
        "classes": list(VOXEL_CLASSES),
        "margin": margin,
        "core_shape": list(train_dataset.core_shape),
        "class_weights": [float(value) for value in class_weights],
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "amp": use_amp,
        "seed": seed,
        "val_ratio": val_ratio,
        "val_regions": held_out,
        "exclude_tags": train_dataset.exclude_tags,
        "max_samples": max_samples,
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
        "best_metric": "val_player_iou" if val_indices else "train_player_iou",
        "dataset_format": train_dataset.config.get("format"),
        "source_data_dir": str(data_dir),
    }

    def _write_state(save_weights: bool) -> dict:
        cfg = {
            **base_config,
            "epochs_completed": len(history),
            "best_epoch": best_epoch,
            "best_score": best_score if history else None,
            "best_metrics": best_metrics,
            "final_train_loss": history[-1]["train_loss"] if history else None,
            "final_val_loss": history[-1].get("val_loss") if history else None,
        }
        if save_weights and best_state is not None:
            tmp_model = output_dir / f"{MODEL_FILE}.tmp"
            torch.save(best_state, tmp_model)
            tmp_model.replace(model_path)
        (output_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        (output_dir / "history.json").write_text(json.dumps(history, indent=2))
        return cfg

    history = []
    best_score = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_metrics: dict[str, float] = {}
    for epoch in range(epochs):
        started = time.perf_counter()
        train_metrics = _run_voxel_epoch(
            model, train_loader, device, margin, weights, use_amp=use_amp, optimizer=optimizer, scaler=scaler,
            generated_dice_weight=float(generated_dice_weight),
        )
        val_metrics = None
        if val_loader is not None:
            val_metrics = _run_voxel_epoch(
                model, val_loader, device, margin, weights, use_amp=use_amp,
                generated_dice_weight=float(generated_dice_weight),
            )
        scheduler.step()
        seconds = time.perf_counter() - started

        row = {"epoch": epoch, **{f"train_{key}": value for key, value in train_metrics.items()}}
        if val_metrics is not None:
            row.update({f"val_{key}": value for key, value in val_metrics.items()})
        row["seconds"] = seconds
        history.append(row)

        score_metrics = val_metrics or train_metrics
        score = float(score_metrics["player_iou"])
        improved = score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            best_metrics = dict(score_metrics)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        # Persist best weights atomically and refresh config/history after every epoch so a
        # preempted or interrupted run never loses its best checkpoint.
        _write_state(save_weights=improved)

        msg = (
            f"Epoch {epoch + 1}/{epochs} - train_loss: {train_metrics['loss']:.4f} "
            f"- train_player_iou: {train_metrics['player_iou']:.4f} "
            f"- train_generated_iou: {train_metrics['generated_iou']:.4f}"
        )
        if val_metrics is not None:
            msg += (
                f" - val_loss: {val_metrics['loss']:.4f} "
                f"- val_player_iou: {val_metrics['player_iou']:.4f} "
                f"- val_generated_iou: {val_metrics['generated_iou']:.4f}"
            )
        # Redirected to a file, the output is block buffered; without this a run looks dead until it ends.
        print(f"{msg} - {seconds:.0f}s", flush=True)

    if history:
        last_path = output_dir / "voxel_unet_last.pt"
        tmp_last = output_dir / "voxel_unet_last.pt.tmp"
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, tmp_last)
        tmp_last.replace(last_path)
    if best_state is not None:
        model.load_state_dict(best_state)
    if not model_path.exists():
        torch.save(model.state_dict(), model_path)
    config = _write_state(save_weights=False)

    return {
        "final_train_loss": config["final_train_loss"],
        "final_val_loss": config["final_val_loss"],
        "best_epoch": best_epoch,
        "best_metric": config["best_metric"],
        "best_metrics": best_metrics,
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
        "val_regions": held_out,
        "model_path": str(model_path),
        "config_path": str(output_dir / "config.json"),
    }


def _split_tiles(
    manifest: list[dict],
    val_regions: Iterable[str] | None,
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int], list[str]]:
    """Training indices, validation indices, and the held-out regions; a region is never split."""
    named = list(val_regions) if val_regions is not None else []
    if named:
        return _split_indices_by_named_regions(manifest, named)
    return _split_indices_by_region(manifest, val_ratio=val_ratio, seed=seed)


def _run_voxel_epoch(
    model: VoxelUNet,
    loader: DataLoader,
    device: str,
    margin: int,
    class_weights: torch.Tensor,
    use_amp: bool,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    generated_dice_weight: float = 0.0,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    device_type = torch.device(device).type
    batches = 0
    # Summed on the device and read once per epoch: reading a value back after every step makes
    # the CPU wait for the GPU instead of preparing the next batch.
    total_loss = torch.zeros((), device=device)
    confusion = torch.zeros((len(VOXEL_CLASSES), len(VOXEL_CLASSES)), dtype=torch.long, device=device)

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            kinds = batch["kinds"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            world_y = batch["world_y"].to(device, non_blocking=True) if getattr(model, "use_world_y", False) else None
            with torch.autocast(device_type=device_type, enabled=use_amp):
                logits = model(kinds, world_y) if world_y is not None else model(kinds)
                loss = voxel_loss(
                    logits, kinds, labels, margin, class_weights, generated_dice_weight=generated_dice_weight,
                )
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.detach()
            batches += 1
            with torch.no_grad():
                predicted = core_view(logits, margin).argmax(dim=1)
                confusion += _confusion_matrix(predicted, core_view(labels, margin), scored_voxels(kinds, labels, margin))

    counts = confusion.cpu()
    return {
        "loss": float(total_loss.item()) / max(batches, 1),
        "player_iou": _class_metrics(counts, CLASS_PLAYER)["iou"],
        "generated_iou": _class_metrics(counts, CLASS_GENERATED)["iou"],
    }


def _confusion_matrix(predicted: torch.Tensor, truth: torch.Tensor, scored: torch.Tensor) -> torch.Tensor:
    """Scored voxels counted by true class (rows) and predicted class (columns).

    Built from comparisons and sums rather than boolean indexing or `bincount`,
    both of which make the CPU wait for the GPU to learn the size of a result.
    """
    classes = len(VOXEL_CLASSES)
    predicted_as = [predicted == cls for cls in range(classes)]
    return torch.stack([
        torch.stack([((truth == true_cls) & scored & predicted_as[predicted_cls]).sum() for predicted_cls in range(classes)])
        for true_cls in range(classes)
    ])


def _class_metrics(confusion: torch.Tensor | np.ndarray | list, cls: int) -> dict:
    """Counts, precision, recall, and IoU of one class; a ratio with nothing to divide by is 1.0, as in the first stage."""
    matrix = np.asarray(confusion.tolist() if isinstance(confusion, torch.Tensor) else confusion, dtype=np.int64)
    tp = int(matrix[cls, cls])
    fp = int(matrix[:, cls].sum()) - tp
    fn = int(matrix[cls, :].sum()) - tp
    return {
        "true_voxels": tp + fn,
        "predicted_voxels": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
    }


def load_voxel_model(model_dir: str | Path, device: str = "auto") -> tuple[VoxelUNet, dict, str]:
    """The trained model of `model_dir` in eval mode, its config, and the device it was put on."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError(f"{model_dir} holds a {config.get('architecture')!r} model, not {ARCHITECTURE!r}")
    model = VoxelUNet(
        vocab_size=int(config["vocab_size"]),
        embed_dim=int(config["embed_dim"]),
        base_channels=int(config["base_channels"]),
        classes=len(config["classes"]),
        use_world_y=bool(config.get("use_world_y", False)),
        dilated_bottleneck=bool(config.get("dilated_bottleneck", False)),
    )
    model.load_state_dict(torch.load(model_dir / MODEL_FILE, map_location=device, weights_only=True))
    model.to(device).eval()
    return model, config, device


def evaluate_voxel_tiles(
    data_dir: str | Path,
    model_dir: str | Path,
    regions: Iterable[str] | None = None,
    min_player_voxels: int = 3,
    batch_size: int = 4,
    device: str = "auto",
    num_workers: int = 0,
    output_path: str | Path | None = None,
) -> dict:
    """Does the voxel model reject the first stage's false tiles and keep the real builds?

    For every tile of `regions` (by default the regions the model was validated
    on; all tiles when it had none) it counts the non-air core voxels the model
    calls player. A tile is truly built when at least `min_player_voxels` of
    its non-air core voxels are labelled player. A player label on air (a
    removed block, should the builder label one so) is not counted, because the
    model is never asked about air; `player_labels_on_air` says how many there
    were. For each threshold k of `TILE_KEEP_THRESHOLDS`, "the model keeps a
    tile when it calls at least k blocks player", the report gives the share of
    false tiles rejected and of true tiles kept, also by build size, with the
    counts behind every share. The per-tile counts are kept in the report, so
    other thresholds can be tried without running the model again. Written to
    `model_dir/eval_voxel_tiles.json` unless `output_path` is given.
    """
    model, config, device = load_voxel_model(model_dir, device=device)
    data_dir = Path(data_dir)
    model_dir = Path(model_dir)
    min_player_voxels = int(min_player_voxels)
    if min_player_voxels < 1:
        raise ValueError("min_player_voxels must be at least 1")
    dataset = VoxelTileDataset(data_dir, kind_aliases=config.get("kind_aliases"))
    # A vocabulary grows by appending, so a dataset cut with a shorter or a longer list than the
    # model's means the same kind by every index both know; the model reads the rest as "other".
    if config.get("vocab") is not None and not compatible_vocabularies(config["vocab"], dataset.vocab):
        raise ValueError(f"{data_dir} uses another kind vocabulary than the one {model_dir} was trained on")
    if config.get("vocab") is not None and dataset.kind_aliases:
        dataset._kind_remap = alias_table(config["vocab"], dataset.kind_aliases)

    if regions is None:
        regions = config.get("val_regions") or []
    wanted = {normalize_region_name(str(region)) for region in regions}
    indices = [
        index for index, entry in enumerate(dataset.manifest)
        if not wanted or normalize_region_name(str(entry.get("region", ""))) in wanted
    ]
    if not indices:
        raise ValueError(f"No tiles from regions {sorted(wanted)} in {data_dir}")

    on_gpu = str(device).startswith("cuda")
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=on_gpu,
    )
    margin = dataset.margin
    confusion = torch.zeros((len(VOXEL_CLASSES), len(VOXEL_CLASSES)), dtype=torch.long, device=device)
    kind_confusions: dict[str, np.ndarray] = {}
    kind_tiles: dict[str, int] = {}
    player_labels_on_air = 0
    tiles: list[dict] = []
    with torch.no_grad():
        for batch in loader:
            kinds = batch["kinds"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            world_y = batch["world_y"].to(device, non_blocking=True) if getattr(model, "use_world_y", False) else None
            with torch.autocast(device_type=torch.device(device).type, enabled=on_gpu):
                logits = model(kinds, world_y) if world_y is not None else model(kinds)
            predicted = core_view(logits, margin).argmax(dim=1)
            core_labels = core_view(labels, margin)
            solid = core_view(kinds, margin) != AIR_INDEX
            scored = scored_voxels(kinds, labels, margin)
            confusion += _confusion_matrix(predicted, core_labels, scored)
            labelled_player = core_labels == CLASS_PLAYER
            player_labels_on_air += int((labelled_player & ~solid).sum())
            true_counts = (labelled_player & solid).sum(dim=(1, 2, 3)).tolist()
            predicted_counts = ((predicted == CLASS_PLAYER) & solid).sum(dim=(1, 2, 3)).tolist()
            batch_indices = batch["index"].tolist()
            for b_pos, (index, true_count, predicted_count) in enumerate(zip(batch_indices, true_counts, predicted_counts)):
                entry = dataset.manifest[index]
                struct_kinds = list(entry.get("structure_kinds") or ())
                if struct_kinds:
                    tile_conf = _confusion_matrix(
                        predicted[b_pos:b_pos + 1], core_labels[b_pos:b_pos + 1], scored[b_pos:b_pos + 1],
                    ).cpu().numpy()
                    for sk in struct_kinds:
                        if sk not in kind_confusions:
                            kind_confusions[sk] = np.zeros((len(VOXEL_CLASSES), len(VOXEL_CLASSES)), dtype=np.int64)
                            kind_tiles[sk] = 0
                        kind_confusions[sk] += tile_conf
                        kind_tiles[sk] += 1
                tile_row = {
                    "file": entry["file"],
                    "region": entry.get("region"),
                    "world_x": entry.get("world_x"),
                    "world_y": entry.get("world_y"),
                    "world_z": entry.get("world_z"),
                    "marked_columns": entry.get("marked_columns"),
                    "true_player_voxels": int(true_count),
                    "predicted_player_voxels": int(predicted_count),
                }
                if struct_kinds:
                    tile_row["structure_kinds"] = struct_kinds
                if entry.get("tags"):
                    tile_row["tags"] = list(entry["tags"])
                tiles.append(tile_row)

    counts = confusion.cpu()
    generated_voxels = int(counts[CLASS_GENERATED].sum())
    generated_called_player = int(counts[CLASS_GENERATED, CLASS_PLAYER])
    by_structure_kind: dict[str, dict] = {}
    for sk in sorted(kind_confusions):
        cm = kind_confusions[sk]
        gen_total = int(cm[CLASS_GENERATED].sum())
        gen_ok = int(cm[CLASS_GENERATED, CLASS_GENERATED])
        gen_pl = int(cm[CLASS_GENERATED, CLASS_PLAYER])
        nat_pl = int(cm[CLASS_NATURAL, CLASS_PLAYER])
        by_structure_kind[sk] = {
            "tiles": int(kind_tiles[sk]),
            "generated_voxels": gen_total,
            "generated_recall": _share(gen_ok, gen_total),
            "generated_called_player": gen_pl,
            "generated_called_player_share": _share(gen_pl, gen_total),
            "natural_called_player": nat_pl,
            "confusion_true_by_predicted": cm.tolist(),
        }
    true_tiles = sum(1 for tile in tiles if tile["true_player_voxels"] >= min_player_voxels)
    result = {
        "data_dir": str(data_dir),
        "model_dir": str(model_dir),
        "regions": sorted(wanted),
        "held_out": bool(wanted) and wanted <= {normalize_region_name(str(r)) for r in config.get("val_regions") or []},
        "tiles": len(tiles),
        "min_player_voxels": min_player_voxels,
        "true_tiles": true_tiles,
        "false_tiles": len(tiles) - true_tiles,
        "by_threshold": _tile_thresholds(tiles, min_player_voxels),
        "by_structure_kind": by_structure_kind,
        "voxels": {
            "scored": int(counts.sum()),
            "classes": list(VOXEL_CLASSES),
            "confusion_true_by_predicted": counts.tolist(),
            "player": _class_metrics(counts, CLASS_PLAYER),
            "generated": _class_metrics(counts, CLASS_GENERATED),
            "generated_called_player": generated_called_player,
            "generated_called_player_share": _share(generated_called_player, generated_voxels),
            "player_labels_on_air": player_labels_on_air,
        },
        "per_tile": tiles,
    }
    if output_path is None:
        output_path = model_dir / EVAL_FILE
    Path(output_path).write_text(json.dumps(result, indent=2))
    result["output_path"] = str(output_path)
    return result


def _tile_thresholds(tiles: list[dict], min_player_voxels: int) -> list[dict]:
    """Tiles rejected and kept at every threshold of `TILE_KEEP_THRESHOLDS`, true ones also by build size."""
    bounds = (min_player_voxels,) + tuple(bound for bound in BUILD_SIZE_BOUNDS if bound > min_player_voxels)
    true_tiles = [tile for tile in tiles if tile["true_player_voxels"] >= min_player_voxels]
    false_tiles = [tile for tile in tiles if tile["true_player_voxels"] < min_player_voxels]
    rows = []
    for threshold in TILE_KEEP_THRESHOLDS:
        rejected = sum(1 for tile in false_tiles if tile["predicted_player_voxels"] < threshold)
        kept = sum(1 for tile in true_tiles if tile["predicted_player_voxels"] >= threshold)
        by_size = []
        for position, lower in enumerate(bounds):
            upper = bounds[position + 1] - 1 if position + 1 < len(bounds) else None
            in_bucket = [
                tile for tile in true_tiles
                if tile["true_player_voxels"] >= lower and (upper is None or tile["true_player_voxels"] <= upper)
            ]
            kept_in_bucket = sum(1 for tile in in_bucket if tile["predicted_player_voxels"] >= threshold)
            by_size.append({
                "min_player_voxels": lower,
                "max_player_voxels": upper,
                "tiles": len(in_bucket),
                "kept": kept_in_bucket,
                "kept_share": _share(kept_in_bucket, len(in_bucket)),
            })
        rows.append({
            "min_predicted_player_voxels": threshold,
            "false_tiles": len(false_tiles),
            "false_rejected": rejected,
            "false_rejected_share": _share(rejected, len(false_tiles)),
            "true_tiles": len(true_tiles),
            "true_kept": kept,
            "true_kept_share": _share(kept, len(true_tiles)),
            "true_by_build_size": by_size,
        })
    return rows


def _share(count: int, total: int) -> float | None:
    """`count / total`, or None when there is nothing to take a share of."""
    return count / total if total else None
