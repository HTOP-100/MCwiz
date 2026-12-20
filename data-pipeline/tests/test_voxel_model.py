from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mcwiz_data.detection import train_voxel as train_voxel_module
from mcwiz_data.detection.train_voxel import (
    VOXEL_TILES_FORMAT,
    VoxelTileDataset,
    _split_tiles,
    evaluate_voxel_tiles,
    load_voxel_model,
    train_voxel,
)
from mcwiz_data.detection.voxel_model import VoxelUNet, voxel_loss


VOCAB = ["air", "other", "stone", "water", "dirt", "cobblestone", "planks", "mossy_stone_bricks", "glass", "iron_block"]
AIR, OTHER, STONE, WATER, DIRT, COBBLE, PLANKS, MOSSY, GLASS, IRON = range(len(VOCAB))
NATURAL, GENERATED, PLAYER, IGNORE = 0, 1, 2, 255
CORE = 8
MARGIN = 4
SIDE = CORE + 2 * MARGIN
CORE_SLICE = (slice(MARGIN, MARGIN + CORE),) * 3


def touches(mask: np.ndarray) -> np.ndarray:
    """Voxels with one of their six face neighbours in `mask`."""
    padded = np.pad(mask, 1)
    out = np.zeros(mask.shape, dtype=bool)
    for axis in range(3):
        for shift in (-1, 1):
            out |= np.roll(padded, shift, axis=axis)[1:-1, 1:-1, 1:-1]
    return out


def label_tile(kinds: np.ndarray) -> np.ndarray:
    """Planks are a player's, cobblestone only where it touches planks, mossy bricks are generated."""
    labels = np.zeros(kinds.shape, dtype=np.uint8)
    labels[kinds == MOSSY] = GENERATED
    labels[kinds == PLANKS] = PLAYER
    labels[(kinds == COBBLE) & touches(kinds == PLANKS)] = PLAYER
    return labels


def make_tile(rng: np.random.Generator) -> np.ndarray:
    kinds = np.zeros((SIDE, SIDE, SIDE), dtype=np.uint16)
    kinds[:, :5, :] = STONE
    kinds[:, 5, :] = DIRT
    # Loose cobblestone on the ground is natural.
    kinds[rng.integers(0, SIDE, 10), 6, rng.integers(0, SIDE, 10)] = COBBLE
    x, z = (int(value) for value in rng.integers(3, 9, 2))
    kinds[x:x + 3, 6:9, z:z + 3] = PLANKS
    kinds[x + 3, 6:8, z] = COBBLE
    kinds[x - 1, 6, z + 1] = COBBLE
    wall_x = int(rng.integers(0, SIDE - 2))
    kinds[wall_x:wall_x + 2, 6:10, 12:14] = MOSSY
    return kinds


def write_dataset(path, tiles: list[dict], vocab: list[str] = VOCAB) -> None:
    """Write tiles in the `mcwiz_voxel_tiles_v1` format. A tile is a dict of kinds, labels, region, and tags."""
    path.mkdir(parents=True)
    manifest = []
    for number, tile in enumerate(tiles):
        kinds = np.asarray(tile["kinds"], dtype=np.uint16)
        labels = np.asarray(tile["labels"], dtype=np.uint8)
        marked = np.ones((CORE, CORE), dtype=np.uint8)
        name = f"tile_{number:05d}.npz"
        np.savez_compressed(path / name, kinds=kinds, labels=labels, marked=marked)
        core_kinds, core_labels = kinds[CORE_SLICE], labels[CORE_SLICE]
        entry = {
            "file": name,
            "region": tile["region"],
            "world_x": 64 * number,
            "world_y": 0,
            "world_z": 0,
            "marked_columns": int(marked.sum()),
            "solid_voxels": int((core_kinds != AIR).sum()),
            "player_voxels": int((core_labels == PLAYER).sum()),
            "generated_voxels": int((core_labels == GENERATED).sum()),
            "removed_voxels": 0,
        }
        if tile.get("tags"):
            entry["tags"] = list(tile["tags"])
        manifest.append(entry)
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "config.json").write_text(json.dumps({
        "format": VOXEL_TILES_FORMAT,
        "core_shape": [CORE, CORE, CORE],
        "margin": MARGIN,
        "classes": ["natural", "generated", "player"],
        "vocab": vocab,
        "air_index": 0,
        "other_index": 1,
    }))


def learnable_tiles(count: int, regions: int, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    tiles = []
    for number in range(count):
        kinds = make_tile(rng)
        tiles.append({"kinds": kinds, "labels": label_tile(kinds), "region": f"r.{number % regions}.0.mca"})
    return tiles


def test_voxel_unet_output_shape_and_side_check():
    model = VoxelUNet(vocab_size=len(VOCAB), embed_dim=4, base_channels=4)
    kinds = torch.randint(0, len(VOCAB), (2, SIDE, SIDE, SIDE))

    assert model(kinds).shape == (2, 3, SIDE, SIDE, SIDE)
    assert model(torch.randint(0, len(VOCAB), (1, 8, 16, 24))).shape == (1, 3, 8, 16, 24)
    with pytest.raises(ValueError, match="divisible by 8"):
        model(torch.zeros((1, 12, 16, 16), dtype=torch.long))
    with pytest.raises(ValueError, match=r"\(B, X, Y, Z\)"):
        model(torch.zeros((16, 16, 16), dtype=torch.long))


def test_voxel_unet_reads_unknown_kinds_as_other():
    torch.manual_seed(0)
    model = VoxelUNet(vocab_size=len(VOCAB), embed_dim=4, base_channels=4).eval()
    kinds = torch.randint(0, len(VOCAB), (1, SIDE, SIDE, SIDE))
    unknown = kinds.clone()
    unknown[0, 3, 4, 5] = len(VOCAB)
    unknown[0, 7, 7, 7] = 65535
    unknown[0, 1, 2, 3] = -4
    replaced = unknown.clone()
    replaced[(replaced < 0) | (replaced >= len(VOCAB))] = OTHER

    with torch.no_grad():
        assert torch.allclose(model(unknown), model(replaced))


def random_loss_inputs(seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn((2, 3, SIDE, SIDE, SIDE), generator=generator)
    kinds = torch.randint(0, len(VOCAB), (2, SIDE, SIDE, SIDE), generator=generator)
    labels = torch.randint(0, 3, (2, SIDE, SIDE, SIDE), generator=generator)
    # Some solid core voxels carry the ignore label.
    ignored = (torch.rand((2, SIDE, SIDE, SIDE), generator=generator) < 0.1) & (kinds != AIR)
    labels[ignored] = IGNORE
    return logits, kinds, labels


def test_voxel_loss_ignores_air_margin_and_ignore_label():
    logits, kinds, labels = random_loss_inputs()
    base = voxel_loss(logits, kinds, labels, MARGIN)

    margin = torch.ones((SIDE, SIDE, SIDE), dtype=torch.bool)
    margin[CORE_SLICE] = False
    margin = margin.expand_as(kinds)
    unscored = (kinds == AIR) | margin | (labels == IGNORE)
    assert 0 < int(unscored.sum()) < unscored.numel()

    other_labels = labels.clone()
    other_labels[(kinds == AIR) | margin] = (labels[(kinds == AIR) | margin] + 1) % 3
    other_logits = logits.clone()
    noise = torch.randn(logits.shape, generator=torch.Generator().manual_seed(1)) * 5
    other_logits[unscored[:, None].expand_as(logits)] += noise[unscored[:, None].expand_as(logits)]
    other_kinds = kinds.clone()
    other_kinds[margin] = AIR

    assert torch.allclose(voxel_loss(logits, kinds, other_labels, MARGIN), base)
    assert torch.allclose(voxel_loss(other_logits, kinds, labels, MARGIN), base)
    assert torch.allclose(voxel_loss(logits, other_kinds, labels, MARGIN), base)

    # A scored voxel does move it.
    scored_at = torch.nonzero(~unscored)[0].tolist()
    moved = labels.clone()
    moved[tuple(scored_at)] = (labels[tuple(scored_at)] + 1) % 3
    assert not torch.allclose(voxel_loss(logits, kinds, moved, MARGIN), base)


def test_voxel_loss_with_nothing_to_score_is_zero_with_gradient():
    logits, kinds, labels = random_loss_inputs()
    for kinds_case, labels_case in (
        (torch.zeros_like(kinds), labels),
        (kinds, torch.full_like(labels, IGNORE)),
    ):
        leaf = logits.clone().requires_grad_(True)
        loss = voxel_loss(leaf, kinds_case, labels_case, MARGIN)
        assert torch.isfinite(loss) and float(loss) == 0.0
        assert loss.requires_grad
        loss.backward()
        assert torch.isfinite(leaf.grad).all() and float(leaf.grad.abs().sum()) == 0.0


def test_missed_player_voxel_costs_more_than_missed_generated_one():
    kinds = torch.zeros((1, SIDE, SIDE, SIDE), dtype=torch.long)
    kinds[0, 6, 6, 6] = PLANKS
    logits = torch.zeros((1, 3, SIDE, SIDE, SIDE))
    logits[:, NATURAL] = 4.0

    def loss_with_label(label: int, weights=(1.0, 1.0, 4.0)) -> float:
        labels = torch.zeros_like(kinds)
        labels[0, 6, 6, 6] = label
        return float(voxel_loss(logits, kinds, labels, MARGIN, class_weights=weights))

    assert loss_with_label(PLAYER) > loss_with_label(GENERATED) > 0
    assert loss_with_label(PLAYER) > loss_with_label(PLAYER, weights=(1.0, 1.0, 1.0))
    # A tile without player voxels adds no Dice term: a right answer costs next to nothing.
    assert loss_with_label(NATURAL) < 0.05


def test_augmentation_keeps_kinds_and_labels_aligned_and_never_moves_y(tmp_path):
    x, y, z = np.meshgrid(np.arange(SIDE), np.arange(SIDE), np.arange(SIDE), indexing="ij")
    kinds = (x * SIDE * SIDE + y * SIDE + z).astype(np.uint16)
    labels = (kinds % 7).astype(np.uint8)
    write_dataset(tmp_path / "data", [{"kinds": kinds, "labels": labels, "region": "r.0.0.mca"}])

    plain = VoxelTileDataset(tmp_path / "data")[0]
    assert np.array_equal(plain["kinds"].numpy(), kinds) and plain["kinds"].dtype == torch.int64
    assert plain["labels"].dtype == torch.int64 and plain["index"] == 0

    transforms = []
    for turns in range(4):
        for mirror in (False, True):
            turned = np.rot90(kinds, turns, axes=(0, 2))
            transforms.append(turned[::-1] if mirror else turned)
    dataset = VoxelTileDataset(tmp_path / "data", augment=True)
    torch.manual_seed(0)
    seen = set()
    for _ in range(48):
        item = dataset[0]
        out_kinds = item["kinds"].numpy()
        assert np.array_equal(item["labels"].numpy(), out_kinds % 7)
        assert np.array_equal((out_kinds // SIDE) % SIDE, y)
        matches = [number for number, transform in enumerate(transforms) if np.array_equal(out_kinds, transform)]
        assert len(matches) == 1
        seen.add(matches[0])
    assert len(seen) >= 6


def test_region_split_holds_out_whole_regions_and_honours_named_regions():
    manifest = [{"file": f"t{n}.npz", "region": f"r.{n % 4}.0.mca"} for n in range(12)]

    train, val, held_out = _split_tiles(manifest, val_regions=None, val_ratio=0.3, seed=7)
    assert train and val and sorted(train + val) == list(range(12))
    val_names = {manifest[index]["region"] for index in val}
    assert val_names == set(held_out)
    assert not val_names & {manifest[index]["region"] for index in train}

    short = _split_tiles(manifest, val_regions=["r.1.0"], val_ratio=0.3, seed=7)
    long = _split_tiles(manifest, val_regions=["r.1.0.mca"], val_ratio=0.3, seed=7)
    assert short == long
    assert short[1] == [1, 5, 9] and short[2] == ["r.1.0.mca"]
    with pytest.raises(ValueError):
        _split_tiles(manifest, val_regions=["r.9.9"], val_ratio=0.3, seed=7)


def test_dataset_exclude_tags(tmp_path):
    tiles = learnable_tiles(4, regions=2)
    tiles[1]["tags"] = ["clean_world"]
    tiles[2]["tags"] = ["clean_world", "clean_house"]
    write_dataset(tmp_path / "data", tiles)

    assert len(VoxelTileDataset(tmp_path / "data")) == 4
    kept = VoxelTileDataset(tmp_path / "data", exclude_tags=["clean_house"])
    assert [entry["file"] for entry in kept.manifest] == ["tile_00000.npz", "tile_00001.npz", "tile_00003.npz"]
    assert len(VoxelTileDataset(tmp_path / "data", exclude_tags=["clean_world"])) == 2


def test_dataset_refuses_another_format(tmp_path):
    write_dataset(tmp_path / "data", learnable_tiles(1, regions=1))
    config = json.loads((tmp_path / "data" / "config.json").read_text())
    config["format"] = "mcwiz_voxel_tiles_v0"
    (tmp_path / "data" / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="format"):
        VoxelTileDataset(tmp_path / "data")


def test_train_voxel_lowers_loss_and_writes_model(tmp_path):
    tiles = learnable_tiles(10, regions=4)
    tiles[9]["tags"] = ["clean_world"]
    write_dataset(tmp_path / "data", tiles)

    result = train_voxel(
        tmp_path / "data",
        tmp_path / "model",
        epochs=6,
        batch_size=2,
        lr=1e-2,
        base_channels=4,
        embed_dim=4,
        val_regions=["r.3.0"],
        device="cpu",
        exclude_tags=["clean_world"],
    )

    history = json.loads((tmp_path / "model" / "history.json").read_text())
    assert len(history) == 6
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert {"train_player_iou", "train_generated_iou", "val_loss", "val_player_iou", "val_generated_iou"} <= set(history[0])
    assert (tmp_path / "model" / "voxel_unet.pt").exists()
    config = json.loads((tmp_path / "model" / "config.json").read_text())
    assert config["architecture"] == "voxel_unet"
    assert config["vocab_size"] == len(VOCAB) and config["vocab"] == VOCAB
    assert (config["embed_dim"], config["base_channels"]) == (4, 4)
    assert config["use_world_y"] is True and config["dilated_bottleneck"] is True
    assert config["naturalize_prob"] == pytest.approx(0.1)
    assert config["classes"] == ["natural", "generated", "player"]
    assert config["margin"] == MARGIN and config["core_shape"] == [CORE, CORE, CORE]
    assert config["class_weights"] == [1.0, 1.0, 4.0]
    assert (config["epochs"], config["batch_size"], config["lr"], config["seed"]) == (6, 2, 1e-2, 42)
    assert config["val_regions"] == ["r.3.0.mca"] and result["val_regions"] == ["r.3.0.mca"]
    assert config["exclude_tags"] == ["clean_world"]
    # Ten tiles over four regions; the one in region 1 with the tag is left out, region 3 holds two.
    assert (config["train_samples"], config["val_samples"]) == (7, 2)
    assert config["best_metric"] == "val_player_iou"
    assert 0 <= config["best_epoch"] < 6
    assert config["best_metrics"]["player_iou"] == history[config["best_epoch"]]["val_player_iou"]
    assert config["dataset_format"] == VOXEL_TILES_FORMAT
    assert config["source_data_dir"] == str(tmp_path / "data")

    model, loaded_config, device = load_voxel_model(tmp_path / "model", device="cpu")
    assert device == "cpu" and not model.training and loaded_config == config
    assert model.use_world_y is True and model.dilated_bottleneck is True
    with torch.no_grad():
        assert model(
            torch.zeros((1, SIDE, SIDE, SIDE), dtype=torch.long),
            world_y=torch.zeros(1),
        ).shape == (1, 3, SIDE, SIDE, SIDE)

    small = train_voxel(
        tmp_path / "data", tmp_path / "small", epochs=1, batch_size=2, base_channels=4, embed_dim=4,
        val_ratio=0.3, device="cpu", max_samples=5,
    )
    assert small["train_samples"] + small["val_samples"] == 5 and small["val_samples"] > 0


class KindOracle(torch.nn.Module):
    """A stand-in model that calls every block by a fixed class per kind."""

    def __init__(self, class_by_kind: list[int]):
        super().__init__()
        self.register_buffer("table", torch.tensor(class_by_kind))

    def forward(self, kinds: torch.Tensor) -> torch.Tensor:
        predicted = self.table[kinds.clamp(0, len(self.table) - 1)]
        return F.one_hot(predicted, 3).permute(0, 4, 1, 2, 3).float()


def place(kinds: np.ndarray, labels: np.ndarray, count: int, kind: int, label: int, start: int = 0) -> None:
    """Put `count` blocks of one kind and label into the core, in X/Z/Y order from position `start`."""
    core_kinds, core_labels = kinds[CORE_SLICE], labels[CORE_SLICE]
    for position in range(start, start + count):
        x, rest = divmod(position, CORE * CORE)
        z, y = divmod(rest, CORE)
        core_kinds[x, y, z] = kind
        core_labels[x, y, z] = label


def test_evaluate_voxel_tiles_counts_with_controlled_predictions(tmp_path, monkeypatch):
    def empty():
        return np.zeros((SIDE, SIDE, SIDE), dtype=np.uint16), np.zeros((SIDE, SIDE, SIDE), dtype=np.uint8)

    tiles = []
    # A small build, plus planks in the margin that must not count.
    kinds, labels = empty()
    place(kinds, labels, 10, PLANKS, PLAYER)
    kinds[0, 0, :5], labels[0, 0, :5] = PLANKS, PLAYER
    tiles.append((kinds, labels))
    # A build the model misses: glass it calls natural.
    kinds, labels = empty()
    place(kinds, labels, 20, GLASS, PLAYER)
    tiles.append((kinds, labels))
    # A false tile with natural cobblestone the model calls player.
    kinds, labels = empty()
    place(kinds, labels, 5, COBBLE, NATURAL)
    place(kinds, labels, 30, STONE, NATURAL, start=5)
    tiles.append((kinds, labels))
    # Two player blocks are below min_player_voxels; generated iron is called player.
    kinds, labels = empty()
    place(kinds, labels, 2, PLANKS, PLAYER)
    place(kinds, labels, 12, MOSSY, GENERATED, start=2)
    place(kinds, labels, 4, IRON, GENERATED, start=14)
    tiles.append((kinds, labels))
    # A large build, twenty of its blocks without a label.
    kinds, labels = empty()
    place(kinds, labels, 300, PLANKS, PLAYER)
    place(kinds, labels, 20, PLANKS, IGNORE, start=300)
    tiles.append((kinds, labels))
    # Player labels on air only.
    kinds, labels = empty()
    place(kinds, labels, 3, AIR, PLAYER)
    tiles.append((kinds, labels))
    entries = [{"kinds": k, "labels": l, "region": "r.0.0.mca"} for k, l in tiles]
    entries.append({"kinds": tiles[0][0], "labels": tiles[0][1], "region": "r.1.0.mca"})
    write_dataset(tmp_path / "data", entries)

    class_by_kind = [NATURAL] * len(VOCAB)
    class_by_kind[COBBLE] = class_by_kind[PLANKS] = class_by_kind[IRON] = PLAYER
    class_by_kind[MOSSY] = GENERATED
    config = {"val_regions": ["r.0.0.mca"], "vocab": VOCAB}
    monkeypatch.setattr(
        train_voxel_module, "load_voxel_model",
        lambda model_dir, device="auto": (KindOracle(class_by_kind), config, "cpu"),
    )
    (tmp_path / "model").mkdir()

    report = evaluate_voxel_tiles(tmp_path / "data", tmp_path / "model", batch_size=4, device="cpu")

    assert report["regions"] == ["r.0.0"] and report["held_out"] is True
    assert [(tile["true_player_voxels"], tile["predicted_player_voxels"]) for tile in report["per_tile"]] == [
        (10, 10), (20, 0), (0, 5), (2, 6), (300, 320), (0, 0),
    ]
    assert report["per_tile"][0]["file"] == "tile_00000.npz" and report["per_tile"][0]["marked_columns"] == CORE * CORE
    assert (report["true_tiles"], report["false_tiles"]) == (3, 3)

    by_threshold = {row["min_predicted_player_voxels"]: row for row in report["by_threshold"]}
    assert sorted(by_threshold) == [1, 2, 4, 8, 16, 32]
    expected = {1: (1, 2), 2: (1, 2), 4: (1, 2), 8: (3, 2), 16: (3, 1), 32: (3, 1)}
    for threshold, (rejected, kept) in expected.items():
        row = by_threshold[threshold]
        assert (row["false_rejected"], row["false_tiles"], row["true_kept"], row["true_tiles"]) == (rejected, 3, kept, 3)
        assert row["false_rejected_share"] == pytest.approx(rejected / 3)
        assert row["true_kept_share"] == pytest.approx(kept / 3)
    sizes = by_threshold[16]["true_by_build_size"]
    assert [(size["min_player_voxels"], size["max_player_voxels"]) for size in sizes] == [
        (3, 15), (16, 63), (64, 255), (256, 1023), (1024, None),
    ]
    assert [(size["tiles"], size["kept"]) for size in sizes] == [(1, 0), (1, 0), (0, 0), (1, 1), (0, 0)]
    assert sizes[2]["kept_share"] is None
    assert [(size["tiles"], size["kept"]) for size in by_threshold[1]["true_by_build_size"]][:2] == [(1, 1), (1, 0)]

    voxels = report["voxels"]
    assert voxels["scored"] == 10 + 20 + 35 + 18 + 300
    player = voxels["player"]
    assert (player["tp"], player["fp"], player["fn"]) == (312, 9, 20)
    assert player["iou"] == pytest.approx(312 / 341)
    assert player["precision"] == pytest.approx(312 / 321)
    assert player["recall"] == pytest.approx(312 / 332)
    generated = voxels["generated"]
    assert (generated["tp"], generated["fp"], generated["fn"]) == (12, 0, 4)
    assert voxels["generated_called_player"] == 4
    assert voxels["generated_called_player_share"] == pytest.approx(0.25)
    assert voxels["player_labels_on_air"] == 3

    written = json.loads((tmp_path / "model" / "eval_voxel_tiles.json").read_text())
    assert written["per_tile"] == report["per_tile"]

    other = evaluate_voxel_tiles(
        tmp_path / "data", tmp_path / "model", regions=["r.1.0.mca"], min_player_voxels=16,
        device="cpu", output_path=tmp_path / "other.json",
    )
    assert other["held_out"] is False and other["tiles"] == 1 and other["true_tiles"] == 0
    assert other["by_threshold"][0]["true_by_build_size"][0]["min_player_voxels"] == 16
    assert (tmp_path / "other.json").exists()


def test_dataset_loads_in_worker_processes(tmp_path):
    write_dataset(tmp_path / "data", learnable_tiles(4, regions=2))
    dataset = VoxelTileDataset(tmp_path / "data")
    assert pickle.loads(pickle.dumps(dataset)).manifest == dataset.manifest

    # Spawned workers on Windows import torch first, which takes seconds; the timeout keeps a hang from stalling the suite.
    loader = DataLoader(dataset, batch_size=2, num_workers=2, timeout=120)
    batches = list(loader)
    assert [index for batch in batches for index in batch["index"].tolist()] == [0, 1, 2, 3]
    for batch in batches:
        for row, index in enumerate(batch["index"].tolist()):
            assert torch.equal(batch["kinds"][row], dataset[index]["kinds"])
            assert torch.equal(batch["labels"][row], dataset[index]["labels"])


def test_world_y_and_dilated_bottleneck_and_legacy_v1_loading(tmp_path):
    torch.manual_seed(0)
    model = VoxelUNet(
        vocab_size=len(VOCAB), embed_dim=4, base_channels=4,
        use_world_y=True, dilated_bottleneck=True,
    ).eval()
    kinds = torch.randint(0, len(VOCAB), (2, SIDE, SIDE, SIDE))
    with pytest.raises(ValueError, match="world_y"):
        model(kinds)
    with torch.no_grad():
        low = model(kinds, world_y=torch.tensor([-64.0, -64.0]))
        high = model(kinds, world_y=torch.tensor([128.0, 128.0]))
    assert low.shape == (2, 3, SIDE, SIDE, SIDE)
    assert not torch.allclose(low, high)

    # Legacy v1 checkpoint without `use_world_y` or `dilated_bottleneck` in config.json loads cleanly.
    v1_dir = tmp_path / "v1_model"
    v1_dir.mkdir()
    v1 = VoxelUNet(vocab_size=len(VOCAB), embed_dim=4, base_channels=4)
    torch.save(v1.state_dict(), v1_dir / "voxel_unet.pt")
    (v1_dir / "config.json").write_text(json.dumps({
        "architecture": "voxel_unet",
        "vocab_size": len(VOCAB),
        "vocab": VOCAB,
        "embed_dim": 4,
        "base_channels": 4,
        "classes": ["natural", "generated", "player"],
        "margin": MARGIN,
        "core_shape": [CORE, CORE, CORE],
    }))
    loaded, _, _ = load_voxel_model(v1_dir, device="cpu")
    assert loaded.use_world_y is False and loaded.dilated_bottleneck is False
    with torch.no_grad():
        assert loaded(kinds).shape == (2, 3, SIDE, SIDE, SIDE)


def test_material_naturalization_only_applies_to_geometrically_strong_3d_builds():
    vocab = [
        "air", "<other>", "<outside>", "stone", "andesite", "dirt",
        "grass_block", "gravel", "oak_planks", "glass",
    ]
    palettes = train_voxel_module._build_natural_palettes(vocab)
    capped_palettes = train_voxel_module._build_capped_palettes(vocab)
    assert palettes and capped_palettes
    planks = vocab.index("oak_planks")
    glass = vocab.index("glass")
    stone = vocab.index("stone")
    grass = vocab.index("grass_block")
    natural_ids = {idx for pal in palettes for idx in pal}

    # 1) Flat 1-block wooden floor (25 x 1 x 25 = 625 voxels): MUST NOT be naturalized.
    flat_k = np.zeros((32, 32, 32), dtype=np.uint16)
    flat_l = np.zeros((32, 32, 32), dtype=np.uint8)
    flat_k[3:28, 10, 3:28] = planks
    flat_l[3:28, 10, 3:28] = PLAYER
    assert not train_voxel_module._is_geometrically_strong_build(flat_k, flat_l, margin=2)
    assert np.array_equal(
        train_voxel_module._naturalize_player_materials(flat_k, flat_l, 2, palettes, capped_palettes),
        flat_k,
    )

    # 2) Flat floor + a single 10-block flagpole (tall bbox_y, >=500 voxels, but thickness ~1.01): MUST NOT be naturalized.
    flag_k, flag_l = flat_k.copy(), flat_l.copy()
    flag_k[15, 11:21, 15] = planks
    flag_l[15, 11:21, 15] = PLAYER
    assert not train_voxel_module._is_geometrically_strong_build(flag_k, flag_l, margin=2)

    # 3) Small 4 x 4 x 4 hut (64 voxels): MUST NOT be naturalized.
    small_k = np.zeros((32, 32, 32), dtype=np.uint16)
    small_l = np.zeros((32, 32, 32), dtype=np.uint8)
    small_k[10:14, 10:14, 10:14] = planks
    small_l[10:14, 10:14, 10:14] = PLAYER
    assert not train_voxel_module._is_geometrically_strong_build(small_k, small_l, margin=2)

    # 4) Sloped 1-block road draped directly on natural solid stone (y_spread >= 5, but air_below ~0): MUST NOT be naturalized.
    road_k = np.zeros((32, 32, 32), dtype=np.uint16)
    road_l = np.zeros((32, 32, 32), dtype=np.uint8)
    for x in range(3, 28):
        y_surf = 4 + (x - 3) // 2
        road_k[x, :y_surf, 3:28] = stone
        road_k[x, y_surf, 3:28] = planks
        road_l[x, y_surf, 3:28] = PLAYER
    assert not train_voxel_module._is_geometrically_strong_build(road_k, road_l, margin=2)

    # 5) Thin 1-block hollow mountain/dome shell suspended over air (thickness ~1.0, p90-p10 >= 5, air_below ~1.0): MUST pass.
    shell_k = np.zeros((32, 32, 32), dtype=np.uint16)
    shell_l = np.zeros((32, 32, 32), dtype=np.uint8)
    for x in range(3, 29):
        for z in range(3, 29):
            dist = ((x - 15.5) ** 2 + (z - 15.5) ** 2) ** 0.5
            y_shell = max(5, int(round(24 - dist)))
            shell_k[x, y_shell, z] = planks
            shell_l[x, y_shell, z] = PLAYER
    assert train_voxel_module._is_geometrically_strong_build(shell_k, shell_l, margin=2)

    # 6) Hollow 12 x 12 x 12 3D building with stone ground beneath: verify all 4 modes preserve non-player voxels.
    box_k = np.zeros((32, 32, 32), dtype=np.uint16)
    box_l = np.zeros((32, 32, 32), dtype=np.uint8)
    box_k[:, :5, :] = stone
    box_k[8:20, 5:17, 8:20] = planks
    box_k[9:19, 6:16, 9:19] = AIR
    box_k[12:16, 8:12, 8] = glass
    box_l[(box_k == planks) | (box_k == glass)] = PLAYER
    assert train_voxel_module._is_geometrically_strong_build(box_k, box_l, margin=2)

    torch.manual_seed(0)
    # Monolith: single natural material across all player voxels.
    mono = train_voxel_module._naturalize_player_materials(box_k, box_l, 2, palettes, capped_palettes, mode="monolith")
    assert np.array_equal(mono[box_l != PLAYER], box_k[box_l != PLAYER])
    mono_kinds = set(int(v) for v in np.unique(mono[box_l == PLAYER]))
    assert len(mono_kinds) == 1 and mono_kinds <= natural_ids

    # Capped: roof exposed to air gets grass_block cap; body gets stone/dirt.
    capped = train_voxel_module._naturalize_player_materials(box_k, box_l, 2, palettes, capped_palettes, mode="capped")
    assert np.array_equal(capped[box_l != PLAYER], box_k[box_l != PLAYER])
    assert int(capped[10, 16, 10]) == grass  # top of roof (y=17 is air)
    assert int(capped[8, 6, 8]) != grass  # lower wall (y=7 is planks, not air)

    # Patches: 2-3 cohesive natural kinds in coarse 3D veins.
    patches = train_voxel_module._naturalize_player_materials(box_k, box_l, 2, palettes, capped_palettes, mode="patches")
    assert np.array_equal(patches[box_l != PLAYER], box_k[box_l != PLAYER])
    patch_kinds = set(int(v) for v in np.unique(patches[box_l == PLAYER]))
    assert 2 <= len(patch_kinds) <= 3 and patch_kinds <= natural_ids

    # Hybrid: at least one player material remapped into a natural palette kind.
    hybrid = train_voxel_module._naturalize_player_materials(box_k, box_l, 2, palettes, capped_palettes, mode="hybrid")
    assert np.array_equal(hybrid[box_l != PLAYER], box_k[box_l != PLAYER])
    hybrid_kinds = set(int(v) for v in np.unique(hybrid[box_l == PLAYER]))
    assert hybrid_kinds & natural_ids and not np.array_equal(hybrid, box_k)


def test_generated_dice_weight_boosts_small_generated_structures_only():
    kinds = torch.full((1, SIDE, SIDE, SIDE), STONE, dtype=torch.long)
    labels_gen = torch.zeros_like(kinds)
    labels_gen[0, MARGIN + 2, MARGIN + 2, MARGIN + 2] = GENERATED
    labels_nat = torch.zeros_like(kinds)

    logits = torch.zeros((1, 3, SIDE, SIDE, SIDE))
    logits[:, PLAYER] = 4.0  # confidently misclassifies the generated block as player!

    loss_ce_only = float(voxel_loss(logits, kinds, labels_gen, MARGIN, generated_dice_weight=0.0))
    loss_with_dice = float(voxel_loss(logits, kinds, labels_gen, MARGIN, generated_dice_weight=1.0))
    # On 1 generated block out of 512 solid blocks, CE alone is heavily diluted; Dice adds ~1.0!
    assert loss_with_dice - loss_ce_only > 0.9

    # On a tile with NO generated voxels, generated_dice_weight adds 0.0!
    assert float(voxel_loss(logits, kinds, labels_nat, MARGIN, generated_dice_weight=1.0)) == pytest.approx(
        float(voxel_loss(logits, kinds, labels_nat, MARGIN, generated_dice_weight=0.0))
    )


def test_structure_oversampling_and_per_structure_eval_metrics(tmp_path):
    rng = np.random.default_rng(123)
    tiles = []
    for n in range(12):
        kinds = make_tile(rng)
        # Put generated MOSSY voxels inside the core (indices 4..11) so generated_voxels > 0.
        kinds[MARGIN + 1:MARGIN + 3, MARGIN + 2:MARGIN + 4, MARGIN + 5:MARGIN + 7] = MOSSY
        labels = label_tile(kinds)
        entry = {"kinds": kinds, "labels": labels, "region": f"r.{n % 4}.0.mca"}
        tiles.append(entry)
    write_dataset(tmp_path / "data", tiles)
    # Tag manifest entries with structure_kinds (2 mansion tiles, 6 village tiles, 4 mineshaft tiles).
    man_path = tmp_path / "data" / "manifest.json"
    manifest = json.loads(man_path.read_text())
    for i, entry in enumerate(manifest):
        if i in (0, 4):
            entry["structure_kinds"] = ["mansion"]
        elif i % 2 == 1:
            entry["structure_kinds"] = ["village"]
        else:
            entry["structure_kinds"] = ["mineshaft"]
    man_path.write_text(json.dumps(manifest))

    weights, stats = train_voxel_module._structure_sample_weights(
        manifest, list(range(len(manifest))), target_per_kind=20, max_weight=15.0,
    )
    assert "mineshaft" not in stats  # abundant underground mineshafts are excluded
    assert stats["mansion"]["weight"] == pytest.approx(10.0)  # 20 / 2
    assert stats["village"]["weight"] == pytest.approx(20.0 / 6.0, rel=1e-2)
    assert weights[0] == pytest.approx(10.0) and weights[2] == pytest.approx(1.0)

    out = tmp_path / "model"
    train_voxel(
        tmp_path / "data", out, epochs=1, batch_size=4, base_channels=4, embed_dim=4,
        val_regions=["r.0.0"], device="cpu", seed=0,
        generated_dice_weight=1.0, structure_oversample_target=20, structure_oversample_max_weight=10.0,
    )
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["generated_dice_weight"] == 1.0
    assert cfg["structure_oversample_target"] == 20
    assert "village" in cfg["structure_oversample_stats"]

    report = evaluate_voxel_tiles(tmp_path / "data", out, device="cpu")
    assert "by_structure_kind" in report
    assert "mansion" in report["by_structure_kind"]
    assert report["by_structure_kind"]["mansion"]["tiles"] == 2
    assert report["by_structure_kind"]["mansion"]["generated_voxels"] > 0


def test_init_from_tag_weights_and_last_checkpoint(tmp_path):
    rng = np.random.default_rng(77)
    tiles = []
    for n in range(8):
        kinds = make_tile(rng)
        labels = label_tile(kinds)
        tiles.append({"kinds": kinds, "labels": labels, "region": f"r.{n % 4}.0.mca"})
    write_dataset(tmp_path / "data", tiles)
    man_path = tmp_path / "data" / "manifest.json"
    manifest = json.loads(man_path.read_text())
    manifest[1]["tags"] = ["springs"]
    manifest[5]["tags"] = ["springs"]
    man_path.write_text(json.dumps(manifest))

    base_out = tmp_path / "base"
    train_voxel(
        tmp_path / "data", base_out, epochs=1, batch_size=2, base_channels=4, embed_dim=4,
        val_regions=["r.0.0"], device="cpu", seed=0,
    )
    assert (base_out / "voxel_unet.pt").exists()
    assert (base_out / "voxel_unet_last.pt").exists()

    # Warm-start fine-tune with extended prefix vocabulary and tag weights.
    ext_dir = tmp_path / "data_ext"
    write_dataset(ext_dir, tiles)
    ext_cfg_path = ext_dir / "config.json"
    ext_cfg = json.loads(ext_cfg_path.read_text())
    ext_cfg["vocab"] = list(ext_cfg["vocab"]) + ["sulfur", "cinnabar"]
    ext_cfg_path.write_text(json.dumps(ext_cfg))
    ext_man = json.loads((ext_dir / "manifest.json").read_text())
    ext_man[1]["tags"] = ["springs"]
    ext_man[5]["tags"] = ["springs"]
    (ext_dir / "manifest.json").write_text(json.dumps(ext_man))

    ft_out = tmp_path / "ft"
    train_voxel(
        ext_dir, ft_out, epochs=2, batch_size=2, lr=3e-4, base_channels=4, embed_dim=4,
        val_regions=["r.0.0"], device="cpu", seed=1,
        tag_weights={"springs": 4.0}, init_from=base_out,
    )
    ft_cfg = json.loads((ft_out / "config.json").read_text())
    assert ft_cfg["init_from"] == str(base_out)
    assert ft_cfg["tag_weights"] == {"springs": 4.0}
    assert ft_cfg["tag_oversample_stats"]["springs"]["tiles"] == 2
    assert (ft_out / "voxel_unet.pt").exists()
    assert (ft_out / "voxel_unet_last.pt").exists()
