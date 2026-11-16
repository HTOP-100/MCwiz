from __future__ import annotations

import base64
import json

import numpy as np
import pytest
import torch

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_features import BEV_FEATURE_NAMES
from mcwiz_data.detection.bev_scanner import BEVWorldScanner
from mcwiz_data.detection.seg_model import BEVUNet, dice_loss
from mcwiz_data.detection.diff_proposals import DiffProposal, decode_mask_bits, encode_mask_bits
from mcwiz_data.detection.eval_bev_pairs import evaluate_bev_pairs, normalize_region_name
from mcwiz_data.detection.proposal_bev_pairs import (
    build_proposal_bev_pair_dataset,
    decode_mask_bits_fast,
    list_proposal_regions,
    rasterize_region_proposal_columns,
    rasterize_region_proposal_sizes,
)
from mcwiz_data.detection.train_bev_pairs import (
    PairedBEVDataset,
    _split_indices_by_named_regions,
    _split_indices_by_region,
    train_bev_pairs,
)
from mcwiz_data.io.unified import BlockState


def make_palette(tmp_path):
    palette = BlockPalette()
    ids = {
        "air": palette.get_or_add(BlockState("minecraft:air")),
        "dirt": palette.get_or_add(BlockState("minecraft:dirt")),
        "bricks": palette.get_or_add(BlockState("minecraft:stone_bricks")),
    }
    path = tmp_path / "palette.json"
    palette.save(path)
    return ids, path


def make_proposal(proposal_id, origin, mask, layer="object"):
    return DiffProposal(
        id=proposal_id,
        parent_id=None,
        origin=origin,
        shape=mask.shape,
        mask=mask,
        stats={"component_layer": layer},
        category_hint="unknown_modified",
    )


def write_proposals(proposals_dir, region, proposals):
    proposals_dir.mkdir(parents=True, exist_ok=True)
    path = proposals_dir / f"r.{region[0]}.{region[1]}.jsonl"
    path.write_text("".join(json.dumps(proposal.to_json()) + "\n" for proposal in proposals))


def test_decode_mask_bits_fast_matches_reference_on_non_cubic_mask():
    # Non-cubic shape with isolated voxels at asymmetric coordinates, so any
    # axis swap or bit-order mix-up moves at least one voxel.
    shape = (3, 5, 7)
    mask = np.zeros(shape, dtype=bool)
    for coord in [(0, 0, 0), (2, 4, 6), (1, 3, 2), (0, 4, 1), (2, 0, 5)]:
        mask[coord] = True

    encoded = encode_mask_bits(mask)
    fast = decode_mask_bits_fast(encoded, shape)

    assert np.array_equal(fast, mask)
    assert np.array_equal(fast, decode_mask_bits(encoded, shape))

    # (x, y, z) = (1, 3, 2) is bit ((1 * 5) + 3) * 7 + 2 = 58 -> byte 7, bit 2.
    single = np.zeros(shape, dtype=bool)
    single[1, 3, 2] = True
    raw = np.frombuffer(base64.b64decode(encode_mask_bits(single)), dtype=np.uint8)
    assert raw[7] == 1 << 2
    assert int(raw.sum()) == 1 << 2


def test_decode_mask_bits_fast_pads_short_payload():
    assert not decode_mask_bits_fast("", (2, 2, 2)).any()


def test_rasterize_region_proposal_columns_splits_windows_and_clips_neighbours(tmp_path):
    proposals_dir = tmp_path / "proposals"

    tall = np.zeros((2, 8, 3), dtype=bool)
    tall[0, 0, 0] = True   # world (10, 60, 20) -> window starting at y=0
    tall[1, 7, 2] = True   # world (11, 67, 22) -> window starting at y=64
    landscape = np.ones((2, 1, 2), dtype=bool)
    write_proposals(proposals_dir, (0, 0), [
        make_proposal("tall", (10, 60, 20), tall),
        make_proposal("shell", (200, 5, 200), landscape, layer="landscape"),
    ])
    # Owned by the western neighbour, reaching 2 blocks into region (0, 0).
    crossing = np.ones((4, 1, 1), dtype=bool)
    write_proposals(proposals_dir, (-1, 0), [make_proposal("crossing", (-2, 5, 100), crossing)])

    columns, stats = rasterize_region_proposal_columns(proposals_dir, (0, 0), [0, 64], tile_y=64)

    assert columns.shape == (2, 512, 512)
    assert sorted(map(tuple, np.argwhere(columns[0]))) == [(0, 100), (1, 100), (10, 20)]
    assert sorted(map(tuple, np.argwhere(columns[1]))) == [(11, 22)]
    assert stats["proposals"] == 2
    assert stats["skipped_landscape"] == 1

    with_landscape, stats = rasterize_region_proposal_columns(
        proposals_dir, (0, 0), [0, 64], tile_y=64, include_landscape=True
    )
    assert with_landscape[0, 200:202, 200:202].all()
    assert stats["skipped_landscape"] == 0

    assert list_proposal_regions(proposals_dir) == [(-1, 0), (0, 0)]


def test_build_proposal_bev_pair_dataset_labels_positive_negative_and_ignored(tmp_path, monkeypatch):
    ids, palette_path = make_palette(tmp_path)
    clean_world = tmp_path / "clean_world"
    target_world = tmp_path / "target_world"
    for world in (clean_world, target_world):
        (world / "region").mkdir(parents=True)
        (world / "region" / "r.0.0.mca").write_bytes(b"")

    ground = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    ground[:, :4, :] = ids["dirt"]
    built = ground.copy()
    built[3:7, 4:6, 3:7] = ids["bricks"]   # the proposal: 16 columns
    built[12, 4, 12] = ids["dirt"]         # changed, but in no proposal

    def fake_load_region_sections(path, _palette):
        if "target_world" in str(path):
            return {(0, 0): {0: built}, (1, 0): {0: ground}}
        return {(0, 0): {0: ground}, (1, 0): {0: ground}}

    monkeypatch.setattr(
        "mcwiz_data.detection.proposal_bev_pairs.load_region_sections",
        fake_load_region_sections,
    )
    proposals_dir = tmp_path / "proposals"
    write_proposals(proposals_dir, (0, 0), [
        make_proposal("house", (3, 4, 3), np.ones((4, 2, 4), dtype=bool)),
    ])

    output_dir = tmp_path / "dataset"
    result = build_proposal_bev_pair_dataset(
        clean_world,
        target_world,
        proposals_dir,
        output_dir,
        palette_path,
        tile_shape=(16, 16, 16),
        x_stride=16,
        z_stride=16,
        y_stride=16,
        y_min=0,
        y_max=16,
        min_positive_columns=4,
        negative_ratio=1.0,
        min_background_per_region=1,
    )

    assert result["samples"] == 2
    assert result["positive_samples"] == 1
    assert result["background_samples"] == 1
    assert result["positive_unchanged_ratio"] == 0.0

    manifest = json.loads((output_dir / "manifest.json").read_text())
    by_kind = {entry["kind"]: entry for entry in manifest}
    assert by_kind["positive"]["region"] == "r.0.0.mca"
    assert (by_kind["positive"]["world_x"], by_kind["positive"]["world_z"]) == (0, 0)
    assert (by_kind["background"]["world_x"], by_kind["background"]["world_z"]) == (16, 0)

    positive = np.load(output_dir / by_kind["positive"]["file"])
    assert positive["features"].shape == (len(BEV_FEATURE_NAMES), 16, 16)
    assert positive["label_mask"].sum() == 16
    assert positive["label_mask"][3:7, 3:7].all()
    assert positive["weak_mask"].sum() == 17
    # The stray changed column gets no loss: it is neither positive nor negative.
    assert positive["loss_mask"][12, 12] == 0
    assert positive["loss_mask"].sum() == 255
    assert positive["hard_negative_mask"].sum() == 0
    # Every positive column carries the size of its proposal: 4 x 2 x 4 voxels.
    assert (positive["proposal_voxels"][3:7, 3:7] == 32).all()
    assert np.array_equal(positive["proposal_voxels"] > 0, positive["label_mask"].astype(bool))

    background = np.load(output_dir / by_kind["background"]["file"])
    assert background["label_mask"].sum() == 0
    assert background["loss_mask"].all()
    assert background["proposal_voxels"].sum() == 0

    config = json.loads((output_dir / "config.json").read_text())
    assert config["proposal_voxels"] is True
    assert config["source"] == "weak_proposal_pairs"
    assert config["in_channels"] == len(BEV_FEATURE_NAMES)
    assert config["regions"] == ["r.0.0"]


def test_split_indices_by_region_keeps_regions_whole():
    manifest = (
        [{"region": "r.0.0.mca"}] * 4
        + [{"region": "r.1.0.mca"}] * 3
        + [{"region": "r.2.0.mca"}] * 3
    )

    train, val, val_regions = _split_indices_by_region(manifest, val_ratio=0.3, seed=1)

    assert sorted(train + val) == list(range(10))
    assert not set(train) & set(val)
    assert val_regions
    assert {manifest[i]["region"] for i in val} == set(val_regions)
    assert not {manifest[i]["region"] for i in train} & set(val_regions)
    assert train, "at least one region must stay in train"

    with pytest.raises(ValueError):
        _split_indices_by_region([{"region": "r.0.0.mca"}] * 3, val_ratio=0.3, seed=1)


def test_train_bev_pairs_region_split_smoke(tmp_path):
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    manifest = []
    for i in range(4):
        features = np.zeros((len(BEV_FEATURE_NAMES), 16, 16), dtype=np.float32)
        features[0, 4:8, 4:8] = 1.0
        label = np.zeros((16, 16), dtype=np.uint8)
        label[4:8, 4:8] = 1
        fname = f"proposal_{i:06d}.npz"
        np.savez_compressed(
            data_dir / fname,
            features=features,
            weak_mask=label,
            label_mask=label,
            hard_negative_mask=np.zeros((16, 16), dtype=np.uint8),
            loss_mask=np.ones((16, 16), dtype=np.uint8),
            category_mask=np.zeros((16, 16), dtype=np.int16),
        )
        manifest.append({"file": fname, "region": f"r.{i % 2}.0.mca"})
    (data_dir / "manifest.json").write_text(json.dumps(manifest))
    (data_dir / "config.json").write_text(json.dumps({
        "feature_names": list(BEV_FEATURE_NAMES),
        "in_channels": len(BEV_FEATURE_NAMES),
        "tile_shape": [16, 16, 16],
    }))

    output_dir = tmp_path / "model"
    result = train_bev_pairs(
        data_dir=data_dir,
        output_dir=output_dir,
        target_mode="label",
        base_channels=2,
        epochs=1,
        batch_size=2,
        val_ratio=0.5,
        pos_weight=1.0,
        split_by="region",
        device="cpu",
    )

    config = json.loads((output_dir / "config.json").read_text())
    assert config["split_by"] == "region"
    assert config["norm"] == "group"
    assert len(config["val_regions"]) == 1
    assert config["train_samples"] == 2 and config["val_samples"] == 2
    assert set(config["best_metrics"]) >= {"iou", "precision", "recall", "f1"}
    assert result["val_regions"] == config["val_regions"]

    report = evaluate_bev_pairs(data_dir, output_dir, device="cpu")

    assert report["held_out"] is True
    assert report["regions"] == [normalize_region_name(config["val_regions"][0])]
    assert report["samples"] == 2
    assert report["positive_columns"] == 2 * 16
    assert report["negative_columns"] == 2 * (256 - 16)
    assert {"model@0.5", "rule:crafted_or_functional"} <= set(report["metrics"])
    assert json.loads((output_dir / "eval.json").read_text())["samples"] == 2

    # Naming a training region is allowed, but the report must not call it held out.
    train_region = next(e["region"] for e in manifest if e["region"] not in config["val_regions"])
    assert evaluate_bev_pairs(data_dir, output_dir, regions=[train_region], device="cpu")["held_out"] is False


def test_group_norm_unet_has_no_batch_statistics():
    model = BEVUNet(in_channels=len(BEV_FEATURE_NAMES), base_channels=2, norm="group")

    assert not any(isinstance(module, torch.nn.BatchNorm2d) for module in model.modules())
    assert not any("running_mean" in key for key in model.state_dict())
    # Same output for a tile whether it is scored alone or inside a batch.
    model.train(True)
    batch = torch.randn(3, len(BEV_FEATURE_NAMES), 16, 16)
    assert torch.allclose(model(batch)[:1], model(batch[:1]), atol=1e-5)

    with pytest.raises(ValueError):
        BEVUNet(in_channels=4, base_channels=2, norm="layer")


def test_bev_scanner_loads_group_norm_model(tmp_path):
    _, palette_path = make_palette(tmp_path)
    model = BEVUNet(in_channels=len(BEV_FEATURE_NAMES), base_channels=2, norm="group")
    model_path = tmp_path / "bev_unet.pt"
    torch.save(model.state_dict(), model_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "in_channels": len(BEV_FEATURE_NAMES),
        "base_channels": 2,
        "norm": "group",
        "tile_shape": [16, 16, 16],
    }))

    scanner = BEVWorldScanner(model_path, config_path, palette_path, device="cpu")

    assert scanner.model.norm == "group"


def test_normalize_region_name_accepts_all_spellings():
    assert normalize_region_name("r.-3.-4.mca") == "r.-3.-4"
    assert normalize_region_name("r.-3.-4") == "r.-3.-4"
    assert normalize_region_name("-3,-4") == "r.-3.-4"


def test_rasterize_region_proposal_sizes_uses_whole_proposal_and_largest_wins(tmp_path):
    proposals_dir = tmp_path / "proposals"
    write_proposals(proposals_dir, (0, 0), [
        make_proposal("big", (10, 5, 10), np.ones((3, 1, 3), dtype=bool)),      # 9 voxels
        make_proposal("speck", (12, 5, 12), np.ones((1, 1, 1), dtype=bool)),    # 1 voxel, under "big"
        make_proposal("pole", (30, 5, 30), np.ones((1, 2, 1), dtype=bool)),     # 2 voxels
    ])
    # 4 voxels, owned by the western neighbour, 2 of them inside region (0, 0).
    write_proposals(proposals_dir, (-1, 0), [
        make_proposal("crossing", (-2, 5, 100), np.ones((4, 1, 1), dtype=bool)),
    ])

    sizes, stats = rasterize_region_proposal_sizes(proposals_dir, (0, 0), [0], tile_y=64)

    assert sizes.shape == (1, 512, 512)
    assert (sizes[0, 10:13, 10:13] == 9).all()
    assert sizes[0, 30, 30] == 2
    # The part inside this region is 2 voxels, but the proposal is 4.
    assert sizes[0, 0, 100] == 4 and sizes[0, 1, 100] == 4
    assert int((sizes > 0).sum()) == 9 + 1 + 2
    assert stats["proposals"] == 4

    limited, stats = rasterize_region_proposal_sizes(proposals_dir, (0, 0), [0], tile_y=64, min_proposal_voxels=3)
    assert limited[0, 30, 30] == 0
    assert (limited[0, 10:13, 10:13] == 9).all()
    assert limited[0, 0, 100] == 4
    assert stats["skipped_small"] == 2

    columns, _ = rasterize_region_proposal_columns(proposals_dir, (0, 0), [0], tile_y=64)
    assert np.array_equal(columns, sizes > 0)


def write_sized_dataset(data_dir, with_sizes=True):
    """Four 16 x 16 tiles in two regions: a 16-column build of 100 voxels and a 1-column speck of 5."""
    data_dir.mkdir()
    manifest = []
    for i in range(4):
        features = np.zeros((len(BEV_FEATURE_NAMES), 16, 16), dtype=np.float32)
        features[0, 4:8, 4:8] = 1.0
        label = np.zeros((16, 16), dtype=np.uint8)
        label[4:8, 4:8] = 1
        label[1, 1] = 1
        sizes = np.zeros((16, 16), dtype=np.uint32)
        sizes[4:8, 4:8] = 100
        sizes[1, 1] = 5
        arrays = dict(
            features=features,
            weak_mask=label,
            label_mask=label,
            hard_negative_mask=np.zeros((16, 16), dtype=np.uint8),
            loss_mask=np.ones((16, 16), dtype=np.uint8),
            category_mask=np.zeros((16, 16), dtype=np.int16),
        )
        if with_sizes:
            arrays["proposal_voxels"] = sizes
        fname = f"proposal_{i:06d}.npz"
        np.savez_compressed(data_dir / fname, **arrays)
        manifest.append({"file": fname, "region": f"r.{i % 2}.0.mca"})
    (data_dir / "manifest.json").write_text(json.dumps(manifest))
    config = {
        "feature_names": list(BEV_FEATURE_NAMES),
        "in_channels": len(BEV_FEATURE_NAMES),
        "tile_shape": [16, 16, 16],
    }
    if with_sizes:
        config["proposal_voxels"] = True
    (data_dir / "config.json").write_text(json.dumps(config))


def test_paired_dataset_min_proposal_voxels_ignores_small_proposals(tmp_path):
    data_dir = tmp_path / "dataset"
    write_sized_dataset(data_dir)

    unfiltered = PairedBEVDataset(data_dir, target_mode="label")[0]
    assert unfiltered["mask"].sum() == 17
    assert unfiltered["loss_mask"].sum() == 256

    filtered = PairedBEVDataset(data_dir, target_mode="label", min_proposal_voxels=10)[0]
    assert filtered["mask"].sum() == 16
    assert filtered["mask"][0, 1, 1] == 0
    # Ignored, not negative: the speck column gets no loss at all.
    assert filtered["loss_mask"][0, 1, 1] == 0
    assert filtered["loss_mask"].sum() == 255
    # The sizes stay unfiltered so an evaluation can still report the small proposals.
    assert filtered["proposal_voxels"][0, 1, 1] == 5
    assert filtered["proposal_voxels"][0, 4, 4] == 100

    no_sizes = tmp_path / "old_dataset"
    write_sized_dataset(no_sizes, with_sizes=False)
    assert "proposal_voxels" not in PairedBEVDataset(no_sizes, target_mode="label")[0]
    with pytest.raises(ValueError, match="proposal sizes"):
        PairedBEVDataset(no_sizes, target_mode="label", min_proposal_voxels=10)


def test_dice_loss_counts_samples_without_positives_as_zero():
    logits = torch.zeros(2, 1, 4, 4, requires_grad=True)   # probability 0.5 everywhere
    target = torch.zeros(2, 1, 4, 4)
    target[0, 0, 0, :] = 1.0                                # sample 0: 4 positives, sample 1: none

    # Sample 0: intersection 2, sums 8 + 4 -> Dice 1/3. Sample 1 adds 0, the divisor stays 2.
    assert dice_loss(logits, target).item() == pytest.approx((1 - 1 / 3) / 2, abs=1e-5)

    empty = dice_loss(logits, torch.zeros(2, 1, 4, 4))
    assert empty.item() == 0.0
    empty.backward()                                        # still part of the graph

    # A loss mask that hides every positive makes the sample empty as well.
    hidden = torch.ones(2, 1, 4, 4)
    hidden[0, 0, 0, :] = 0.0
    assert dice_loss(logits, target, loss_mask=hidden).item() == 0.0


def test_split_indices_by_named_regions_holds_out_exactly_those_regions():
    manifest = (
        [{"region": "r.0.0.mca"}] * 2
        + [{"region": "r.1.0.mca"}] * 2
        + [{"region": "r.-2.3.mca"}] * 1
    )

    train, val, val_regions = _split_indices_by_named_regions(manifest, ["r.1.0", "-2,3", "r.9.9.mca"])

    assert train == [0, 1]
    assert val == [2, 3, 4]
    # Regions without samples are not reported as held out.
    assert val_regions == ["r.-2.3.mca", "r.1.0.mca"]

    with pytest.raises(ValueError, match="None of the requested"):
        _split_indices_by_named_regions(manifest, ["r.9.9"])
    with pytest.raises(ValueError, match="nothing is left"):
        _split_indices_by_named_regions(manifest, ["r.0.0", "r.1.0", "r.-2.3"])


def test_train_and_eval_with_min_proposal_voxels_and_named_val_regions(tmp_path):
    data_dir = tmp_path / "dataset"
    write_sized_dataset(data_dir)
    output_dir = tmp_path / "model"

    result = train_bev_pairs(
        data_dir=data_dir,
        output_dir=output_dir,
        target_mode="label",
        base_channels=2,
        epochs=1,
        batch_size=2,
        pos_weight=1.0,
        split_by="region",
        device="cpu",
        min_proposal_voxels=10,
        val_regions=["r.1.0"],
    )

    config = json.loads((output_dir / "config.json").read_text())
    assert config["min_proposal_voxels"] == 10
    assert config["val_regions"] == ["r.1.0.mca"]
    assert result["val_samples"] == 2 and result["train_samples"] == 2

    report = evaluate_bev_pairs(data_dir, output_dir, device="cpu")
    assert report["min_proposal_voxels"] == 10
    assert report["held_out"] is True
    # The speck is ignored: 16 positives and 239 negatives per tile.
    assert report["positive_columns"] == 2 * 16
    assert report["negative_columns"] == 2 * 239
    assert report["unlabeled_columns"] == 2
    assert [(row["min_columns"], row["max_columns"], row["tiles"]) for row in report["by_tile_positive_columns"]] == [
        (16, 63, 2),
    ]
    # Recall by size still lists the speck, although it is below the limit.
    assert [(row["min_voxels"], row["max_voxels"], row["columns"]) for row in report["recall_by_proposal_voxels"]] == [
        (1, 15, 2),
        (64, 127, 2 * 16),
    ]
    assert all(0.0 <= row["recall"] <= 1.0 for row in report["recall_by_proposal_voxels"])

    # Scoring against the unfiltered labels is an explicit choice.
    unfiltered = evaluate_bev_pairs(data_dir, output_dir, device="cpu", min_proposal_voxels=0)
    assert unfiltered["positive_columns"] == 2 * 17
    assert [(row["min_columns"], row["tiles"]) for row in unfiltered["by_tile_positive_columns"]] == [(16, 2)]

    with pytest.raises(ValueError, match="split_by='region'"):
        train_bev_pairs(data_dir=data_dir, output_dir=tmp_path / "bad", epochs=1, device="cpu",
                        val_regions=["r.1.0"])
