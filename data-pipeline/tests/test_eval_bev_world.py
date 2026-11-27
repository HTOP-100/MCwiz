from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_features import BEV_FEATURE_NAMES
from mcwiz_data.detection.diff_proposals import DiffProposal
from mcwiz_data.detection.eval_bev_world import (
    COLUMN_CLASSES,
    evaluate_bev_world,
    score_region,
    summarize_world_scores,
)
from mcwiz_data.detection.seg_model import BEVUNet
from mcwiz_data.io.unified import BlockState


def make_reference():
    """One window of 512 x 512 columns with one column group of every class."""
    sizes = np.zeros((1, 512, 512), dtype=np.uint32)
    changed = np.zeros((1, 512, 512), dtype=bool)
    significant = np.zeros((1, 512, 512), dtype=bool)
    kinds = np.zeros((1, 512, 512), dtype=np.int16)

    sizes[0, 0:8, 0:8] = 500          # a build: 64 positive columns
    changed[0, 0:8, 0:8] = True
    significant[0, 0:8, 0:8] = True
    sizes[0, 20:22, 20:22] = 10       # a speck: 4 columns of a small proposal
    changed[0, 20:22, 20:22] = True
    significant[0, 20:22, 20:22] = True
    changed[0, 40:48, 40:48] = True   # 64 columns of grass that grew differently
    changed[0, 60:62, 60:62] = True   # 4 columns somebody dug in, in no proposal
    significant[0, 60:62, 60:62] = True
    kinds[0, 100:110, 100:110] = 1    # a village piece nobody touched: 100 unchanged columns
    return {
        "proposal_sizes": sizes,
        "changed": changed,
        "significant": significant,
        "structure_kinds": kinds,
        "kinds": ["village"],
    }


def test_score_region_sorts_columns_into_classes_and_counts_blobs():
    reference = make_reference()
    probs = np.zeros((1, 512, 512), dtype=np.float32)
    probs[0, 0:8, 0:4] = 0.9          # half of the build
    probs[0, 40:44, 40:44] = 0.9      # 16 columns of the grass: a false blob
    probs[0, 100:105, 100:105] = 0.6  # 25 columns of the village: a false blob
    probs[0, 20, 20] = 0.9            # one column of the speck: too small to be a blob
    probs[0, 300, 300] = 0.4          # only counts at threshold 0.3

    scored = score_region(probs, reference, [0.3, 0.5], min_proposal_voxels=128, min_blob_columns=16)
    counts = scored["0.5"]

    # [tp, fp, fn] at 0.5: 32 of the 64 build columns, 16 + 25 false ones, 32 missed.
    assert counts["confusion"][0] == [32, 41, 32]
    assert scored["0.3"]["confusion"][0] == [32, 42, 32]
    # The lone column at 0.4 is too small to be a blob at any threshold.
    assert scored["0.3"]["blobs"] == counts["blobs"]
    by_class = dict(zip(COLUMN_CLASSES, counts["classes"][0]))
    assert by_class["positive"] == [64, 32]
    assert by_class["small_proposal"] == [4, 1]
    assert by_class["noise_only"] == [64, 16]
    assert by_class["significant_unlabelled"] == [4, 0]
    assert by_class["unchanged"] == [512 * 512 - 64 - 4 - 64 - 4, 25]
    # Recall by proposal size covers every proposal: the speck is in the 1..15 bucket.
    assert counts["sizes"][0] == [4, 1]
    assert counts["sizes"][5] == [64, 32]
    # Three blobs of 16 or more columns; the two without a significant change are false.
    assert counts["blobs"] == [3, 32 + 16 + 25, 2, 16 + 25, 0]
    assert counts["structures"]["village"] == [100, 25, 0, 0]

    # With every proposal counted as positive the speck joins the positives.
    all_sizes = score_region(probs, reference, [0.5], min_proposal_voxels=0)
    assert all_sizes["0.5"]["confusion"][0] == [33, 41, 35]

    summary = summarize_world_scores({"r.0.0": scored, "r.1.0": scored}, [0.3, 0.5], [0])
    assert summary["metrics"]["model@0.5"]["tp"] == 64
    assert summary["metrics"]["model@0.5"]["precision"] == pytest.approx(32 / 73)
    assert summary["by_y_window"][0]["recall"] == pytest.approx(0.5)
    assert summary["columns"]["noise_only"] == {"columns": 128, "predicted": 32, "predicted_ratio": 0.25}
    assert summary["blobs"]["false_blobs"] == 4
    assert summary["structures"]["village"]["negative_predicted_ratio"] == pytest.approx(0.25)
    assert summary["structures"]["village"]["positive_recall"] is None
    assert [row["min_voxels"] for row in summary["recall_by_proposal_voxels"]] == [1, 256]
    # Every threshold gets the full summary, so models can be compared at matched recall.
    assert set(summary["by_threshold"]) == {"0.3", "0.5"}
    assert summary["by_threshold"]["0.3"]["rates"]["fp"] == 84
    assert summary["by_threshold"]["0.5"]["blobs"] == summary["blobs"]


def test_score_region_counts_proposal_columns_far_from_any_real_change_as_negatives():
    reference = make_reference()
    # Moss around a generated mineshaft: the proposal filters kept 100 columns, yet the only thing a
    # player did there is take one plank.
    reference["proposal_sizes"][0, 200:210, 200:210] = 300
    reference["changed"][0, 200:210, 200:210] = True
    reference["significant"][0, 200, 200] = True
    probs = np.zeros((1, 512, 512), dtype=np.float32)
    probs[0, 200:210, 200:210] = 0.9

    counts = score_region(probs, reference, [0.5], min_proposal_voxels=128, quiet_radius=3)["0.5"]

    # The 4 x 4 columns within three of the plank stay positive, the other 84 are false positives.
    by_class = dict(zip(COLUMN_CLASSES, counts["classes"][0]))
    assert by_class["positive"] == [64 + 16, 16]
    assert by_class["quiet_proposal"] == [84, 84]
    assert by_class["noise_only"] == [64, 0]
    assert counts["confusion"][0] == [16, 84, 64]
    assert counts["sizes"][5] == [64 + 16, 16]

    as_before = score_region(probs, reference, [0.5], min_proposal_voxels=128, quiet_radius=-1)["0.5"]
    by_class = dict(zip(COLUMN_CLASSES, as_before["classes"][0]))
    assert by_class["positive"] == [64 + 100, 100] and by_class["quiet_proposal"] == [0, 0]
    assert as_before["confusion"][0] == [100, 0, 64]


def test_evaluate_bev_world_runs_a_model_and_reuses_the_reference(tmp_path, monkeypatch):
    palette = BlockPalette()
    air = palette.get_or_add(BlockState("minecraft:air"))
    dirt = palette.get_or_add(BlockState("minecraft:dirt"))
    bricks = palette.get_or_add(BlockState("minecraft:stone_bricks"))
    palette_path = tmp_path / "palette.json"
    palette.save(palette_path)

    clean_world = tmp_path / "clean_world"
    target_world = tmp_path / "target_world"
    for world in (clean_world, target_world):
        (world / "region").mkdir(parents=True)
        (world / "region" / "r.0.0.mca").write_bytes(b"")
    ground = np.full((16, 16, 16), air, dtype=np.int32)
    ground[:, :4, :] = dirt
    built = ground.copy()
    built[3:7, 4:6, 3:7] = bricks
    loads = []

    def fake_load_region_sections(path, _palette):
        loads.append(str(path))
        if "target_world" in str(path):
            return {(0, 0): {0: built}, (1, 0): {0: ground}}
        return {(0, 0): {0: ground}, (1, 0): {0: ground}}

    monkeypatch.setattr("mcwiz_data.detection.eval_bev_world.load_region_sections", fake_load_region_sections)
    proposals_dir = tmp_path / "proposals"
    proposals_dir.mkdir()
    house = DiffProposal(
        id="house", parent_id=None, origin=(3, 4, 3), shape=(4, 2, 4), mask=np.ones((4, 2, 4), dtype=bool),
        stats={"component_layer": "object"}, category_hint="unknown_modified",
    )
    (proposals_dir / "r.0.0.jsonl").write_text(json.dumps(house.to_json()) + "\n")

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    torch.manual_seed(0)
    # The structure channel is the 17th input; the feature version comes from the config too.
    model = BEVUNet(in_channels=len(BEV_FEATURE_NAMES) + 1, base_channels=2, norm="group")
    torch.save(model.state_dict(), model_dir / "bev_unet.pt")
    (model_dir / "config.json").write_text(json.dumps({
        "in_channels": len(BEV_FEATURE_NAMES) + 1,
        "base_channels": 2,
        "norm": "group",
        "tile_shape": [16, 16, 16],
        "feature_version": 2,
        "structure_channel": True,
        "val_regions": ["r.0.0.mca"],
        "min_proposal_voxels": 0,
    }))
    structures = [{"region": "r.0.0", "id": "minecraft:village_plains", "pieces": [
        {"template": "house", "bbox": [16, 0, 0, 23, 8, 7]},
    ]}]

    kwargs = dict(
        target_world_dir=target_world, clean_world_dir=clean_world, proposals_dir=proposals_dir,
        model_dir=model_dir, palette_path=palette_path, structures=structures,
        reference_dir=tmp_path / "reference", y_min=0, y_max=16, device="cpu",
    )
    result = evaluate_bev_world(**kwargs)

    assert result["held_out"] is True
    assert result["regions"] == ["r.0.0"]
    assert result["columns"]["positive"]["columns"] == 16
    assert result["columns"]["noise_only"]["columns"] == 0
    assert result["columns"]["unchanged"]["columns"] == 512 * 512 - 16
    assert result["structures"]["village"]["negative_columns"] == 64
    assert set(result["metrics"]) == {f"model@{t:g}" for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)}
    assert json.loads((model_dir / "eval_world.json").read_text())["regions"] == ["r.0.0"]
    assert sum("clean_world" in path for path in loads) == 1

    # The second run takes the comparison with the clean world from the cache.
    again = evaluate_bev_world(**kwargs)
    assert sum("clean_world" in path for path in loads) == 1
    assert again["metrics"] == result["metrics"]

    # A cache made for other proposals must not be reused silently.
    other = tmp_path / "other_proposals"
    other.mkdir()
    with pytest.raises(ValueError, match="another directory"):
        evaluate_bev_world(**{**kwargs, "proposals_dir": other})
