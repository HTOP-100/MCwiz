from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_features import BEV_FEATURE_NAMES
from mcwiz_data.detection.bev_features import BEVFeatureExtractor
from mcwiz_data.detection.bev_proposals import (
    export_bev_proposals,
    non_air_lookup,
    predict_region_columns,
    proposals_from_predictions,
)
from mcwiz_data.detection.bev_scanner import REGION_SIZE
from mcwiz_data.detection.proposal_bev_pairs import decode_mask_bits_fast, iter_proposal_entries
from mcwiz_data.detection.seg_model import BEVUNet
from mcwiz_data.io.unified import BlockState


Y_STARTS = [0, 16]
TILE_Y = 16


def empty_inputs():
    predicted = np.zeros((len(Y_STARTS), REGION_SIZE, REGION_SIZE), dtype=bool)
    non_air = np.zeros((REGION_SIZE, len(Y_STARTS) * TILE_Y, REGION_SIZE), dtype=bool)
    scores = np.zeros(predicted.shape, dtype=np.float32)
    return predicted, non_air, scores


def decode(entry):
    dims = entry["dimensions"]
    shape = (dims["width"], dims["height"], dims["length"])
    return decode_mask_bits_fast(entry["mask_bits_base64"], shape)


def test_proposals_from_predictions_places_non_cubic_mask_at_world_coordinates():
    # A 3 x 21 x 5 mask with isolated voxels at asymmetric coordinates, so an
    # axis swap or a bit-order mix-up moves at least one voxel.
    predicted, non_air, scores = empty_inputs()
    predicted[0, 5:8, 10:15] = True
    predicted[0, 5, 14] = False            # 14 columns, not a full rectangle
    predicted[1, 6, 12] = True             # one column also predicted one window up
    scores[predicted] = 0.75

    non_air[:, 0:2, :] = True              # two layers of ground everywhere
    non_air[7, 2:9, 14] = True             # a pole in a predicted column
    non_air[5, 5, 14] = True               # a block in a column that is not predicted
    non_air[6, 20, 12] = True              # inside the upper predicted window
    non_air[5, 22, 10] = True              # same height, column not predicted up there

    proposals, stats = proposals_from_predictions(
        predicted, non_air, scores, region=(2, -1), y_starts=Y_STARTS, tile_y=TILE_Y,
        id_prefix="bev-test", min_area=4,
    )

    assert stats["proposals"] == 1
    assert stats["predicted_columns"] == 14
    assert stats["columns_without_blocks"] == 0
    entry = proposals[0].to_json()
    assert entry["id"] == "bev-test-r2.-1-c0000"
    assert entry["parent_id"] is None
    assert entry["origin"] == {"x": 2 * 512 + 5, "y": 0, "z": -512 + 10}
    assert entry["dimensions"] == {"width": 3, "height": 21, "length": 5}
    assert entry["stats"]["y_windows"] == [0, 16]
    assert entry["stats"]["component_layer"] == "object"

    expected = np.zeros((3, 21, 5), dtype=bool)
    expected[:, 0:2, :] = True
    expected[0, :, 4] = False              # column (5, 14) is not predicted
    expected[2, 2:9, 4] = True             # the pole
    expected[1, 20, 2] = True              # the block in the upper window
    assert np.array_equal(decode(entry), expected)
    assert entry["included_blocks"] == int(expected.sum())


def test_proposals_from_predictions_drops_small_components_and_cuts_wide_ones():
    predicted, non_air, scores = empty_inputs()
    non_air[:, 0, :] = True
    predicted[0, 100:140, 200:203] = True  # 40 x 3 strip, cut at 16 columns
    predicted[0, 300:302, 300] = True      # 2 columns, below min_area
    scores[predicted] = 0.9

    proposals, stats = proposals_from_predictions(
        predicted, non_air, scores, region=(0, 0), y_starts=Y_STARTS, tile_y=TILE_Y,
        id_prefix="bev-test", min_area=4, max_component_x=16, max_component_z=16,
    )

    assert stats["components"] == 2
    assert stats["dropped_small_components"] == 1
    assert stats["dropped_small_columns"] == 2
    assert [proposal.id for proposal in proposals] == [
        "bev-test-r0.0-c0000-p0", "bev-test-r0.0-c0000-p1", "bev-test-r0.0-c0000-p2",
    ]
    assert all(proposal.parent_id == "bev-test-r0.0-c0000" for proposal in proposals)
    assert [proposal.origin for proposal in proposals] == [(100, 0, 200), (116, 0, 200), (132, 0, 200)]
    assert [proposal.shape for proposal in proposals] == [(16, 1, 3), (16, 1, 3), (8, 1, 3)]
    assert stats["proposal_columns"] == 120
    assert stats["proposal_voxels"] == 120


def test_proposals_from_predictions_counts_predicted_columns_without_blocks():
    predicted, non_air, scores = empty_inputs()
    predicted[1, 0:4, 0:4] = True          # predicted in the upper window only
    non_air[0:4, 0:16, 0:2] = True         # blocks only below it
    non_air[0:2, 16, 0:4] = True           # 8 columns hold a block in the upper window
    scores[predicted] = 0.6

    proposals, stats = proposals_from_predictions(
        predicted, non_air, scores, region=(0, 0), y_starts=Y_STARTS, tile_y=TILE_Y,
        id_prefix="bev-test", min_area=4,
    )

    assert stats["columns_without_blocks"] == 8
    assert len(proposals) == 1
    assert proposals[0].origin == (0, 16, 0)
    assert proposals[0].shape == (2, 1, 4)


def test_non_air_lookup_treats_every_air_variant_as_air():
    palette = BlockPalette()
    air = palette.get_or_add(BlockState("minecraft:air"))
    cave_air = palette.get_or_add(BlockState("minecraft:cave_air"))
    water = palette.get_or_add(BlockState("minecraft:water"))
    stone = palette.get_or_add(BlockState("minecraft:stone"))

    table = non_air_lookup(palette)

    assert not table[air] and not table[cave_air]
    assert table[water] and table[stone]


class EdgeDistanceModel(torch.nn.Module):
    """Answers every column with how far it lies from the edge of the tile it was given in.

    An eighth of the distance as the logit, so that 31 blocks are still told from 16 after the sigmoid.
    """

    def forward(self, batch):
        size = batch.shape[-1]
        along = torch.minimum(torch.arange(size), size - 1 - torch.arange(size)).float()
        plane = torch.minimum(along[:, None], along[None, :])
        return (plane / 8).expand(batch.shape[0], 1, size, size)


def test_predict_region_columns_with_overlap_answers_each_column_from_the_tile_that_centres_it():
    palette = BlockPalette()
    air = palette.get_or_add(BlockState("minecraft:air"))
    dirt = palette.get_or_add(BlockState("minecraft:dirt"))
    ground = np.full((16, 16, 16), air, dtype=np.int32)
    ground[:, :4, :] = dirt
    chunks = {(cx, cz): {0: ground} for cx in range(32) for cz in range(32)}
    extractor = BEVFeatureExtractor.from_palette(palette)
    model = EdgeDistanceModel()

    def predict(overlap):
        return predict_region_columns(model, chunks, extractor, [0], (64, 16, 64), air, "cpu", overlap=overlap)[0]

    def distance(tensor_value):
        return float(torch.sigmoid(torch.tensor(float(tensor_value) / 8)))

    plain, centred = predict(False), predict(True)
    # Without overlap every tile shows its own edges: the outermost row answers with distance 0.
    along = np.minimum(np.arange(64), 63 - np.arange(64))
    tile = np.minimum(along[:, None], along[None, :])
    assert np.allclose(plain, 1 / (1 + np.exp(-np.tile(tile, (8, 8)) / 8)), atol=1e-6)
    # With it, a column at least a quarter of a tile inside the region is at least that far from its tile edge.
    assert centred[16:496, 16:496].min() >= distance(16) - 1e-6
    # x 64 is the first row of its tile and row 32 of the shifted one; z 100 is 27 from its edge and stays.
    assert centred[64, 100] == pytest.approx(distance(27)) and plain[64, 100] == pytest.approx(distance(0))
    assert centred[64, 96] == pytest.approx(distance(31)) and centred[63, 96] == pytest.approx(distance(31))
    # Along the region border no shifted tile exists, so those columns keep the unshifted answer.
    assert np.array_equal(centred[:16, :16], plain[:16, :16])
    assert centred[5, 100] == pytest.approx(distance(5)) and centred[100, 510] == pytest.approx(distance(1))
    # A column in the inner half of its tile is not predicted again.
    assert np.array_equal(centred[16:48, 16:48], plain[16:48, 16:48])


class CountingModel(torch.nn.Module):
    """Answers every column with one logit and counts the tiles it was asked about."""

    def __init__(self, logit):
        super().__init__()
        self.logit, self.tiles = logit, 0

    def forward(self, batch):
        self.tiles += batch.shape[0]
        return torch.full((batch.shape[0], 1, batch.shape[-2], batch.shape[-1]), self.logit)


def test_overlap_gate_predicts_shifted_tiles_only_where_the_unshifted_grid_saw_something():
    palette = BlockPalette()
    air = palette.get_or_add(BlockState("minecraft:air"))
    dirt = palette.get_or_add(BlockState("minecraft:dirt"))
    ground = np.full((16, 16, 16), air, dtype=np.int32)
    ground[:, :4, :] = dirt
    chunks = {(cx, cz): {0: ground} for cx in range(32) for cz in range(32)}
    extractor = BEVFeatureExtractor.from_palette(palette)

    def tiles_predicted(logit, **options):
        model = CountingModel(logit)
        predict_region_columns(model, chunks, extractor, [0], (64, 16, 64), air, "cpu", **options)
        return model.tiles

    assert tiles_predicted(-5.0) == 64
    # Probability 0.007 everywhere: under the gate, so no shifted tile is run.
    assert tiles_predicted(-5.0, overlap=True) == 64
    # Without a gate, or with every column over it, all three shifted grids are run: 7 x 8, 8 x 7, and 7 x 7 tiles.
    assert tiles_predicted(-5.0, overlap=True, overlap_gate=0.0) == 64 + 56 + 56 + 49
    assert tiles_predicted(0.0, overlap=True) == 64 + 56 + 56 + 49


def test_export_bev_proposals_writes_a_file_per_region_and_resumes(tmp_path, monkeypatch):
    palette = BlockPalette()
    air = palette.get_or_add(BlockState("minecraft:air"))
    dirt = palette.get_or_add(BlockState("minecraft:dirt"))
    palette_path = tmp_path / "palette.json"
    palette.save(palette_path)

    world = tmp_path / "world"
    (world / "region").mkdir(parents=True)
    for name in ("r.0.0.mca", "r.1.0.mca"):
        (world / "region" / name).write_bytes(b"")

    ground = np.full((16, 16, 16), air, dtype=np.int32)
    ground[:, :4, :] = dirt
    loads = []

    def fake_load_region_sections(path, _palette):
        loads.append(path.name)
        # r.0.0 holds one chunk of ground at chunk (2, 1); r.1.0 is empty.
        return {(2, 1): {0: ground}} if path.name == "r.0.0.mca" else {}

    monkeypatch.setattr(
        "mcwiz_data.detection.bev_proposals.load_region_sections",
        fake_load_region_sections,
    )

    model_dir = tmp_path / "tiny_model"
    model_dir.mkdir()
    model = BEVUNet(in_channels=len(BEV_FEATURE_NAMES), base_channels=2, norm="group")
    torch.save(model.state_dict(), model_dir / "bev_unet.pt")
    (model_dir / "config.json").write_text(json.dumps({
        "in_channels": len(BEV_FEATURE_NAMES),
        "base_channels": 2,
        "norm": "group",
        "tile_shape": [16, 16, 16],
        "val_regions": ["r.1.0.mca"],
    }))

    output_dir = tmp_path / "export"
    # Threshold 0 marks every column, whatever the untrained model says.
    result = export_bev_proposals(
        world, model_dir, palette_path, output_dir,
        threshold=0.0, min_area=4, y_min=0, y_max=16, device="cpu",
    )

    assert result["regions"] == 2
    assert result["held_out_regions"] == 1
    assert result["regions_with_proposals"] == 1
    entries = list(iter_proposal_entries(output_dir / "r.0.0.jsonl"))
    assert len(entries) == 1
    entry = entries[0]
    assert entry["format"] == "mcwiz_diff_proposal_v1"
    assert entry["id"].startswith("bev-tiny_model-r0.0-c0000")
    assert entry["tags"] == ["bev_model", "train_region"]
    assert entry["origin"] == {"x": 32, "y": 0, "z": 16}
    assert entry["dimensions"] == {"width": 16, "height": 4, "length": 16}
    assert decode(entry).all()
    assert entry["stats"]["held_out"] is False
    # A scanned region without predictions still gets its (empty) file.
    assert (output_dir / "r.1.0.jsonl").read_text() == ""

    loads.clear()
    resumed = export_bev_proposals(
        world, model_dir, palette_path, output_dir,
        threshold=0.0, min_area=4, y_min=0, y_max=16, device="cpu", resume=True,
    )
    assert loads == []
    assert resumed["resumed_regions"] == 2
    assert resumed["proposals"] == result["proposals"]


def test_export_bev_proposals_feeds_the_structure_channel(tmp_path, monkeypatch):
    palette = BlockPalette()
    air = palette.get_or_add(BlockState("minecraft:air"))
    dirt = palette.get_or_add(BlockState("minecraft:dirt"))
    palette_path = tmp_path / "palette.json"
    palette.save(palette_path)
    world = tmp_path / "world"
    (world / "region").mkdir(parents=True)
    (world / "region" / "r.0.0.mca").write_bytes(b"")
    ground = np.full((16, 16, 16), air, dtype=np.int32)
    ground[:, :4, :] = dirt
    monkeypatch.setattr(
        "mcwiz_data.detection.bev_proposals.load_region_sections",
        lambda path, _palette: {(0, 0): {0: ground}},
    )

    model_dir = tmp_path / "structure_model"
    model_dir.mkdir()
    # A model that looks at nothing but its 17th channel: it marks exactly the structure boxes.
    model = BEVUNet(in_channels=len(BEV_FEATURE_NAMES) + 1, base_channels=2, norm="group")
    seen = []

    class OnlyStructureChannel(torch.nn.Module):
        def forward(self, x):
            seen.append(tuple(x.shape))
            return (x[:, -1:, :, :] - 0.5) * 20

    torch.save(model.state_dict(), model_dir / "bev_unet.pt")
    (model_dir / "config.json").write_text(json.dumps({
        "in_channels": len(BEV_FEATURE_NAMES) + 1,
        "base_channels": 2,
        "norm": "group",
        "tile_shape": [16, 16, 16],
        "feature_version": 2,
        "structure_channel": True,
    }))
    monkeypatch.setattr(
        "mcwiz_data.detection.bev_proposals.BEVUNet",
        lambda **kwargs: type("Stub", (OnlyStructureChannel,), {"load_state_dict": lambda self, state: None})(),
    )
    structures = [{"region": "r.0.0", "id": "minecraft:village_plains", "pieces": [
        {"template": "house", "bbox": [2, 0, 3, 7, 5, 9]},
    ]}]

    output_dir = tmp_path / "export"
    result = export_bev_proposals(
        world, model_dir, palette_path, output_dir,
        min_area=4, y_min=0, y_max=16, device="cpu", structures=structures,
    )

    assert seen and all(shape[1] == len(BEV_FEATURE_NAMES) + 1 for shape in seen)
    assert result["proposals"] == 1
    entry = next(iter_proposal_entries(output_dir / "r.0.0.jsonl"))
    assert entry["origin"] == {"x": 2, "y": 0, "z": 3}
    assert entry["dimensions"] == {"width": 6, "height": 4, "length": 7}
