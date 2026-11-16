from __future__ import annotations

import json
import zlib

import numpy as np
import pytest
import torch

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_features import BEV_FEATURE_NAMES, BEVFeatureExtractor, top_solid_y
from mcwiz_data.detection.bev_scanner import (
    BEVWorldScanner,
    accumulate_probability_tile,
    assemble_tile,
    detections_from_probability,
    finalize_probability_map,
    unpack_section,
)
from mcwiz_data.detection.diff_proposals import (
    COMPONENT_SOURCE_ALL,
    COMPONENT_SOURCE_TARGET_SOLID,
    DiffProposal,
    REVIEW_ACCEPTED,
    REVIEW_REJECTED_HARD,
    RawRegionDiff,
    TrialChamberContext,
    build_diff_proposals_for_tile,
    build_column_mask,
    componentize_raw_mask_cache_directory,
    componentize_raw_region_diff,
    convert_raw_diffs_to_mask_regions,
    decode_mask_bits,
    encode_mask_bits,
    export_raw_mask_cache,
    generate_raw_diffs,
    verify_raw_mask_cache_against_target,
    load_raw_region_diff,
    load_review_records,
    pack_mask_bits,
    rasterize_review_records,
    read_raw_mask_region_header,
    read_raw_mask_region_tile,
    read_raw_mask_tile,
    repair_legacy_raw_region_section_axes,
    save_raw_region_diff,
    stitch_contextual_proposals,
    write_raw_mask_region_bundle,
    write_raw_mask_cache_manifest,
    unpack_mask_bits,
    write_raw_mask_tile,
)
from mcwiz_data.detection.paired_bev import (
    LabelBox,
    PAIRED_FEATURE_NAMES,
    build_feature_tensor,
    is_suspicious_unlabeled_mismatch,
    load_label_boxes,
    paired_features,
    rasterize_label_boxes,
    weak_modification_mask,
    window_starts,
)
from mcwiz_data.detection.seg_model import BEVUNet, segmentation_loss
from mcwiz_data.detection.synthetic_segmentation import (
    SyntheticBEVSegmentationDataset,
    paste_structure_on_terrain,
)
from mcwiz_data.detection.train_bev_pairs import PairedBEVDataset, train_bev_pairs
from mcwiz_data.io.unified import BlockState


def make_palette(tmp_path):
    palette = BlockPalette()
    ids = {
        "air": palette.get_or_add(BlockState("minecraft:air")),
        "dirt": palette.get_or_add(BlockState("minecraft:dirt")),
        "stone": palette.get_or_add(BlockState("minecraft:stone")),
        "bricks": palette.get_or_add(BlockState("minecraft:stone_bricks")),
        "chest": palette.get_or_add(BlockState("minecraft:chest")),
        "glass": palette.get_or_add(BlockState("minecraft:glass")),
    }
    path = tmp_path / "palette.json"
    palette.save(path)
    return palette, ids, path


def test_top_solid_y_empty_columns():
    solid = np.zeros((4, 8, 4), dtype=bool)
    solid[1, 3, 2] = True
    top = top_solid_y(solid)
    assert top[1, 2] == 3
    assert top[0, 0] == -1


def test_bev_features_include_functional_and_crafted_channels(tmp_path):
    palette, ids, _ = make_palette(tmp_path)
    blocks = np.full((8, 8, 8), ids["air"], dtype=np.int32)
    blocks[:, :3, :] = ids["dirt"]
    blocks[2:6, 3:6, 2:6] = ids["bricks"]
    blocks[3, 4, 3] = ids["chest"]

    extractor = BEVFeatureExtractor.from_palette(palette)
    features = extractor.extract(blocks)

    assert features.shape == (len(BEV_FEATURE_NAMES), 8, 8)
    crafted_idx = BEV_FEATURE_NAMES.index("crafted_fraction")
    functional_idx = BEV_FEATURE_NAMES.index("functional_fraction")
    assert features[crafted_idx, 3, 3] > 0
    assert features[functional_idx, 3, 3] > 0


def test_paste_structure_creates_mask(tmp_path):
    _, ids, _ = make_palette(tmp_path)
    terrain = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    terrain[:, :4, :] = ids["dirt"]
    structure = np.full((4, 4, 4), ids["air"], dtype=np.int32)
    structure[:, 0, :] = ids["bricks"]
    structure[0, :, :] = ids["bricks"]

    result = paste_structure_on_terrain(
        terrain, structure, air_id=ids["air"], rng=np.random.default_rng(1)
    )

    assert result.mask.any()
    assert result.bounds is not None
    assert result.volume.shape == terrain.shape


def test_synthetic_dataset_returns_training_pair(tmp_path):
    _, ids, palette_path = make_palette(tmp_path)
    terrain_dir = tmp_path / "terrain"
    structure_dir = tmp_path / "structures"
    terrain_dir.mkdir()
    structure_dir.mkdir()

    terrain = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    terrain[:, :4, :] = ids["dirt"]
    np.savez_compressed(terrain_dir / "terrain_0000.npz", blocks=terrain)
    (terrain_dir / "manifest.json").write_text(json.dumps([{"file": "terrain_0000.npz"}]))

    structure = np.full((5, 5, 5), ids["air"], dtype=np.int32)
    structure[:, 0, :] = ids["bricks"]
    structure[2, 1, 2] = ids["chest"]
    np.save(structure_dir / "house.npy", structure)
    (structure_dir / "manifest.json").write_text(json.dumps([{"file": "house.npy"}]))

    ds = SyntheticBEVSegmentationDataset(
        terrain_dir,
        structure_dir,
        palette_path=palette_path,
        samples_per_epoch=2,
        tile_shape=(16, 16, 16),
    )
    item = ds[0]
    assert item["features"].shape == (len(BEV_FEATURE_NAMES), 16, 16)
    assert item["mask"].shape == (1, 16, 16)
    assert item["mask"].sum() > 0


def test_bev_unet_forward_and_loss():
    model = BEVUNet(in_channels=len(BEV_FEATURE_NAMES), base_channels=4)
    features = torch.randn(2, len(BEV_FEATURE_NAMES), 16, 16)
    target = torch.zeros(2, 1, 16, 16)
    logits = model(features)
    loss = segmentation_loss(logits, target)

    assert logits.shape == target.shape
    assert torch.isfinite(loss)


def test_assemble_tile_across_chunk_boundary():
    left = np.ones((16, 16, 16), dtype=np.int32)
    right = np.full((16, 16, 16), 2, dtype=np.int32)
    chunks = {
        (0, 0): {0: left},
        (1, 0): {0: right},
    }

    tile = assemble_tile(
        chunks=chunks,
        local_x=8,
        y_start=0,
        local_z=0,
        tile_shape=(16, 16, 16),
        air_id=0,
    )

    assert tile.shape == (16, 16, 16)
    assert np.all(tile[:8] == 1)
    assert np.all(tile[8:] == 2)


def test_unpack_section_returns_xyz_order():
    flat = np.zeros(16 * 16 * 16, dtype=np.uint8)
    x, y, z = 2, 5, 7
    flat[(y * 16 + z) * 16 + x] = 1
    packed = []
    for start in range(0, flat.size, 16):
        value = 0
        for i, local_idx in enumerate(flat[start:start + 16]):
            value |= int(local_idx) << (i * 4)
        packed.append(value)

    section = unpack_section(packed, [0, 99])

    assert section.shape == (16, 16, 16)
    assert section[x, y, z] == 99
    assert int((section == 99).sum()) == 1


def test_detections_from_probability_uses_solid_y_bounds():
    volume = np.zeros((8, 8, 8), dtype=np.int32)
    volume[2:5, 3:6, 2:5] = 1
    probs = np.zeros((8, 8), dtype=np.float32)
    probs[2:5, 2:5] = 0.9

    detections = detections_from_probability(
        probs=probs,
        volume=volume,
        world_x=100,
        y_start=-16,
        world_z=200,
        threshold=0.5,
        min_area=3,
        min_volume=3,
        air_id=0,
    )

    assert len(detections) == 1
    assert detections[0]["min"] == [102, -13, 202]
    assert detections[0]["max"] == [104, -11, 204]
    assert detections[0]["area"] == 9


def test_stitched_probability_map_averages_overlapping_tiles():
    prob_sum = np.zeros((8, 8), dtype=np.float32)
    prob_weight = np.zeros((8, 8), dtype=np.float32)

    accumulate_probability_tile(
        prob_sum,
        prob_weight,
        np.full((4, 4), 0.25, dtype=np.float32),
        local_x=0,
        local_z=0,
    )
    accumulate_probability_tile(
        prob_sum,
        prob_weight,
        np.full((4, 4), 0.75, dtype=np.float32),
        local_x=2,
        local_z=0,
    )

    probs = finalize_probability_map(prob_sum, prob_weight)

    assert np.allclose(probs[0:2, 0:4], 0.25)
    assert np.allclose(probs[2:4, 0:4], 0.5)
    assert np.allclose(probs[4:6, 0:4], 0.75)
    assert np.all(prob_weight[2:4, 0:4] == 2)


def test_weak_modification_mask_counts_changed_columns():
    clean = np.zeros((4, 6, 4), dtype=np.int32)
    target = clean.copy()
    target[1, 2, 1] = 3
    target[2, 1:4, 2] = 4

    loose = weak_modification_mask(clean, target, min_changed_blocks_per_column=1)
    strict = weak_modification_mask(clean, target, min_changed_blocks_per_column=2)

    assert loose.sum() == 2
    assert strict.sum() == 1
    assert strict[2, 2]


def test_diff_proposals_preserve_complex_3d_masks():
    clean = np.zeros((8, 8, 8), dtype=np.int32)
    target = clean.copy()
    target[1:5, 2, 1] = 2
    target[1, 2, 1:5] = 2

    proposals = build_diff_proposals_for_tile(
        clean,
        target,
        world_x=100,
        y_start=64,
        world_z=200,
        air_id=0,
        min_changed_voxels=1,
        min_changed_columns=1,
    )

    assert len(proposals) == 1
    proposal = proposals[0]
    assert proposal.origin == (101, 66, 201)
    assert proposal.shape == (4, 1, 4)
    assert int(proposal.mask.sum()) == 7
    assert proposal.mask.any()
    assert int(np.prod(proposal.shape)) > int(proposal.mask.sum())


def test_diff_proposals_split_large_components():
    clean = np.zeros((8, 4, 8), dtype=np.int32)
    target = clean.copy()
    target[0:8, 1, 0:2] = 2

    proposals = build_diff_proposals_for_tile(
        clean,
        target,
        world_x=0,
        y_start=0,
        world_z=0,
        air_id=0,
        min_changed_voxels=1,
        min_changed_columns=1,
        max_component_x=4,
        max_component_z=8,
    )

    assert len(proposals) == 2
    assert {p.parent_id for p in proposals} == {"diff-c0000"}


def test_mask_bit_encoding_roundtrips_and_column_mask_collapses_y():
    mask = np.zeros((3, 4, 3), dtype=bool)
    mask[0, 1, 2] = True
    mask[2, 3, 0] = True

    encoded = encode_mask_bits(mask)
    decoded = decode_mask_bits(encoded, mask.shape)
    column_mask = build_column_mask(mask)

    assert np.array_equal(decoded, mask)
    assert column_mask["runs"] == [[0, 2, 2], [2, 0, 0]]


def test_raw_region_diff_bit_encoding_and_npz_roundtrip(tmp_path):
    added = np.zeros((4, 5, 4), dtype=bool)
    removed = np.zeros_like(added)
    replaced = np.zeros_like(added)
    added[1, 2, 3] = True
    removed[0, 4, 1] = True
    replaced[3, 0, 2] = True

    packed = pack_mask_bits(added)
    assert np.array_equal(unpack_mask_bits(packed, added.shape), added)

    raw = RawRegionDiff(
        region=(2, -1),
        y_min=64,
        y_max=69,
        added=added,
        removed=removed,
        replaced=replaced,
        missing_clean_chunks=((1, 2),),
    )
    path = tmp_path / "r.2.-1.npz"
    save_raw_region_diff(raw, path)
    loaded = load_raw_region_diff(path)

    assert loaded.region == (2, -1)
    assert loaded.y_min == 64
    assert loaded.y_max == 69
    assert loaded.missing_clean_chunks == ((1, 2),)
    assert np.array_equal(loaded.added, added)
    assert np.array_equal(loaded.removed, removed)
    assert np.array_equal(loaded.replaced, replaced)


def test_raw_componentizer_excludes_removals_by_default():
    added = np.zeros((8, 8, 8), dtype=bool)
    removed = np.zeros_like(added)
    replaced = np.zeros_like(added)
    added[1, 2, 1] = True
    removed[5, 2, 5] = True
    raw = RawRegionDiff((0, 0), 64, 72, added, removed, replaced)

    target_solid = componentize_raw_region_diff(
        raw,
        min_changed_voxels=1,
        min_changed_columns=1,
        component_source=COMPONENT_SOURCE_TARGET_SOLID,
        column_close_radius=0,
    )
    all_changes = componentize_raw_region_diff(
        raw,
        min_changed_voxels=1,
        min_changed_columns=1,
        component_source=COMPONENT_SOURCE_ALL,
        column_close_radius=0,
    )

    assert len(target_solid) == 1
    assert target_solid[0].origin == (1, 66, 1)
    assert int(target_solid[0].mask.sum()) == 1
    assert len(all_changes) == 2


def test_raw_componentizer_splits_large_y_gaps():
    added = np.zeros((8, 12, 8), dtype=bool)
    removed = np.zeros_like(added)
    replaced = np.zeros_like(added)
    added[2, 1, 2] = True
    added[2, 8, 2] = True
    raw = RawRegionDiff((0, 0), 32, 44, added, removed, replaced)

    proposals = componentize_raw_region_diff(
        raw,
        min_changed_voxels=1,
        min_changed_columns=1,
        column_close_radius=0,
        max_y_gap=2,
    )

    assert len(proposals) == 2
    assert {p.origin for p in proposals} == {(2, 33, 2), (2, 40, 2)}


def test_generate_raw_diffs_writes_region_bundled_cache(tmp_path, monkeypatch):
    palette, ids, palette_path = make_palette(tmp_path)
    clean_world = tmp_path / "clean"
    target_world = tmp_path / "target"
    clean_region = clean_world / "region"
    target_region = target_world / "region"
    clean_region.mkdir(parents=True)
    target_region.mkdir(parents=True)

    header = bytearray(8192)
    header[0:4] = (2 << 8 | 1).to_bytes(4, "big")
    (clean_region / "r.0.0.mca").write_bytes(header)
    (target_region / "r.0.0.mca").write_bytes(header)

    clean_section = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    target_section = clean_section.copy()
    target_section[1, 2, 3] = ids["bricks"]

    def fake_load_region_sections(path, _palette):
        if "target" in str(path):
            return {(0, 0): {0: target_section}}
        return {(0, 0): {0: clean_section}}

    monkeypatch.setattr(
        "mcwiz_data.detection.diff_proposals.load_region_sections",
        fake_load_region_sections,
    )

    output_dir = tmp_path / "raw_out"
    stale_region_dir = output_dir / "raw-mask-cache" / "regions"
    stale_region_dir.mkdir(parents=True)
    (stale_region_dir / "r.0.0.mcrmaskregion").write_bytes(b"partial-write")

    result = generate_raw_diffs(
        clean_world,
        target_world,
        output_dir,
        palette_path,
        y_min=0,
        y_max=16,
        workers=1,
    )

    region_path = output_dir / "raw-mask-cache" / "regions" / "r.0.0.mcrmaskregion"
    loaded = read_raw_mask_region_tile(region_path, world_chunk_x=0, world_chunk_z=0)
    manifest = json.loads((output_dir / "raw-mask-cache" / "manifest.json").read_text())
    assert result["raw_mask_regions"] == 1
    assert result["changed_voxels"] == 1
    assert result["included_voxels"] == 1
    assert manifest["storage"] == "region-bundle"
    assert manifest["mode"] == "target-solid"
    assert loaded["mask"][1, 2, 3]
    assert not list(output_dir.glob("r.*.*.jsonl"))


def test_raw_mask_tile_bit_order_roundtrips(tmp_path):
    mask = np.zeros((16, 5, 16), dtype=bool)
    mask[0, 0, 0] = True
    mask[15, 4, 15] = True
    mask[3, 2, 11] = True

    tile_path = tmp_path / "tile.mcrmask"
    write_raw_mask_tile(tile_path, mask, world_chunk_x=-2, world_chunk_z=7, y_min=-64)
    loaded = read_raw_mask_tile(tile_path)

    assert loaded["world_chunk_x"] == -2
    assert loaded["world_chunk_z"] == 7
    assert loaded["y_min"] == -64
    assert loaded["y_count"] == 5
    assert loaded["included"] == 3
    assert np.array_equal(loaded["mask"], mask)


def make_contextual_componentizer_fixture(tmp_path):
    palette, ids, palette_path = make_palette(tmp_path)
    ids.update({
        "tuff": palette.get_or_add(BlockState("minecraft:tuff")),
        "tuff_bricks": palette.get_or_add(BlockState("minecraft:tuff_bricks")),
        "copper_grate": palette.get_or_add(BlockState("minecraft:copper_grate")),
        "sculk": palette.get_or_add(BlockState("minecraft:sculk")),
        "pointed_dripstone": palette.get_or_add(BlockState("minecraft:pointed_dripstone")),
        "cave_vines": palette.get_or_add(BlockState("minecraft:cave_vines", {"berries": "true"})),
        "amethyst_cluster": palette.get_or_add(BlockState("minecraft:amethyst_cluster")),
        "snow_layer": palette.get_or_add(BlockState("minecraft:snow", {"layers": "1"})),
        "oak_leaves": palette.get_or_add(BlockState("minecraft:oak_leaves")),
        "oak_log": palette.get_or_add(BlockState("minecraft:oak_log", {"axis": "y"})),
        "stripped_oak_log": palette.get_or_add(BlockState("minecraft:stripped_oak_log", {"axis": "y"})),
        "oak_planks": palette.get_or_add(BlockState("minecraft:oak_planks")),
        "torch": palette.get_or_add(BlockState("minecraft:torch")),
        "grass_block": palette.get_or_add(BlockState("minecraft:grass_block", {"snowy": "false"})),
        "terracotta": palette.get_or_add(BlockState("minecraft:terracotta")),
        "water_source": palette.get_or_add(BlockState("minecraft:water", {"level": "0"})),
        "water_flowing": palette.get_or_add(BlockState("minecraft:water", {"level": "7"})),
    })
    palette.save(palette_path)

    clean_world = tmp_path / "clean_world"
    target_world = tmp_path / "target_world"
    for world in (clean_world, target_world):
        region_dir = world / "region"
        region_dir.mkdir(parents=True)
        (region_dir / "r.0.0.mca").write_bytes(bytes(8192))

    clean_section = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    clean_section[:, 15, :] = ids["stone"]
    target_section = clean_section.copy()
    return palette, ids, palette_path, clean_world, target_world, clean_section, target_section


def write_contextual_raw_cache(tmp_path, added_mask, y_min=0):
    cache_dir = tmp_path / "raw-mask-cache"
    zeros = np.zeros_like(added_mask)
    write_raw_mask_region_bundle(
        cache_dir / "regions" / "r.0.0.mcrmaskregion",
        RawRegionDiff((0, 0), y_min, y_min + added_mask.shape[1], added_mask, zeros, zeros),
        mode=COMPONENT_SOURCE_TARGET_SOLID,
    )
    write_raw_mask_cache_manifest(cache_dir, mode=COMPONENT_SOURCE_TARGET_SOLID, y_min=y_min, y_count=added_mask.shape[1])
    return cache_dir


def run_contextual_componentizer(
    tmp_path,
    monkeypatch,
    added_mask,
    clean_section,
    target_section,
    palette_path,
    clean_world,
    target_world,
    y_min=0,
    **kwargs,
):
    cache_dir = write_contextual_raw_cache(tmp_path, added_mask, y_min=y_min)

    def fake_load_region_sections(path, _palette):
        text = str(path)
        if "target_world" in text:
            return {(0, 0): {y_min // 16: target_section}}
        return {(0, 0): {y_min // 16: clean_section}}

    monkeypatch.setattr(
        "mcwiz_data.detection.diff_proposals.load_region_sections",
        fake_load_region_sections,
    )
    output_dir = tmp_path / "components"
    result = componentize_raw_mask_cache_directory(
        cache_dir,
        clean_world,
        target_world,
        output_dir,
        palette_path,
        min_changed_voxels=kwargs.pop("min_changed_voxels", 1),
        min_changed_columns=kwargs.pop("min_changed_columns", 1),
        **kwargs,
    )
    summary = json.loads((output_dir / "noise_filter_summary.json").read_text())
    lines = (output_dir / "r.0.0.jsonl").read_text().splitlines()
    proposals = [json.loads(line) for line in lines if line.strip()]
    return result, summary, proposals


def test_contextual_componentizer_filters_underground_geological_noise(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 4, 3] = True
    target_section[3, 4, 3] = ids["tuff"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 0
    assert proposals == []
    assert summary["noise_filter_reasons"]["geological_deposit"] == 1


def test_contextual_componentizer_filters_underground_copper_ore_noise(tmp_path, monkeypatch):
    palette, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    ids["copper_ore"] = palette.get_or_add(BlockState("minecraft:copper_ore"))
    ids["deepslate_copper_ore"] = palette.get_or_add(BlockState("minecraft:deepslate_copper_ore"))
    palette.save(palette_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 4, 3] = True
    added[4, 4, 3] = True
    target_section[3, 4, 3] = ids["copper_ore"]
    target_section[4, 4, 3] = ids["deepslate_copper_ore"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 0
    assert proposals == []
    assert summary["noise_filter_reasons"]["geological_deposit"] == 2


def test_contextual_componentizer_requires_build_evidence_by_default(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 14, 3] = True
    target_section[3, 14, 3] = ids["tuff"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 0
    assert summary["filtered_noise_voxels"] == 0
    assert summary["region_summaries"][0]["remaining_voxels"] == 1
    assert summary["region_summaries"][0]["proposal_candidate_voxels"] == 0
    assert proposals == []


def test_contextual_componentizer_preserves_surface_trial_block_build_evidence(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 14, 3] = True
    target_section[3, 14, 3] = ids["tuff_bricks"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 1
    assert summary["filtered_noise_voxels"] == 0
    assert summary["region_summaries"][0]["proposal_candidate_voxels"] == 1
    assert proposals[0]["included_blocks"] == 1


def test_contextual_componentizer_protects_underground_build_evidence(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 4, 3] = True
    added[4, 4, 3] = True
    target_section[3, 4, 3] = ids["tuff"]
    target_section[4, 4, 3] = ids["chest"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 1
    assert summary["filtered_noise_voxels"] == 0
    assert summary["region_summaries"][0]["build_protected_voxels"] == 2
    assert proposals[0]["included_blocks"] == 2


def test_contextual_componentizer_filters_clean_source_fluid_spread(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    clean_section[5, 10, 5] = ids["water_source"]
    target_section[5, 10, 5] = ids["water_source"]
    target_section[5, 9, 5] = ids["water_flowing"]
    target_section[5, 8, 5] = ids["water_flowing"]
    added = np.zeros((512, 16, 512), dtype=bool)
    added[5, 9, 5] = True
    added[5, 8, 5] = True

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 0
    assert proposals == []
    assert summary["noise_filter_reasons"]["clean_source_fluid"] == 2


def test_contextual_componentizer_does_not_noise_filter_player_added_fluid_source(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    target_section[5, 8, 5] = ids["water_source"]
    added = np.zeros((512, 16, 512), dtype=bool)
    added[5, 8, 5] = True

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 0
    assert summary["filtered_noise_voxels"] == 0
    assert summary["region_summaries"][0]["remaining_voxels"] == 1
    assert summary["region_summaries"][0]["proposal_candidate_voxels"] == 0
    assert proposals == []


def test_contextual_componentizer_filters_growth_noise_only_in_cave_context(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    blocks = [
        (2, 4, 2, "sculk"),
        (3, 4, 2, "pointed_dripstone"),
        (4, 4, 2, "cave_vines"),
        (5, 4, 2, "amethyst_cluster"),
    ]
    for x, y, z, key in blocks:
        added[x, y, z] = True
        target_section[x, y, z] = ids[key]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 0
    assert proposals == []
    reasons = summary["noise_filter_reasons"]
    assert reasons["sculk_spread"] == 1
    assert reasons["dripstone_growth"] == 1
    assert reasons["lush_geode_growth"] == 2


def test_contextual_componentizer_filters_surface_snow_layer_noise(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[6, 14, 6] = True
    target_section[6, 14, 6] = ids["snow_layer"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 0
    assert proposals == []
    assert summary["noise_filter_reasons"]["snow_layer_noise"] == 1


def test_contextual_componentizer_filters_surface_vegetation_noise(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 14, 3] = True
    added[4, 14, 3] = True
    target_section[3, 14, 3] = ids["oak_leaves"]
    target_section[4, 14, 3] = ids["oak_log"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 0
    assert proposals == []
    assert summary["noise_filter_reasons"]["surface_vegetation_noise"] == 2
    assert summary["region_summaries"][0]["hard_build_evidence_voxels"] == 0


def test_contextual_componentizer_preserves_underground_log_evidence(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 4, 3] = True
    target_section[3, 4, 3] = ids["oak_log"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 1
    assert "surface_vegetation_noise" not in summary["noise_filter_reasons"]
    assert proposals[0]["included_blocks"] == 1


def test_contextual_componentizer_preserves_stripped_log_surface_evidence(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 14, 3] = True
    target_section[3, 14, 3] = ids["stripped_oak_log"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 1
    assert "surface_vegetation_noise" not in summary["noise_filter_reasons"]
    assert summary["region_summaries"][0]["hard_build_evidence_voxels"] == 1


def test_contextual_componentizer_preserves_vegetation_near_hard_build_evidence(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 14, 3] = True
    added[4, 14, 3] = True
    target_section[3, 14, 3] = ids["oak_leaves"]
    target_section[4, 14, 3] = ids["glass"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 1
    assert "surface_vegetation_noise" not in summary["noise_filter_reasons"]
    assert proposals[0]["included_blocks"] == 2


def test_contextual_componentizer_torch_does_not_preserve_surface_tree(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 14, 3] = True
    added[4, 14, 3] = True
    target_section[3, 14, 3] = ids["oak_leaves"]
    target_section[4, 14, 3] = ids["torch"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 1
    assert summary["noise_filter_reasons"]["surface_vegetation_noise"] == 1
    assert summary["region_summaries"][0]["micro_build_evidence_voxels"] == 1
    assert summary["region_summaries"][0]["micro_evidence_soft_voxels_suppressed"] == 1
    assert proposals[0]["included_blocks"] == 1


def test_contextual_componentizer_splits_large_terracotta_shell_as_landscape(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[2:14, 14, 2:14] = True
    target_section[2:14, 14, 2:14] = ids["terracotta"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 1
    assert summary["landscape_shell_voxels"] == 144
    assert summary["landscape_components_split"] == 1
    assert proposals[0]["primary_category"] == "landscape"
    assert proposals[0]["stats"]["component_layer"] == "landscape"


def test_contextual_componentizer_peels_landscape_shell_from_embedded_object(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[2:14, 14, 2:14] = True
    target_section[2:14, 14, 2:14] = ids["terracotta"]
    target_section[8, 14, 8] = ids["glass"]

    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    layers = sorted(p["stats"]["component_layer"] for p in proposals)
    assert result["proposals"] == 2
    assert layers == ["landscape", "object"]
    assert summary["landscape_shell_voxels"] < 144
    assert summary["object_voxels_after_shell_split"] > 1


def test_contextual_componentizer_vegetation_settings_invalidate_checkpoint(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 14, 3] = True
    target_section[3, 14, 3] = ids["oak_log"]
    cache_dir = write_contextual_raw_cache(tmp_path, added)

    def fake_load_region_sections(path, _palette):
        text = str(path)
        if "target_world" in text:
            return {(0, 0): {0: target_section}}
        return {(0, 0): {0: clean_section}}

    monkeypatch.setattr(
        "mcwiz_data.detection.diff_proposals.load_region_sections",
        fake_load_region_sections,
    )
    output_dir = tmp_path / "components"
    first = componentize_raw_mask_cache_directory(
        cache_dir,
        clean_world,
        target_world,
        output_dir,
        palette_path,
        min_changed_voxels=1,
        min_changed_columns=1,
        workers=1,
        backend="auto",
        suppress_surface_vegetation=False,
    )
    part_path = output_dir / "_contextual_work" / "parts" / "r.0.0.mcwizpart"
    first_part = json.loads(zlib.decompress(part_path.read_bytes()).decode("utf-8"))

    second = componentize_raw_mask_cache_directory(
        cache_dir,
        clean_world,
        target_world,
        output_dir,
        palette_path,
        min_changed_voxels=1,
        min_changed_columns=1,
        workers=1,
        backend="auto",
        suppress_surface_vegetation=True,
    )
    second_part = json.loads(zlib.decompress(part_path.read_bytes()).decode("utf-8"))

    assert first["proposals"] == 1
    assert second["proposals"] == 0
    assert first_part["settings_key"] != second_part["settings_key"]


def test_contextual_componentizer_splits_disconnected_3d_build_evidence(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 4, 3] = True
    target_section[3, 4, 3] = ids["chest"]
    for x in range(2, 8):
        added[x, 14, 3] = True
        target_section[x, 14, 3] = ids["glass"]

    result, _summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
        min_changed_voxels=1,
        min_changed_columns=1,
        build_protection_radius=0,
    )

    assert result["proposals"] == 2
    heights = sorted(p["dimensions"]["height"] for p in proposals)
    origins = sorted((p["origin"]["y"], p["included_blocks"]) for p in proposals)
    assert heights == [1, 1]
    assert origins == [(4, 1), (14, 6)]


def test_contextual_componentizer_stitches_touching_region_boundary_fragments(tmp_path):
    palette, ids, _ = make_palette(tmp_path)

    class FakeAccessor:
        def __init__(self, block_id):
            self._block_id = block_id

        def block_id(self, *_coords):
            return self._block_id

    left_mask = np.ones((1, 1, 1), dtype=bool)
    right_mask = np.ones((1, 1, 1), dtype=bool)
    left = DiffProposal(
        id="left",
        parent_id=None,
        origin=(511, 64, 20),
        shape=left_mask.shape,
        mask=left_mask,
        stats={"changed_voxels": 1, "changed_columns": 1, "added_voxels": 1, "replaced_voxels": 0, "removed_voxels": 0},
        category_hint="unknown_modified",
    )
    right = DiffProposal(
        id="right",
        parent_id=None,
        origin=(512, 64, 20),
        shape=right_mask.shape,
        mask=right_mask,
        stats={"changed_voxels": 1, "changed_columns": 1, "added_voxels": 1, "replaced_voxels": 0, "removed_voxels": 0},
        category_hint="unknown_modified",
    )

    proposals = stitch_contextual_proposals(
        [left, right],
        clean_accessor=FakeAccessor(ids["air"]),
        target_accessor=FakeAccessor(ids["bricks"]),
        palette=palette,
        air_id=ids["air"],
        min_changed_voxels=2,
        min_changed_columns=2,
        max_component_x=128,
        max_component_z=128,
        max_y_gap=3,
    )

    assert len(proposals) == 1
    assert proposals[0].origin == (511, 64, 20)
    assert proposals[0].shape == (2, 1, 1)
    assert int(proposals[0].mask.sum()) == 2
    assert proposals[0].stats["stitched_regions"] == [[0, 0], [1, 0]]


def test_contextual_componentizer_does_not_stitch_object_and_landscape_layers(tmp_path):
    palette, ids, _ = make_palette(tmp_path)

    class FakeAccessor:
        def __init__(self, block_id):
            self._block_id = block_id

        def block_id(self, *_coords):
            return self._block_id

    left_mask = np.ones((1, 1, 1), dtype=bool)
    right_mask = np.ones((1, 1, 1), dtype=bool)
    left_stats = {
        "changed_voxels": 1,
        "changed_columns": 1,
        "added_voxels": 1,
        "replaced_voxels": 0,
        "removed_voxels": 0,
        "component_layer": "landscape",
    }
    right_stats = {
        "changed_voxels": 1,
        "changed_columns": 1,
        "added_voxels": 1,
        "replaced_voxels": 0,
        "removed_voxels": 0,
        "component_layer": "object",
    }
    left = DiffProposal(
        id="left",
        parent_id=None,
        origin=(511, 64, 20),
        shape=left_mask.shape,
        mask=left_mask,
        stats=left_stats,
        category_hint="landscape",
    )
    right = DiffProposal(
        id="right",
        parent_id=None,
        origin=(512, 64, 20),
        shape=right_mask.shape,
        mask=right_mask,
        stats=right_stats,
        category_hint="unknown_modified",
    )

    proposals = stitch_contextual_proposals(
        [left, right],
        clean_accessor=FakeAccessor(ids["air"]),
        target_accessor=FakeAccessor(ids["bricks"]),
        palette=palette,
        air_id=ids["air"],
        min_changed_voxels=2,
        min_changed_columns=2,
        max_component_x=128,
        max_component_z=128,
        max_y_gap=3,
    )

    assert proposals == []


def test_contextual_componentizer_stitches_checkpointed_border_halves(tmp_path, monkeypatch):
    palette, ids, palette_path, clean_world, target_world, _clean_section, _target_section = make_contextual_componentizer_fixture(tmp_path)
    for world in (clean_world, target_world):
        (world / "region" / "r.1.0.mca").write_bytes(bytes(8192))

    cache_dir = tmp_path / "raw-mask-cache"
    left_added = np.zeros((512, 16, 512), dtype=bool)
    right_added = np.zeros((512, 16, 512), dtype=bool)
    left_added[511, 4, 3] = True
    right_added[0, 4, 3] = True
    zeros = np.zeros_like(left_added)
    write_raw_mask_region_bundle(
        cache_dir / "regions" / "r.0.0.mcrmaskregion",
        RawRegionDiff((0, 0), 0, 16, left_added, zeros, zeros),
        mode=COMPONENT_SOURCE_TARGET_SOLID,
    )
    write_raw_mask_region_bundle(
        cache_dir / "regions" / "r.1.0.mcrmaskregion",
        RawRegionDiff((1, 0), 0, 16, right_added, zeros, zeros),
        mode=COMPONENT_SOURCE_TARGET_SOLID,
    )
    write_raw_mask_cache_manifest(cache_dir, mode=COMPONENT_SOURCE_TARGET_SOLID, y_min=0, y_count=16)

    clean_left = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    clean_right = clean_left.copy()
    target_left = clean_left.copy()
    target_right = clean_left.copy()
    target_left[15, 4, 3] = ids["chest"]
    target_right[0, 4, 3] = ids["chest"]

    def fake_load_region_sections(path, _palette):
        text = str(path)
        if "r.0.0.mca" in text:
            return {(31, 0): {0: target_left if "target_world" in text else clean_left}}
        if "r.1.0.mca" in text:
            return {(0, 0): {0: target_right if "target_world" in text else clean_right}}
        return {}

    monkeypatch.setattr(
        "mcwiz_data.detection.diff_proposals.load_region_sections",
        fake_load_region_sections,
    )
    output_dir = tmp_path / "components"
    result = componentize_raw_mask_cache_directory(
        cache_dir,
        clean_world,
        target_world,
        output_dir,
        palette_path,
        min_changed_voxels=2,
        min_changed_columns=2,
        workers=1,
        backend="auto",
        stats_mode="basic",
    )

    assert result["proposals"] == 1
    left_lines = (output_dir / "r.0.0.jsonl").read_text().splitlines()
    right_lines = (output_dir / "r.1.0.jsonl").read_text().splitlines()
    assert len(left_lines) == 1
    assert right_lines == []
    proposal = json.loads(left_lines[0])
    assert proposal["origin"] == {"x": 511, "y": 4, "z": 3}
    assert proposal["dimensions"] == {"width": 2, "height": 1, "length": 1}
    assert proposal["included_blocks"] == 2
    assert proposal["stats"]["stitched_regions"] == [[0, 0], [1, 0]]


def test_contextual_componentizer_resumes_completed_region_part(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[3, 4, 3] = True
    target_section[3, 4, 3] = ids["chest"]
    cache_dir = write_contextual_raw_cache(tmp_path, added)

    def fake_load_region_sections(path, _palette):
        text = str(path)
        if "target_world" in text:
            return {(0, 0): {0: target_section}}
        return {(0, 0): {0: clean_section}}

    monkeypatch.setattr(
        "mcwiz_data.detection.diff_proposals.load_region_sections",
        fake_load_region_sections,
    )
    output_dir = tmp_path / "components"
    first = componentize_raw_mask_cache_directory(
        cache_dir,
        clean_world,
        target_world,
        output_dir,
        palette_path,
        min_changed_voxels=1,
        min_changed_columns=1,
        workers=1,
        backend="auto",
        stats_mode="basic",
    )
    assert first["proposals"] == 1
    part_path = output_dir / "_contextual_work" / "parts" / "r.0.0.mcwizpart"
    part = json.loads(zlib.decompress(part_path.read_bytes()).decode("utf-8"))
    assert part["format"] == "mcwiz_contextual_component_part_v1"
    assert len(part["interior_proposals"]) == 1

    def fail_worker(_args):
        raise AssertionError("checkpoint was not reused")

    monkeypatch.setattr(
        "mcwiz_data.detection.diff_proposals._process_contextual_raw_mask_region",
        fail_worker,
    )
    second = componentize_raw_mask_cache_directory(
        cache_dir,
        clean_world,
        target_world,
        output_dir,
        palette_path,
        min_changed_voxels=1,
        min_changed_columns=1,
        workers=1,
        backend="auto",
        stats_mode="basic",
    )

    assert second["proposals"] == 1


def test_contextual_componentizer_filters_trial_chamber_material_inside_context(tmp_path, monkeypatch):
    _, ids, palette_path, clean_world, target_world, clean_section, target_section = make_contextual_componentizer_fixture(tmp_path)
    added = np.zeros((512, 16, 512), dtype=bool)
    added[6, 4, 6] = True
    added[7, 14, 6] = True
    target_section[6, 4, 6] = ids["copper_grate"]
    target_section[7, 14, 6] = ids["copper_grate"]

    monkeypatch.setattr(
        "mcwiz_data.detection.diff_proposals.read_trial_chamber_context",
        lambda *_args, **_kwargs: TrialChamberContext(
            boxes=((0, 0, 0, 10, 10, 10),),
            suspect_chunks=frozenset(),
        ),
    )
    result, summary, proposals = run_contextual_componentizer(
        tmp_path,
        monkeypatch,
        added,
        clean_section,
        target_section,
        palette_path,
        clean_world,
        target_world,
    )

    assert result["proposals"] == 1
    assert summary["noise_filter_reasons"]["trial_chamber_mismatch"] == 1
    assert proposals[0]["origin"] == {"x": 7, "y": 14, "z": 6}
    assert proposals[0]["included_blocks"] == 1


def test_raw_mask_region_bundle_target_solid_excludes_removals_and_empty_chunks(tmp_path):
    added = np.zeros((512, 6, 512), dtype=bool)
    removed = np.zeros_like(added)
    replaced = np.zeros_like(added)
    added[1, 2, 3] = True
    replaced[17, 4, 18] = True
    removed[5, 1, 5] = True
    diff = RawRegionDiff(
        region=(0, 0),
        y_min=10,
        y_max=16,
        added=added,
        removed=removed,
        replaced=replaced,
    )

    region_path = tmp_path / "r.0.0.mcrmaskregion"
    stats = write_raw_mask_region_bundle(region_path, diff, mode=COMPONENT_SOURCE_TARGET_SOLID)
    header = read_raw_mask_region_header(region_path)
    first = read_raw_mask_region_tile(region_path, world_chunk_x=0, world_chunk_z=0)
    second = read_raw_mask_region_tile(region_path, world_chunk_x=1, world_chunk_z=1)
    empty = read_raw_mask_region_tile(region_path, world_chunk_x=0, world_chunk_z=1)

    assert stats["tiles"] == 2
    assert stats["included_voxels"] == 2
    assert header["mode"] == "target-solid"
    assert header["y_min"] == 10
    assert header["y_count"] == 6
    assert first["present"]
    assert first["mask"][1, 2, 3]
    assert not first["mask"][5, 1, 5]
    assert second["present"]
    assert second["mask"][1, 4, 2]
    assert not empty["present"]
    assert int(empty["mask"].sum()) == 0


def test_raw_mask_region_payload_uses_client_bit_index_order(tmp_path):
    y_count = 33
    added = np.zeros((512, y_count, 512), dtype=bool)
    points = [
        (15, 0, 0),
        (2, 17, 11),
        (0, 32, 15),
    ]
    local_cx = 31
    local_cz = 0
    x0 = local_cx * 16
    z0 = local_cz * 16
    for local_x, y_index, local_z in points:
        added[x0 + local_x, y_index, z0 + local_z] = True

    diff = RawRegionDiff(
        region=(-1, -2),
        y_min=-64,
        y_max=-64 + y_count,
        added=added,
        removed=np.zeros_like(added),
        replaced=np.zeros_like(added),
    )
    region_path = tmp_path / "r.-1.-2.mcrmaskregion"
    write_raw_mask_region_bundle(region_path, diff, mode=COMPONENT_SOURCE_TARGET_SOLID)

    tile = read_raw_mask_region_tile(region_path, world_chunk_x=-1, world_chunk_z=-64)
    packed = zlib.decompress(tile["compressed"])
    expected_bits = {(y_index * 16 + local_z) * 16 + local_x for local_x, y_index, local_z in points}
    actual_bits = {
        bit
        for bit in range(16 * y_count * 16)
        if packed[bit // 8] & (1 << (bit % 8))
    }

    assert tile["present"]
    assert tile["included"] == len(points)
    assert actual_bits == expected_bits
    for local_x, y_index, local_z in points:
        assert tile["mask"][local_x, y_index, local_z]


def test_verify_raw_mask_cache_against_target_accepts_aligned_target_solid(tmp_path, monkeypatch):
    palette, ids, palette_path = make_palette(tmp_path)
    target_world = tmp_path / "target"
    target_region_dir = target_world / "region"
    target_region_dir.mkdir(parents=True)
    (target_region_dir / "r.0.0.mca").write_bytes(b"dummy")

    section = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    section[3, 5, 7] = ids["bricks"]

    def fake_load_region_sections(_path, _palette):
        return {(0, 0): {0: section}}

    monkeypatch.setattr(
        "mcwiz_data.detection.diff_proposals.load_region_sections",
        fake_load_region_sections,
    )

    cache_dir = tmp_path / "cache"
    diff_added = np.zeros((512, 16, 512), dtype=bool)
    diff_added[3, 5, 7] = True
    write_raw_mask_region_bundle(
        cache_dir / "regions" / "r.0.0.mcrmaskregion",
        RawRegionDiff((0, 0), 0, 16, diff_added, np.zeros_like(diff_added), np.zeros_like(diff_added)),
        mode=COMPONENT_SOURCE_TARGET_SOLID,
    )
    write_raw_mask_cache_manifest(cache_dir, mode=COMPONENT_SOURCE_TARGET_SOLID, y_min=0, y_count=16)

    result = verify_raw_mask_cache_against_target(target_world, cache_dir, palette_path, max_voxels_per_region=0)

    assert result["checked_voxels"] == 1
    assert result["air_mismatches"] == 0
    assert result["examples"] == []


def test_verify_raw_mask_cache_against_target_catches_axis_broken_cache(tmp_path, monkeypatch):
    palette, ids, palette_path = make_palette(tmp_path)
    target_world = tmp_path / "target"
    target_region_dir = target_world / "region"
    target_region_dir.mkdir(parents=True)
    (target_region_dir / "r.0.0.mca").write_bytes(b"dummy")

    section = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    true_x, true_y, true_z = 3, 5, 7
    section[true_x, true_y, true_z] = ids["bricks"]

    def fake_load_region_sections(_path, _palette):
        return {(0, 0): {0: section}}

    monkeypatch.setattr(
        "mcwiz_data.detection.diff_proposals.load_region_sections",
        fake_load_region_sections,
    )

    cache_dir = tmp_path / "cache"
    diff_added = np.zeros((512, 16, 512), dtype=bool)
    diff_added[true_y, true_z, true_x] = True
    write_raw_mask_region_bundle(
        cache_dir / "regions" / "r.0.0.mcrmaskregion",
        RawRegionDiff((0, 0), 0, 16, diff_added, np.zeros_like(diff_added), np.zeros_like(diff_added)),
        mode=COMPONENT_SOURCE_TARGET_SOLID,
    )
    write_raw_mask_cache_manifest(cache_dir, mode=COMPONENT_SOURCE_TARGET_SOLID, y_min=0, y_count=16)

    result = verify_raw_mask_cache_against_target(target_world, cache_dir, palette_path, max_voxels_per_region=0)

    assert result["checked_voxels"] == 1
    assert result["air_mismatches"] == 1
    assert result["examples"][0]["world"] == [true_y, true_z, true_x]


def test_export_raw_mask_cache_writes_region_bundles(tmp_path):
    raw_dir = tmp_path / "raw_regions"
    raw_dir.mkdir()
    added = np.zeros((512, 6, 512), dtype=bool)
    removed = np.zeros_like(added)
    replaced = np.zeros_like(added)
    added[1, 2, 3] = True
    replaced[17, 4, 18] = True
    removed[5, 1, 5] = True
    save_raw_region_diff(
        RawRegionDiff(
            region=(0, 0),
            y_min=10,
            y_max=16,
            added=added,
            removed=removed,
            replaced=replaced,
        ),
        raw_dir / "r.0.0.npz",
    )

    output_dir = tmp_path / "cache"
    result = export_raw_mask_cache(raw_dir, output_dir, mode=COMPONENT_SOURCE_TARGET_SOLID)
    manifest = json.loads((output_dir / "manifest.json").read_text())

    assert manifest["format"] == "mcwiz_raw_mask_cache_v1"
    assert manifest["storage"] == "region-bundle"
    assert manifest["mode"] == "target-solid"
    assert manifest["tile_shape"] == [16, 6, 16]
    assert manifest["bit_order"] == "(y_index * 16 + z) * 16 + x"
    assert result["tiles"] == 2
    assert result["included_voxels"] == 2

    first = read_raw_mask_region_tile(output_dir / "regions" / "r.0.0.mcrmaskregion", 0, 0)
    second = read_raw_mask_region_tile(output_dir / "regions" / "r.0.0.mcrmaskregion", 1, 1)
    assert first["mask"][1, 2, 3]
    assert not first["mask"][5, 1, 5]
    assert second["mask"][1, 4, 2]
    assert not (output_dir / "tiles").exists()


def test_convert_raw_diffs_to_mask_regions_matches_export_alias(tmp_path):
    raw_dir = tmp_path / "raw_regions"
    raw_dir.mkdir()
    added = np.zeros((512, 4, 512), dtype=bool)
    removed = np.zeros_like(added)
    replaced = np.zeros_like(added)
    added[1, 1, 1] = True
    save_raw_region_diff(
        RawRegionDiff((0, 0), 0, 4, added, removed, replaced),
        raw_dir / "r.0.0.npz",
    )

    converted = convert_raw_diffs_to_mask_regions(raw_dir, tmp_path / "converted", mode="target-solid")
    exported = export_raw_mask_cache(raw_dir, tmp_path / "exported", mode="target-solid")
    converted_tile = read_raw_mask_region_tile(tmp_path / "converted" / "regions" / "r.0.0.mcrmaskregion", 0, 0)
    exported_tile = read_raw_mask_region_tile(tmp_path / "exported" / "regions" / "r.0.0.mcrmaskregion", 0, 0)

    assert converted["included_voxels"] == 1
    assert exported["included_voxels"] == 1
    assert converted_tile["compressed"] == exported_tile["compressed"]
    assert np.array_equal(converted_tile["mask"], exported_tile["mask"])


def test_convert_raw_diffs_can_repair_legacy_section_axis_order(tmp_path):
    raw_dir = tmp_path / "raw_regions"
    raw_dir.mkdir()
    old_added = np.zeros((512, 16, 512), dtype=bool)
    true_x, true_y, true_z = 3, 5, 7
    old_added[true_y, true_z, true_x] = True
    save_raw_region_diff(
        RawRegionDiff((0, 0), 0, 16, old_added, np.zeros_like(old_added), np.zeros_like(old_added)),
        raw_dir / "r.0.0.npz",
    )

    convert_raw_diffs_to_mask_regions(
        raw_dir,
        tmp_path / "cache",
        mode="target-solid",
        repair_legacy_section_axis=True,
    )
    tile = read_raw_mask_region_tile(tmp_path / "cache" / "regions" / "r.0.0.mcrmaskregion", 0, 0)

    assert tile["mask"][true_x, true_y, true_z]
    assert int(tile["mask"].sum()) == 1


def test_legacy_raw_region_axis_repair_transforms_each_vertical_section():
    added = np.zeros((512, 32, 512), dtype=bool)
    added[4, 9, 2] = True
    added[21, 29, 19] = True
    diff = RawRegionDiff((0, 0), 0, 32, added, np.zeros_like(added), np.zeros_like(added))

    repaired = repair_legacy_raw_region_section_axes(diff)

    assert repaired.added[2, 4, 9]
    assert repaired.added[19, 21, 29]
    assert int(repaired.added.sum()) == 2


def test_raw_mask_cache_version_changes_with_mode(tmp_path):
    raw_dir = tmp_path / "raw_regions"
    raw_dir.mkdir()
    added = np.zeros((512, 4, 512), dtype=bool)
    removed = np.zeros_like(added)
    replaced = np.zeros_like(added)
    added[1, 1, 1] = True
    removed[2, 2, 2] = True
    save_raw_region_diff(
        RawRegionDiff((0, 0), 0, 4, added, removed, replaced),
        raw_dir / "r.0.0.npz",
    )

    target = export_raw_mask_cache(raw_dir, tmp_path / "target", mode="target-solid")
    all_changes = export_raw_mask_cache(raw_dir, tmp_path / "all", mode="all")

    assert target["cache_version"] != all_changes["cache_version"]
    assert target["included_voxels"] == 1
    assert all_changes["included_voxels"] == 2


def test_review_records_rasterize_accepted_and_hard_negative_masks(tmp_path):
    accepted = np.zeros((4, 4, 4), dtype=bool)
    accepted[1, 2, 1] = True
    hard = np.zeros((4, 4, 4), dtype=bool)
    hard[3, 1, 2] = True
    records_path = tmp_path / "reviews.json"
    records_path.write_text(json.dumps([
        {
            "id": "accepted-1",
            "review_status": REVIEW_ACCEPTED,
            "category": "landscape",
            "origin": {"x": 10, "y": 64, "z": 20},
            "dimensions": {"width": 4, "height": 4, "length": 4},
            "mask_bits_base64": encode_mask_bits(accepted),
        },
        {
            "id": "hard-1",
            "review_status": REVIEW_REJECTED_HARD,
            "category": "unknown_modified",
            "origin": {"x": 10, "y": 64, "z": 20},
            "dimensions": {"width": 4, "height": 4, "length": 4},
            "mask_bits_base64": encode_mask_bits(hard),
        },
    ]))

    records = load_review_records(records_path)
    result = rasterize_review_records(records, 8, 64, 18, (8, 8, 8))

    assert len(records) == 2
    assert result["accepted_mask"][3, 3]
    assert result["hard_negative_mask"][5, 4]
    assert result["loss_mask"].sum() == 2
    assert result["category_mask"][3, 3] > 0


def test_rasterize_label_boxes_intersects_tile_and_y_window():
    labels = [
        LabelBox("storage", min_x=10, min_y=5, min_z=20, max_x=15, max_y=12, max_z=25),
        LabelBox("decorative", min_x=40, min_y=100, min_z=40, max_x=45, max_y=110, max_z=45),
    ]

    result = rasterize_label_boxes(
        labels,
        world_x=8,
        y_start=0,
        world_z=18,
        tile_shape=(16, 16, 16),
    )

    assert result["label_mask"].sum() == 36
    assert result["categories"] == ["storage"]
    assert result["category_mask"][2, 2] > 0


def test_rasterize_label_boxes_respects_column_runs():
    labels = [
        LabelBox(
            "storage",
            min_x=10,
            min_y=5,
            min_z=20,
            max_x=15,
            max_y=12,
            max_z=25,
            column_runs=((1, 0, 1), (3, 4, 5)),
        )
    ]

    result = rasterize_label_boxes(
        labels,
        world_x=8,
        y_start=0,
        world_z=18,
        tile_shape=(16, 16, 16),
    )

    assert result["label_mask"].sum() == 4
    assert result["label_mask"][2, 3]
    assert result["label_mask"][7, 5]
    assert not result["label_mask"][2, 2]


def test_load_label_boxes_from_label_mod_json(tmp_path):
    labels_path = tmp_path / "labels.json"
    labels_path.write_text("""[
      {
        "file": "storage/example.litematic",
        "category": "storage",
        "dimensions": {"width": 4, "height": 5, "length": 6},
        "origin": {"x": -10, "y": 64, "z": 20}
      }
    ]""")

    boxes = load_label_boxes(labels_path)

    assert len(boxes) == 1
    assert boxes[0].min_x == -10
    assert boxes[0].max_x == -7
    assert boxes[0].max_y == 68
    assert boxes[0].max_z == 25


def test_load_label_boxes_reads_column_mask_runs(tmp_path):
    labels_path = tmp_path / "labels.json"
    labels_path.write_text("""[
      {
        "file": "storage/example.litematic",
        "category": "storage",
        "dimensions": {"width": 4, "height": 5, "length": 6},
        "origin": {"x": -10, "y": 64, "z": 20},
        "column_mask": {
          "encoding": "xz_runs_v1",
          "width": 4,
          "length": 6,
          "runs": [[0, 0, 1], [2, 3, 3], [99, 0, 2]]
        }
      }
    ]""")

    boxes = load_label_boxes(labels_path)

    assert boxes[0].column_runs == ((0, 0, 1), (2, 3, 3))


def test_paired_features_concatenates_target_clean_and_delta(tmp_path):
    palette, ids, _ = make_palette(tmp_path)
    clean = np.full((8, 8, 8), ids["air"], dtype=np.int32)
    target = clean.copy()
    clean[:, :3, :] = ids["dirt"]
    target[:, :3, :] = ids["dirt"]
    target[2:6, 3:6, 2:6] = ids["bricks"]

    extractor = BEVFeatureExtractor.from_palette(palette)
    features = paired_features(clean, target, extractor, y_offset=0)

    assert features.shape == (len(PAIRED_FEATURE_NAMES), 8, 8)
    delta_start = len(BEV_FEATURE_NAMES) * 2
    assert features[delta_start:].sum() > 0


def test_target_feature_mode_returns_scanner_feature_contract(tmp_path):
    palette, ids, _ = make_palette(tmp_path)
    clean = np.full((8, 8, 8), ids["air"], dtype=np.int32)
    target = clean.copy()
    target[:, :3, :] = ids["dirt"]
    target[2:6, 3:6, 2:6] = ids["bricks"]

    extractor = BEVFeatureExtractor.from_palette(palette)
    features = build_feature_tensor(clean, target, extractor, y_offset=0, feature_mode="target")

    assert features.shape == (len(BEV_FEATURE_NAMES), 8, 8)
    assert np.array_equal(features, extractor.extract(target, y_offset=0))


def test_window_starts_includes_final_window():
    starts = window_starts(y_min=-64, y_max=80, window=64, stride=64)
    assert starts == [-64, 0, 16]


def test_suspicious_mismatch_keeps_labeled_tiles():
    assert is_suspicious_unlabeled_mismatch(
        changed_ratio=0.95,
        strong_columns=0,
        max_changed_column_ratio=0.85,
    )
    assert not is_suspicious_unlabeled_mismatch(
        changed_ratio=0.95,
        strong_columns=4,
        max_changed_column_ratio=0.85,
    )
    assert not is_suspicious_unlabeled_mismatch(
        changed_ratio=0.95,
        strong_columns=0,
        max_changed_column_ratio=1.0,
    )


def write_paired_dataset(tmp_path, num_samples=3, hard_negative=False):
    data_dir = tmp_path / "paired"
    data_dir.mkdir()
    manifest = []
    for i in range(num_samples):
        features = np.zeros((len(PAIRED_FEATURE_NAMES), 16, 16), dtype=np.float32)
        features[0, 4:8, 4:8] = 1.0 + i
        weak = np.zeros((16, 16), dtype=np.uint8)
        label = np.zeros((16, 16), dtype=np.uint8)
        weak[4:8, 4:8] = 1
        if i % 2 == 0:
            label[5:7, 5:7] = 1
        category = np.zeros((16, 16), dtype=np.int16)
        hard = np.zeros((16, 16), dtype=np.uint8)
        if hard_negative and i == 0:
            hard[4:8, 4:8] = 1
        loss = np.ones((16, 16), dtype=np.uint8)
        if i == 0:
            loss[:, :] = 0
            loss[4:8, 4:8] = 1
        fname = f"paired_{i:06d}.npz"
        np.savez_compressed(
            data_dir / fname,
            features=features,
            weak_mask=weak,
            label_mask=label,
            category_mask=category,
            hard_negative_mask=hard,
            loss_mask=loss,
        )
        manifest.append({
            "file": fname,
            "world_x": 0,
            "world_y": 0,
            "world_z": 0,
            "shape": [16, 16, 16],
            "weak_columns": int(weak.sum()),
            "label_columns": int(label.sum()),
        })
    (data_dir / "manifest.json").write_text(json.dumps(manifest))
    (data_dir / "config.json").write_text(json.dumps({
        "feature_names": PAIRED_FEATURE_NAMES,
        "in_channels": len(PAIRED_FEATURE_NAMES),
        "tile_shape": [16, 16, 16],
    }))
    return data_dir


def test_paired_bev_dataset_target_modes(tmp_path):
    data_dir = write_paired_dataset(tmp_path, num_samples=1)

    weak_item = PairedBEVDataset(data_dir, target_mode="weak")[0]
    label_item = PairedBEVDataset(data_dir, target_mode="label")[0]
    combined_item = PairedBEVDataset(data_dir, target_mode="combined")[0]
    paired_item = PairedBEVDataset(data_dir, target_mode="combined", feature_mode="paired")[0]

    assert weak_item["features"].shape == (len(BEV_FEATURE_NAMES), 16, 16)
    assert paired_item["features"].shape == (len(PAIRED_FEATURE_NAMES), 16, 16)
    assert weak_item["mask"].sum() == 16
    assert label_item["mask"].sum() == 4
    assert combined_item["mask"].sum() == 16
    assert combined_item["loss_mask"].sum() == 16


def test_paired_bev_dataset_hard_negative_overrides_weak_target(tmp_path):
    data_dir = write_paired_dataset(tmp_path, num_samples=1, hard_negative=True)

    weak_item = PairedBEVDataset(data_dir, target_mode="weak")[0]
    combined_item = PairedBEVDataset(data_dir, target_mode="combined")[0]

    assert weak_item["mask"].sum() == 0
    assert combined_item["mask"].sum() == 0
    assert combined_item["loss_mask"].sum() == 16


def test_train_bev_pairs_smoke(tmp_path):
    data_dir = write_paired_dataset(tmp_path, num_samples=3)
    output_dir = tmp_path / "model"

    result = train_bev_pairs(
        data_dir=data_dir,
        output_dir=output_dir,
        target_mode="combined",
        base_channels=2,
        epochs=1,
        batch_size=1,
        val_ratio=0.34,
        pos_weight=1.0,
    )

    assert (output_dir / "bev_unet.pt").exists()
    assert (output_dir / "config.json").exists()
    config = json.loads((output_dir / "config.json").read_text())
    assert config["feature_mode"] == "target"
    assert config["in_channels"] == len(BEV_FEATURE_NAMES)
    assert result["final_train_loss"] is not None


def test_bev_scanner_rejects_paired_channel_model(tmp_path):
    palette, _, palette_path = make_palette(tmp_path)
    model = BEVUNet(in_channels=len(PAIRED_FEATURE_NAMES), base_channels=2)
    model_path = tmp_path / "bev_unet.pt"
    torch.save(model.state_dict(), model_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "architecture": "paired_bev_unet",
        "feature_names": PAIRED_FEATURE_NAMES,
        "in_channels": len(PAIRED_FEATURE_NAMES),
        "base_channels": 2,
        "tile_shape": [16, 16, 16],
    }))

    with pytest.raises(ValueError, match="target-world BEV models"):
        BEVWorldScanner(
            model_path=model_path,
            config_path=config_path,
            palette_path=palette_path,
            device="cpu",
        )
