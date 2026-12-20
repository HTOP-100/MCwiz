from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection import voxel_proposals as vp
from mcwiz_data.detection.diff_proposals import DiffProposal, build_column_mask
from mcwiz_data.detection.proposal_bev_pairs import decode_mask_bits_fast, iter_proposal_entries
from mcwiz_data.detection.voxel_model import VoxelUNet
from mcwiz_data.detection.voxel_proposals import export_voxel_proposals
from mcwiz_data.detection.voxel_tiles import (
    build_kind_vocabulary,
    build_voxel_tiles,
    kind_lookup,
    load_voxel_tile,
    outside_kind_index,
)
from mcwiz_data.io.unified import BlockState


# A region away from the world origin, with a negative X, so that local and world coordinates differ.
REGION = (-1, 2)
NAME = "r.-1.2"
X0, Z0 = REGION[0] * 512, REGION[1] * 512
CLASSES = ["natural", "generated", "player"]
BLOCKS = {
    "air": BlockState("minecraft:air"),
    "stone": BlockState("minecraft:stone"),
    "dirt": BlockState("minecraft:dirt"),
    "glass": BlockState("minecraft:glass"),
    "obsidian": BlockState("minecraft:obsidian"),
    "planks": BlockState("minecraft:oak_planks"),
    "emerald": BlockState("minecraft:emerald_block"),
    "beacon": BlockState("minecraft:beacon"),
}


def at_world(x, y, z):
    """World coordinates of a local position in REGION."""
    return (X0 + x, y, Z0 + z)


class SparseWorld:
    """Blocks of one region by local (x, Y, z), on a stone floor at Y 0..3 in the chunks listed in `floors`."""

    def __init__(self, ids):
        self.ids = ids
        self.blocks = {}
        self.floors = set()

    def put(self, name, x, y, z):
        self.blocks[(x, y, z)] = self.ids[name]

    def block(self, x, y, z):
        if (x, y, z) in self.blocks:
            return self.blocks[(x, y, z)]
        if (x // 16, z // 16) in self.floors and 0 <= y <= 3:
            return self.ids["stone"]
        return self.ids["air"]

    def sections(self):
        chunks = {}

        def section(cx, cz, sy):
            sections = chunks.setdefault((cx, cz), {})
            return sections.setdefault(sy, np.full((16, 16, 16), self.ids["air"], dtype=np.int32))

        for cx, cz in self.floors:
            section(cx, cz, 0)[:, 0:4, :] = self.ids["stone"]
        for (x, y, z), block_id in self.blocks.items():
            section(x // 16, z // 16, y // 16)[x % 16, y % 16, z % 16] = block_id
        return chunks


def entry_from_voxels(entry_id, voxels, extra_stats=None):
    """A proposal record holding exactly `voxels`, given by local (x, Y, z) of REGION."""
    coords = np.array(sorted(voxels))
    low = coords.min(axis=0)
    mask = np.zeros(tuple(coords.max(axis=0) - low + 1), dtype=bool)
    mask[tuple((coords - low).T)] = True
    origin = at_world(*(int(value) for value in low))
    stats = {
        "component_layer": "object",
        "source": "bev_model",
        "mean_score": 0.8,
        "world_bounds": {"min": list(origin), "max": [origin[i] + mask.shape[i] - 1 for i in range(3)]},
        **(extra_stats or {}),
    }
    proposal = DiffProposal(
        id=entry_id, parent_id=None, origin=origin, shape=mask.shape, mask=mask,
        stats=stats, category_hint="unknown_modified",
    )
    entry = proposal.to_json()
    entry["tags"] = ["bev_model", "train_region"]
    return entry


def first_stage_entry(world, entry_id, columns, windows, extra=(), extra_stats=None):
    """A proposal as the first stage writes it: every non-air block of its columns inside its Y windows."""
    air = world.ids["air"]
    voxels = {
        (x, y, z)
        for x, z in columns
        for window in windows
        for y in range(-64 + 64 * window, 64 * window)
        if world.block(x, y, z) != air
    }
    return entry_from_voxels(entry_id, voxels | set(extra), extra_stats)


class RuleModel(torch.nn.Module):
    """Calls a voxel player when it holds one of `player_kinds` or touches `obsidian` across a face."""

    def __init__(self, player_kinds, obsidian):
        super().__init__()
        self.player_kinds = set(player_kinds)
        self.obsidian = obsidian
        self.batches = []

    def forward(self, kinds):
        self.batches.append(kinds.clone())
        obsidian = kinds == self.obsidian
        touches = torch.zeros_like(obsidian)
        touches[:, 1:] |= obsidian[:, :-1]
        touches[:, :-1] |= obsidian[:, 1:]
        touches[:, :, 1:] |= obsidian[:, :, :-1]
        touches[:, :, :-1] |= obsidian[:, :, 1:]
        touches[:, :, :, 1:] |= obsidian[:, :, :, :-1]
        touches[:, :, :, :-1] |= obsidian[:, :, :, 1:]
        player = touches.clone()
        for pk in self.player_kinds:
            player |= kinds == pk
        logits = torch.zeros((kinds.shape[0], 3, *kinds.shape[1:]))
        logits[:, 0] = 1.0
        logits[:, 2] = 2.0 * player.float()
        return logits


def make_setup(tmp_path, monkeypatch, build_blocks_fn, build_entries_fn, empty_region_fn=None, fake_model=True):
    palette = BlockPalette()
    ids = {name: palette.get_or_add(state) for name, state in BLOCKS.items()}
    palette_path = tmp_path / "palette.json"
    palette.save(palette_path)
    vocab = build_kind_vocabulary([palette_path])
    kinds = kind_lookup(palette, vocab)

    world = SparseWorld(ids)
    build_blocks_fn(world)
    empty_world = SparseWorld(ids)
    if empty_region_fn is not None:
        empty_region_fn(empty_world)

    world_dir = tmp_path / "world"
    (world_dir / "region").mkdir(parents=True)
    (world_dir / "region" / f"{NAME}.mca").write_bytes(b"")
    if empty_region_fn is not None:
        (world_dir / "region" / "r.0.0.mca").write_bytes(b"")
    sections = world.sections()
    empty_sections = empty_world.sections()
    loads = []

    def fake_load_region_sections(path, _palette):
        fname = Path(path).name
        loads.append(fname)
        if fname == f"{NAME}.mca":
            return {key: {y: array.copy() for y, array in by_y.items()} for key, by_y in sections.items()}
        if fname == "r.0.0.mca":
            return {key: {y: array.copy() for y, array in by_y.items()} for key, by_y in empty_sections.items()}
        return {}

    monkeypatch.setattr("mcwiz_data.detection.voxel_proposals.load_region_sections", fake_load_region_sections)

    model_dir = tmp_path / "voxel_model"
    model_dir.mkdir()
    player_kinds = [int(kinds[ids["glass"]]), int(kinds[ids["emerald"]]), int(kinds[ids["beacon"]])]
    model = RuleModel(player_kinds, int(kinds[ids["obsidian"]]))
    config = {
        "architecture": "voxel_unet", "vocab": vocab, "vocab_size": len(vocab), "classes": CLASSES,
        "margin": 8, "core_shape": [64, 64, 64],
    }
    if fake_model:
        monkeypatch.setattr(
            "mcwiz_data.detection.voxel_proposals.load_voxel_model",
            lambda _model_dir, device="auto": (model, config, "cpu"),
        )

    marks_dir = tmp_path / "marks"
    marks_dir.mkdir()
    entries = build_entries_fn(world)
    (marks_dir / f"{NAME}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    (marks_dir / "r.0.0.jsonl").write_text("")
    (marks_dir / "r.3.3.jsonl").write_text(json.dumps(entries[0]) + "\n")
    return SimpleNamespace(
        palette=palette, palette_path=palette_path, vocab=vocab, kinds=kinds, ids=ids,
        world=world, world_dir=world_dir, marks_dir=marks_dir, model_dir=model_dir,
        model=model, loads=loads, entries={e["id"]: e for e in entries}, sections=fake_load_region_sections,
    )


def decode(entry):
    dims = entry["dimensions"]
    return decode_mask_bits_fast(entry["mask_bits_base64"], (dims["width"], dims["height"], dims["length"]))


def world_voxels(entry):
    origin = entry["origin"]
    return {
        (origin["x"] + int(x), origin["y"] + int(y), origin["z"] + int(z)) for x, y, z in np.argwhere(decode(entry))
    }


def all_world_voxels(path):
    entries = list(iter_proposal_entries(path))
    return set().union(*(world_voxels(e) for e in entries)) if entries else set()


def test_merges_bridged_walls_anchors_disconnected_clusters_and_rejects_small_proposals(tmp_path, monkeypatch):
    def build_blocks(w):
        w.floors.update({(0, 0), (1, 1)})
        # Wall with a 2-column gap (x=22..23) unmarked by Stage-1.
        for x in range(20, 26):
            for y in range(10, 14):
                w.put("glass", x, y, 20)
        # Disconnected cluster far away in the same tile (simulates untouched village house).
        for y in range(10, 16):
            w.put("glass", 50, y, 50)
        # Small proposal with only 2 glass blocks + obsidian whose air neighbors must not count.
        w.put("glass", 5, 10, 5)
        w.put("glass", 5, 11, 5)
        w.put("obsidian", 5, 14, 5)

    def build_entries(w):
        return [
            first_stage_entry(w, "wall-left", [(20, 20), (21, 20)], [1]),
            first_stage_entry(w, "wall-right", [(24, 20), (25, 20)], [1]),
            first_stage_entry(w, "too-small", [(5, 5)], [1], extra=[(5, 13, 5), (5, 15, 5)]),
        ]

    setup = make_setup(tmp_path, monkeypatch, build_blocks, build_entries)

    res = export_voxel_proposals(
        setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path,
        tmp_path / "out", rejected_dir=tmp_path / "rej", device="cpu",
        spillover_rounds=0, seed_rare_blocks=False, anchor=True,
    )
    kept = list(iter_proposal_entries(tmp_path / "out" / f"{NAME}.jsonl"))
    rejected = list(iter_proposal_entries(tmp_path / "rej" / f"{NAME}.jsonl"))
    # The two wall halves + 2-column gap merge into one 24-voxel proposal; disconnected cluster is dropped.
    assert len(kept) == 1
    assert world_voxels(kept[0]) == {at_world(x, y, 20) for x in range(20, 26) for y in range(10, 14)}
    assert kept[0]["origin"] == {"x": X0 + 20, "y": 10, "z": Z0 + 20}
    assert kept[0]["dimensions"] == {"width": 6, "height": 4, "length": 1}
    assert kept[0]["included_blocks"] == 24
    assert kept[0]["column_mask"] == build_column_mask(decode(kept[0]))
    assert kept[0]["tags"] == ["train_region", "voxel_model"]
    assert kept[0]["stats"]["voxel_model"]["seeded_by"] == "stage1"
    assert [e["id"] for e in rejected] == ["too-small"]
    assert rejected[0]["stats"]["voxel_model"]["player_voxels"] == 2
    assert rejected[0]["tags"] == setup.entries["too-small"]["tags"] + ["voxel_rejected"]
    assert res["kept"] == 1 and res["rejected"] == 1 and res["regions_without_world"] == ["r.3.3"]

    # With anchor=False, the disconnected cluster is kept too.
    export_voxel_proposals(
        setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path,
        tmp_path / "out_unanchored", device="cpu", spillover_rounds=0, seed_rare_blocks=False, anchor=False,
    )
    kept_unanchored = list(iter_proposal_entries(tmp_path / "out_unanchored" / f"{NAME}.jsonl"))
    assert len(kept_unanchored) == 2
    assert {e["included_blocks"] for e in kept_unanchored} == {24, 6}

    with pytest.raises(ValueError, match="min_player_voxels"):
        export_voxel_proposals(
            setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path,
            tmp_path / "zero", device="cpu", min_player_voxels=0,
        )


def test_spills_across_y_window_and_horizontal_tile_borders(tmp_path, monkeypatch):
    def build_blocks(w):
        # Vertical tower crossing Y=63 -> Y=64..67 (window 1 -> window 2), Stage-1 marks only window 1.
        for y in range(60, 68):
            w.put("glass", 30, y, 20)
        # Horizontal bridge crossing x=63 -> x=64..67 (tile (0,0) -> tile (64,0)), Stage-1 marks only x<=63.
        for x in range(60, 68):
            w.put("glass", x, 20, 30)

    def build_entries(w):
        return [
            first_stage_entry(w, "tower-bot", [(30, 20)], [1]),
            first_stage_entry(w, "bridge-west", [(x, 30) for x in range(60, 64)], [1]),
        ]

    setup = make_setup(tmp_path, monkeypatch, build_blocks, build_entries)

    res_spill = export_voxel_proposals(
        setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path,
        tmp_path / "out_spill", device="cpu", spillover_rounds=4, seed_rare_blocks=False,
    )
    expected = {at_world(30, y, 20) for y in range(60, 68)} | {at_world(x, 20, 30) for x in range(60, 68)}
    assert all_world_voxels(tmp_path / "out_spill" / f"{NAME}.jsonl") == expected
    assert res_spill["seed_tiles"] == 1 and res_spill["spillover_tiles"] == 2 and res_spill["tiles"] == 3

    res_nospill = export_voxel_proposals(
        setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path,
        tmp_path / "out_nospill", device="cpu", spillover_rounds=0, seed_rare_blocks=False,
    )
    assert all_world_voxels(tmp_path / "out_nospill" / f"{NAME}.jsonl") == (
        {at_world(30, y, 20) for y in range(60, 64)} | {at_world(x, 20, 30) for x in range(60, 64)}
    )
    assert res_nospill["spillover_tiles"] == 0 and res_nospill["tiles"] == 1


def test_rare_block_seeding_finds_isolated_beacons_including_empty_marks_region(tmp_path, monkeypatch):
    def build_main(w):
        for y in range(10, 15):
            w.put("glass", 10, y, 10)
        # Isolated emerald beacon far away in tile (256, 256), window 2 (Y=64..127).
        for x in range(270, 273):
            for z in range(270, 273):
                w.put("emerald", x, 66, z)
        w.put("beacon", 271, 67, 271)

    def build_empty(w):
        # Isolated emerald beacon in r.0.0 whose Stage-1 marks file is empty.
        for x in range(100, 102):
            for z in range(100, 102):
                w.put("emerald", x, 70, z)
        w.put("beacon", 100, 71, 100)

    def build_entries(w):
        return [first_stage_entry(w, "glass-only", [(10, 10)], [1])]

    setup = make_setup(tmp_path, monkeypatch, build_main, build_entries, empty_region_fn=build_empty)

    res = export_voxel_proposals(
        setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path,
        tmp_path / "out_rare", device="cpu",
    )
    main_kept = list(iter_proposal_entries(tmp_path / "out_rare" / f"{NAME}.jsonl"))
    empty_kept = list(iter_proposal_entries(tmp_path / "out_rare" / "r.0.0.jsonl"))
    assert len(main_kept) == 2
    by_seed = {e["stats"]["voxel_model"]["seeded_by"]: e for e in main_kept}
    assert set(by_seed) == {"stage1", "rare_block"}
    assert len(world_voxels(by_seed["rare_block"])) == 10
    assert "rare_block_seed" in by_seed["rare_block"]["tags"]
    assert len(empty_kept) == 1 and empty_kept[0]["included_blocks"] == 5
    assert empty_kept[0]["stats"]["voxel_model"]["seeded_by"] == "rare_block"
    assert res["rare_seed_tiles"] == 2 and res["regions_with_proposals"] == 2


def test_margin_outside_padding_and_tile_parity_with_voxel_tiles(tmp_path, monkeypatch):
    def build_blocks(w):
        # f: dirt at Y 64 on obsidian at Y 63 (margin across window boundary).
        for x in (80, 81):
            for z in (10, 11):
                w.put("obsidian", x, 63, z)
                w.put("dirt", x, 64, z)
        # h: dirt at x 64 beside obsidian at x 63 in an unmarked tile (margin across tile boundary).
        for y in range(40, 44):
            w.put("obsidian", 63, y, 90)
            w.put("dirt", 64, y, 90)
        # West region border at x=0 (tests <outside> padding).
        for y in range(30, 34):
            w.put("glass", 0, y, 10)

    def build_entries(w):
        return [
            first_stage_entry(w, "f", [(x, z) for x in (80, 81) for z in (10, 11)], [2]),
            first_stage_entry(w, "h", [(64, 90)], [1]),
            first_stage_entry(w, "west", [(0, 10)], [1]),
        ]

    setup = make_setup(tmp_path, monkeypatch, build_blocks, build_entries)
    monkeypatch.setattr("mcwiz_data.detection.voxel_tiles.load_region_sections", setup.sections)
    build_voxel_tiles(
        setup.world_dir, setup.world_dir, setup.marks_dir, tmp_path / "tiles", setup.palette_path, setup.vocab,
        regions=[NAME], min_marked_columns=1,
    )
    manifest = json.loads((tmp_path / "tiles" / "manifest.json").read_text())

    export_voxel_proposals(
        setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path,
        tmp_path / "out", batch_size=2, device="cpu", spillover_rounds=0, seed_rare_blocks=False,
    )
    kept_voxels = all_world_voxels(tmp_path / "out" / f"{NAME}.jsonl")
    assert {at_world(x, 64, z) for x in (80, 81) for z in (10, 11)} <= kept_voxels
    assert {at_world(64, y, 90) for y in range(40, 44)} <= kept_voxels

    inputs = torch.cat(setup.model.batches)
    assert inputs.shape[0] == len(manifest)
    for entry, kinds in zip(manifest, inputs):
        assert np.array_equal(kinds.numpy(), load_voxel_tile(tmp_path / "tiles" / entry["file"])["kinds"]), entry
    outside_idx = outside_kind_index(setup.vocab)
    assert (inputs[0, :8] == outside_idx).all()


def test_unjudged_outside_voxels_summary_resume_and_oversized_split(tmp_path, monkeypatch):
    def build_blocks(w):
        for y in range(10, 15):
            w.put("glass", 10, y, 10)
        w.put("glass", 0, 30, 60)

    def build_entries(w):
        return [
            first_stage_entry(w, "in-region", [(10, 10)], [1]),
            # Four voxels west of the region (unjudged) + one inside.
            entry_from_voxels("outside", {(x, 30, 60) for x in range(-4, 1)}),
        ]

    setup = make_setup(tmp_path, monkeypatch, build_blocks, build_entries)
    out, rej = tmp_path / "out", tmp_path / "rej"
    result = export_voxel_proposals(
        setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path,
        out, rejected_dir=rej, device="cpu", spillover_rounds=0, seed_rare_blocks=False,
    )
    summary = json.loads((out / "voxel_export.json").read_text())
    assert {k: v for k, v in result.items() if k != "output_dir"} == summary
    assert summary["format"] == "mcwiz_voxel_proposal_export_v2"
    assert summary["unjudged_voxels"] == 4 and summary["kept"] == 2
    assert {at_world(x, 30, 60) for x in range(-4, 0)} <= all_world_voxels(out / f"{NAME}.jsonl")
    assert setup.loads == [f"{NAME}.mca"]

    # Resume skips already-completed regions without reloading chunks or running the model.
    setup.loads.clear()
    setup.model.batches.clear()
    resumed = export_voxel_proposals(
        setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path,
        out, rejected_dir=rej, device="cpu", spillover_rounds=0, seed_rare_blocks=False, resume=True,
    )
    assert setup.loads == [] and setup.model.batches == [] and resumed["resumed_regions"] == 2

    # Oversized component splitting under a small MAX_MASK_VOLUME
    monkeypatch.setattr(vp, "MAX_MASK_VOLUME", 150)
    player = {1: np.zeros((512, 64, 512), dtype=bool)}
    player[1][10:26, 10:14, 10:14] = True  # 16 * 4 * 4 = 256 > 150; each 8 * 4 * 4 = 128 <= 150
    kept, rejected, stats = vp.grow_proposals(
        [], REGION, player, min_player_voxels=4, anchor=False, max_component_x=8, max_component_z=8,
    )
    assert len(kept) == 2 and not rejected
    assert kept[0]["parent_id"] == kept[1]["parent_id"] and kept[0]["parent_id"] is not None
    assert sum(e["included_blocks"] for e in kept) == 256 and stats["voxels_after"] == 256


def test_real_voxel_unet_v1_and_v2_serve_cleanly(tmp_path, monkeypatch):
    def build_blocks(w):
        for y in range(10, 15):
            w.put("glass", 10, y, 10)

    def build_entries(w):
        return [first_stage_entry(w, "a", [(10, 10)], [1])]

    setup = make_setup(tmp_path, monkeypatch, build_blocks, build_entries, fake_model=False)
    torch.manual_seed(0)
    model = VoxelUNet(vocab_size=len(setup.vocab), embed_dim=2, base_channels=2)
    torch.save(model.state_dict(), setup.model_dir / "voxel_unet.pt")
    config = {
        "architecture": "voxel_unet", "vocab_size": len(setup.vocab), "vocab": setup.vocab, "embed_dim": 2,
        "base_channels": 2, "classes": CLASSES, "margin": 8, "core_shape": [64, 64, 64],
    }
    (setup.model_dir / "config.json").write_text(json.dumps(config))

    res = export_voxel_proposals(
        setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path,
        tmp_path / "out_v1", device="cpu", spillover_rounds=0, seed_rare_blocks=False, min_player_voxels=1,
    )
    assert res["tiles"] == 1

    config["core_shape"] = [32, 32, 32]
    (setup.model_dir / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="cores"):
        export_voxel_proposals(
            setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path, tmp_path / "bad", device="cpu",
        )

    v2_model = VoxelUNet(
        vocab_size=len(setup.vocab), embed_dim=2, base_channels=2,
        use_world_y=True, dilated_bottleneck=True,
    )
    torch.save(v2_model.state_dict(), setup.model_dir / "voxel_unet.pt")
    config.update({"core_shape": [64, 64, 64], "use_world_y": True, "dilated_bottleneck": True})
    (setup.model_dir / "config.json").write_text(json.dumps(config))
    res_v2 = export_voxel_proposals(
        setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path,
        tmp_path / "out_v2", device="cpu", spillover_rounds=1, seed_rare_blocks=True, min_player_voxels=1,
    )
    assert res_v2["tiles"] >= 1


def test_neighbor_region_border_margin_populates_across_region_edge(tmp_path, monkeypatch):
    def build_blocks(w):
        # Dirt blocks right at the west border (x=0) of r.-1.2; RuleModel only calls dirt player
        # when it touches obsidian, which will sit at x=511 of neighbour region r.-2.2.
        for y in range(20, 24):
            w.put("dirt", 0, y, 10)

    def build_entries(w):
        return [first_stage_entry(w, "border-dirt", [(0, 10)], [1])]

    setup = make_setup(tmp_path, monkeypatch, build_blocks, build_entries)

    neighbor = SparseWorld(setup.ids)
    for y in range(20, 24):
        neighbor.put("obsidian", 511, y, 10)
    neighbor_sections = neighbor.sections()
    neighbor_calls = []

    def fake_subset(path, _palette, coords):
        neighbor_calls.append((Path(path).name, sorted(coords)))
        if Path(path).name == "r.-2.2.mca":
            return {c: {y: arr.copy() for y, arr in neighbor_sections[c].items()} for c in coords if c in neighbor_sections}
        return {}

    monkeypatch.setattr("mcwiz_data.detection.voxel_proposals.load_region_chunk_subset", fake_subset)

    export_voxel_proposals(
        setup.world_dir, setup.marks_dir, setup.model_dir, setup.palette_path,
        tmp_path / "out_neighbor", device="cpu", spillover_rounds=0, seed_rare_blocks=False, min_player_voxels=4,
    )
    kept_voxels = all_world_voxels(tmp_path / "out_neighbor" / f"{NAME}.jsonl")
    assert {at_world(0, y, 10) for y in range(20, 24)} == kept_voxels
    assert any(name == "r.-2.2.mca" and (31, 0) in coords for name, coords in neighbor_calls)
    # Border chunk x=511 of r.-2.2 landed at margin index 7 (adjacent to core index 8).
    inputs = torch.cat(setup.model.batches)
    obs_kind = int(setup.kinds[setup.ids["obsidian"]])
    assert (inputs[0, 7, 8 + 20 : 8 + 24, 8 + 10] == obs_kind).all()
    # Missing north neighbour r.-1.1 stayed <outside> in the north margin.
    outside_idx = outside_kind_index(setup.vocab)
    assert (inputs[0, 8:, :, :8] == outside_idx).all()
