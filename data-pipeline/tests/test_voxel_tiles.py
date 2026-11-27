from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.diff_proposals import DiffProposal
from mcwiz_data.detection.generated_structures import SIGNIFICANCE_RULES
from mcwiz_data.detection.voxel_tiles import (
    INSTANCE_IDS,
    LABEL_IGNORE,
    LABEL_RULES,
    OTHER_INDEX,
    OUTSIDE_KIND,
    build_kind_vocabulary,
    build_structure_voxel_tiles,
    build_voxel_tiles,
    kind_lookup,
    load_kind_vocabulary,
    load_voxel_tile,
    outside_kind_index,
    rasterize_marked_columns,
    save_kind_vocabulary,
)
from mcwiz_data.io.unified import BlockState


def write_proposals(path, entries):
    """A per-region proposal file of `(name, origin, mask)` or `(name, origin, mask, layer)` entries."""
    lines = []
    for name, origin, mask, *layer in entries:
        proposal = DiffProposal(
            id=name, parent_id=None, origin=origin, shape=mask.shape, mask=mask,
            stats={"component_layer": layer[0] if layer else "object"}, category_hint="unknown_modified",
        )
        lines.append(json.dumps(proposal.to_json()) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines))


def piece_index(*bboxes, structure="minecraft:village_plains"):
    """A loaded structure index with one start whose pieces have these boxes (world blocks, ends inclusive)."""
    return [{
        "region": "r.0.0", "id": structure,
        "pieces": [{"template": f"piece_{i}", "bbox": list(bbox)} for i, bbox in enumerate(bboxes)],
    }]


# Widened by the margin (1, 3, 1) this box is x 9..13, y 6..15, z 1..5, and it reaches the generated
# planks at (9, 6, 1) of the tiny world through the margin alone.
TINY_STRUCTURES = piece_index((10, 9, 2, 12, 12, 4))


NAMES = {
    "air": BlockState("minecraft:air"),
    "cave_air": BlockState("minecraft:cave_air"),
    "stone": BlockState("minecraft:stone"),
    "granite": BlockState("minecraft:granite"),
    "water": BlockState("minecraft:water"),
    "planks": BlockState("minecraft:oak_planks"),
    "glass": BlockState("minecraft:glass"),
    "trapdoor": BlockState("minecraft:spruce_trapdoor", {"half": "top"}),
}


def test_vocabulary_keeps_leaves_set_by_hand_apart_from_leaves_that_grew(tmp_path):
    palette = BlockPalette()
    for state in (BlockState("minecraft:air"), BlockState("minecraft:oak_leaves", {"distance": "7", "persistent": "true"}),
                  BlockState("minecraft:birch_leaves", {"distance": "2", "persistent": "false"}),
                  BlockState("minecraft:azalea_leaves", {"distance": "7", "persistent": "true"})):
        palette.get_or_add(state)
    palette.save(tmp_path / "palette.json")

    vocab = build_kind_vocabulary([tmp_path / "palette.json"])

    assert vocab == ["air", "<other>", "<outside>", "azalea_leaves_placed", "wood_leaves", "wood_leaves_placed"]
    table = kind_lookup(palette, vocab)
    assert [vocab[i] for i in table.tolist()] == ["air", "wood_leaves_placed", "wood_leaves", "azalea_leaves_placed"]


def test_vocabulary_keeps_stripped_horizontal_logs_and_placed_mushroom_stem(tmp_path):
    palette = BlockPalette()
    for state in (
        BlockState("minecraft:air"),
        BlockState("minecraft:oak_log", {"axis": "y"}),
        BlockState("minecraft:spruce_log", {"axis": "x"}),
        BlockState("minecraft:birch_log", {"axis": "z"}),
        BlockState("minecraft:stripped_oak_log", {"axis": "y"}),
        BlockState("minecraft:stripped_dark_oak_log", {"axis": "x"}),
        BlockState("minecraft:mushroom_stem", {"down": "false", "up": "false", "east": "true"}),
        BlockState("minecraft:mushroom_stem", {"down": "true", "up": "true", "east": "true"}),
    ):
        palette.get_or_add(state)
    palette.save(tmp_path / "palette.json")

    vocab = build_kind_vocabulary([tmp_path / "palette.json"])
    table = kind_lookup(palette, vocab)
    assert [vocab[i] for i in table.tolist()] == [
        "air",
        "wood_log",
        "wood_log_horizontal",
        "wood_log_horizontal",
        "stripped_wood_log",
        "stripped_wood_log_horizontal",
        "mushroom_stem",
        "mushroom_stem_placed",
    ]


def test_vocabulary_merges_air_drops_state_and_wood_and_sends_unknown_kinds_to_other(tmp_path):
    first, second = BlockPalette(), BlockPalette()
    for state in (BlockState("minecraft:air"), BlockState("minecraft:cave_air"), BlockState("minecraft:stone"),
                  BlockState("minecraft:spruce_trapdoor", {"half": "top"})):
        first.get_or_add(state)
    for state in (BlockState("minecraft:void_air"), BlockState("minecraft:dark_oak_trapdoor"),
                  BlockState("minecraft:stripped_birch_log", {"axis": "y"})):
        second.get_or_add(state)
    first.save(tmp_path / "first.json")
    second.save(tmp_path / "second.json")

    vocab = build_kind_vocabulary([tmp_path / "first.json", tmp_path / "second.json"])

    assert vocab == ["air", "<other>", "<outside>", "stone", "stripped_wood_log", "wood_trapdoor"]
    assert outside_kind_index(vocab) == 2
    assert outside_kind_index(["air", "<other>", "stone"]) == 0
    save_kind_vocabulary(vocab, tmp_path / "vocab.json")
    assert load_kind_vocabulary(tmp_path / "vocab.json") == vocab
    with pytest.raises(ValueError):
        save_kind_vocabulary(["stone", "air", "<other>"], tmp_path / "bad.json")

    # A block the vocabulary does not know, added to the palette later, falls under <other>.
    first.get_or_add(BlockState("minecraft:diamond_block"))
    table = kind_lookup(first, vocab)
    assert table.dtype == np.uint16
    by_name = {name: int(table[block_id]) for name, block_id in first.block_to_id.items()}
    assert by_name["air"] == by_name["cave_air"] == 0
    assert by_name["spruce_trapdoor[half=top]"] == vocab.index("wood_trapdoor")
    assert by_name["diamond_block"] == OTHER_INDEX == 1


def section(fill, ground=None, ground_rows=4):
    array = np.full((16, 16, 16), fill, dtype=np.int32)
    if ground is not None:
        array[:, :ground_rows, :] = ground
    return array


def make_worlds(tmp_path, monkeypatch, headers=None):
    """A region r.0.0 with two marked tiles in the window Y 0..63, and the marks of a model export.

    Coordinates are world blocks; region r.0.0 starts at the world origin. The
    blocks sit at asymmetric places so that an axis swap moves every one of them.
    """
    palette = BlockPalette()
    ids = {name: palette.get_or_add(state) for name, state in NAMES.items()}
    palette_path = tmp_path / "palette.json"
    palette.save(palette_path)

    deep = section(ids["stone"])                         # Y -16..-1
    deep[3, 14, 5] = ids["granite"]                      # Y -2, in the lower margin
    deep[4, 8, 6] = ids["granite"]                       # Y -8, the lowest margin row
    deep[5, 7, 7] = ids["granite"]                       # Y -9, below the margin
    surface = section(ids["air"], ids["stone"])          # Y 0..15, stone at Y 0..3
    surface[5, 4, 3] = ids["water"]
    surface[9, 6, 1] = ids["planks"]                     # in both worlds: generated inside TINY_STRUCTURES
    surface[1, 8, 1] = ids["cave_air"]
    high = section(ids["air"])                           # Y 64..79
    high[1, 0, 2] = ids["glass"]                         # Y 64, in the upper margin, in no piece box
    east = section(ids["air"], ids["stone"])             # chunk (4, 0): x 64..79, in the margin of the first tile
    east[2, 5, 2] = ids["planks"]                        # in both worlds and in no piece box
    clean = {
        (0, 0): {-1: deep, 0: surface, 4: high},
        (4, 0): {0: east},
        (0, 2): {0: section(ids["air"], ids["stone"])},
        (0, 4): {0: section(ids["air"], ids["stone"])},
    }
    target = {key: {y: array.copy() for y, array in sections.items()} for key, sections in clean.items()}
    target[(0, 0)][0][2, 5, 7] = ids["planks"]           # placed
    target[(0, 0)][0][6, 3, 11] = ids["air"]             # a stone block taken away
    target[(0, 0)][-1][7, 13, 9] = ids["glass"]          # placed at Y -3, in the lower margin
    target[(0, 2)][0][12, 4, 8] = ids["trapdoor"]        # placed at (12, 4, 40)

    worlds = {}
    for name in ("target_world", "clean_world", "twin_world"):
        region_dir = tmp_path / name / "region"
        region_dir.mkdir(parents=True)
        path = region_dir / "r.0.0.mca"
        if headers and name in headers:
            header = bytearray(8192)
            for cx, cz in headers[name]:
                struct.pack_into(">I", header, 4 * (cx + cz * 32), (2 << 8) | 1)
            path.write_bytes(bytes(header))
        else:
            path.write_bytes(b"")
        worlds[name] = tmp_path / name

    def fake_load_region_sections(path, _palette):
        chunks = clean if "clean_world" in str(path) else target
        return {key: {y: array.copy() for y, array in sections.items()} for key, sections in chunks.items()}

    monkeypatch.setattr("mcwiz_data.detection.voxel_tiles.load_region_sections", fake_load_region_sections)

    marks_dir = tmp_path / "marks"
    write_proposals(marks_dir / "r.0.0.jsonl", [
        ("a", (0, 10, 0), np.ones((4, 1, 3), dtype=bool)),       # 12 columns of the first tile
        ("b", (40, 20, 3), np.ones((1, 1, 1), dtype=bool)),      # one more, at an asymmetric place
        ("c", (64, 0, 0), np.ones((7, 1, 1), dtype=bool)),       # 7 columns: too few for the tile at x 64
        ("d", (0, 30, 64), np.ones((8, 1, 1), dtype=bool)),      # 8 columns of the tile at z 64
        ("e", (-2, 40, 100), np.ones((4, 1, 1), dtype=bool)),    # reaches out of the region: 2 columns stay
        ("f", (200, 70, 200), np.ones((9, 1, 9), dtype=bool)),   # 81 columns of a tile in the window Y 64..127
    ])
    (marks_dir / "r.5.5.jsonl").write_text("")
    vocab = build_kind_vocabulary([palette_path])
    return worlds, marks_dir, palette_path, vocab


def kind(vocab, name):
    return vocab.index(name)


def test_rasterized_marks_are_cut_to_the_region_and_split_by_window(tmp_path, monkeypatch):
    _, marks_dir, _, _ = make_worlds(tmp_path, monkeypatch)

    marks = rasterize_marked_columns(marks_dir / "r.0.0.jsonl", (0, 0))

    assert marks.shape == (6, 512, 512)
    assert int(marks[1].sum()) == 12 + 1 + 7 + 8 + 2
    assert marks[1, 0:2, 100].all() and not marks[1, 2:, 100].any()
    assert int(marks[2].sum()) == 81 and not marks[[0, 3, 4, 5]].any()


def test_labels_margin_marks_and_manifest_of_a_tiny_world(tmp_path, monkeypatch):
    worlds, marks_dir, palette_path, vocab = make_worlds(tmp_path, monkeypatch)
    output_dir = tmp_path / "tiles"

    result = build_voxel_tiles(
        worlds["target_world"], worlds["clean_world"], marks_dir, output_dir, palette_path, vocab,
        structures=TINY_STRUCTURES, tags=["probe"], max_tiles_per_region=2,
    )

    manifest = json.loads((output_dir / "manifest.json").read_text())
    # The tile of the 81 columns in window Y 64..127 is the third and falls to the tile limit.
    assert [(e["world_x"], e["world_y"], e["world_z"], e["marked_columns"]) for e in manifest] == [
        (0, 0, 0, 13), (0, 0, 64, 10),
    ]
    first = manifest[0]
    assert first == {
        "file": "voxel_r.0.0_0000.npz", "region": "r.0.0.mca", "world_x": 0, "world_y": 0, "world_z": 0,
        "marked_columns": 13, "solid_voxels": 2 * 1024 - 1 + 4, "player_voxels": 2, "generated_voxels": 1,
        "ignored_voxels": 0, "removed_voxels": 1, "structure_kinds": ["village"], "tags": ["probe"],
    }
    assert manifest[1]["file"] == "voxel_r.0.0_0001.npz"
    assert (manifest[1]["player_voxels"], manifest[1]["generated_voxels"], manifest[1]["removed_voxels"]) == (0, 0, 0)

    tile = load_voxel_tile(output_dir / first["file"])
    assert set(tile) == {"kinds", "labels", "marked"}
    kinds, labels, marked = tile["kinds"], tile["labels"], tile["marked"]
    assert kinds.shape == labels.shape == (80, 80, 80) and marked.shape == (64, 64)
    assert (kinds.dtype, labels.dtype, marked.dtype) == (np.uint16, np.uint8, np.uint8)

    # The core starts at index 8: world (x, y, z) of this tile is index (x + 8, y + 8, z + 8).
    assert kinds[10, 13, 15] == kind(vocab, "wood_planks") and labels[10, 13, 15] == 2      # placed
    assert kinds[17, 14, 9] == kind(vocab, "wood_planks") and labels[17, 14, 9] == 1       # in the piece box
    assert kinds[8, 8, 8] == kind(vocab, "stone") and labels[8, 8, 8] == 0
    assert kinds[13, 12, 11] == kind(vocab, "water") and labels[13, 12, 11] == 0
    assert kinds[14, 11, 19] == 0 and labels[14, 11, 19] == 0                                # taken away
    assert kinds[9, 16, 9] == 0                                                              # cave air is air
    # (12, 4, 40): the trapdoor of another wood, found where X and Z say and not where they are swapped.
    assert kinds[20, 12, 48] == kind(vocab, "wood_trapdoor") and labels[20, 12, 48] == 2
    assert kinds[48, 12, 20] == 0
    assert int((labels == 2).sum()) == 3 and int((labels == 1).sum()) == 1

    # Outside the region (x < 0, z < 0) the margin holds <outside>, with label 0.
    outside_idx = kind(vocab, OUTSIDE_KIND)
    assert (kinds[:8] == outside_idx).all() and (kinds[:, :, :8] == outside_idx).all() and not labels[:8].any()
    # The lower margin holds Y -8..-1 of the window below, with its labels.
    assert kinds[11, 6, 13] == kind(vocab, "granite") and kinds[12, 0, 14] == kind(vocab, "granite")
    assert int((kinds == kind(vocab, "granite")).sum()) == 2                                 # not Y -9
    assert (kinds[8:24, 0:8, 8:24] != 0).all() and not kinds[24:72, 0:8, 24:72].any()
    assert kinds[15, 5, 17] == kind(vocab, "glass") and labels[15, 5, 17] == 2
    # The upper margin holds Y 64..71, and the margin east of the core the region's next chunks.
    # Glass and planks in both worlds but in no piece box are natural.
    assert kinds[9, 72, 10] == kind(vocab, "glass") and labels[9, 72, 10] == 0
    assert kinds[74, 13, 10] == kind(vocab, "wood_planks") and labels[74, 13, 10] == 0

    assert marked[0:4, 0:3].all() and marked[40, 3] == 1 and marked[3, 40] == 0
    assert int(marked.sum()) == 13
    second = load_voxel_tile(output_dir / manifest[1]["file"])["marked"]
    assert second[0:8, 0].all() and second[0:2, 36].all() and int(second.sum()) == 10

    config = json.loads((output_dir / "config.json").read_text())
    assert config["format"] == "mcwiz_voxel_tiles_v1"
    assert config["core_shape"] == [64, 64, 64] and config["margin"] == 8
    assert config["classes"] == ["natural", "generated", "player"]
    assert config["label_rules"] == LABEL_RULES
    assert config["vocab"] == vocab and config["air_index"] == 0 and config["other_index"] == 1
    assert config["significance_rules"] == SIGNIFICANCE_RULES
    assert config["structure_starts"] == 1
    assert config["marks_dir"] == str(marks_dir) and config["min_marked_columns"] == 8
    assert config["proposals_dir"] is None and config["instance_ids"] is None
    assert config["tiles"] == result["tiles"] == 2
    assert config["marked_tiles"] == 3
    assert config["regions"] == 1 and config["regions_passed_over"] == 1     # r.5.5 has an empty file
    assert config["player_voxels"] == 2 and config["removed_voxels"] == 1
    assert config["natural_voxels"] == 2 * 64 ** 3 - 3


def test_tiles_need_enough_marked_columns_and_the_clean_chunks_under_their_core(tmp_path, monkeypatch):
    # The clean world lacks chunk (0, 4), under the core of the tile at z 64. Chunk (4, 0) lies
    # only under the margin of the tile at the corner, and the clean world has it.
    worlds, marks_dir, palette_path, vocab = make_worlds(tmp_path, monkeypatch, headers={
        "target_world": [(0, 0), (4, 0), (0, 2), (0, 4)],
        "clean_world": [(0, 0), (4, 0), (0, 2)],
    })

    strict = build_voxel_tiles(
        worlds["target_world"], worlds["clean_world"], marks_dir, tmp_path / "strict", palette_path, vocab,
        regions=["r.0.0"],
    )
    loose = build_voxel_tiles(
        worlds["target_world"], worlds["clean_world"], marks_dir, tmp_path / "loose", palette_path, vocab,
        regions=["r.0.0.mca"], min_marked_columns=10, allow_missing_clean_chunks=True,
    )

    # The tiles hold 13, 7, 10, and 81 marked columns; 7 is too few for the default limit of 8.
    assert strict["marked_tiles"] == 3 and strict["skipped_missing_clean_chunks"] == 1 and strict["tiles"] == 2
    strict_manifest = json.loads((tmp_path / "strict" / "manifest.json").read_text())
    assert [(e["world_y"], e["world_z"]) for e in strict_manifest] == [(0, 0), (64, 192)]
    assert "tags" not in strict_manifest[0]
    assert loose["marked_tiles"] == 3 and loose["skipped_missing_clean_chunks"] == 0
    loose_manifest = json.loads((tmp_path / "loose" / "manifest.json").read_text())
    assert [(e["world_y"], e["world_z"]) for e in loose_manifest] == [(0, 0), (0, 64), (64, 192)]


def test_the_same_world_twice_has_no_player_blocks_and_labels_as_a_copy_would(tmp_path, monkeypatch):
    worlds, marks_dir, palette_path, vocab = make_worlds(tmp_path, monkeypatch)

    same = build_voxel_tiles(
        worlds["target_world"], worlds["target_world"], marks_dir, tmp_path / "same", palette_path, vocab,
        structures=TINY_STRUCTURES, max_tiles_per_region=1,
    )
    # The twin holds the same blocks under another path, so it is compared voxel by voxel.
    twin = build_voxel_tiles(
        worlds["target_world"], worlds["twin_world"], marks_dir, tmp_path / "twin", palette_path, vocab,
        structures=TINY_STRUCTURES, max_tiles_per_region=1,
    )

    assert same["player_voxels"] == twin["player_voxels"] == 0 and same["removed_voxels"] == 0
    # Without a clean world to compare with, the placed planks and trapdoor are only blocks outside
    # every piece box, and natural; the planks in the box are generated.
    assert same["generated_voxels"] == twin["generated_voxels"] == 1
    first = load_voxel_tile(tmp_path / "same" / "voxel_r.0.0_0000.npz")
    second = load_voxel_tile(tmp_path / "twin" / "voxel_r.0.0_0000.npz")
    for key in ("kinds", "labels", "marked"):
        assert np.array_equal(first[key], second[key]), key
    assert json.loads((tmp_path / "same" / "manifest.json").read_text()) == json.loads(
        (tmp_path / "twin" / "manifest.json").read_text()
    )


RULE_NAMES = {
    "air": BlockState("minecraft:air"),
    "stone": BlockState("minecraft:stone"),
    "water": BlockState("minecraft:water"),
    "lava": BlockState("minecraft:lava"),
    "bedrock": BlockState("minecraft:bedrock"),
    "sandstone": BlockState("minecraft:sandstone"),
    "cobblestone": BlockState("minecraft:cobblestone"),
    "mossy_cobblestone": BlockState("minecraft:mossy_cobblestone"),
    "spawner": BlockState("minecraft:spawner"),
    "chest": BlockState("minecraft:chest", {"facing": "north"}),
    "planks": BlockState("minecraft:oak_planks"),
    "glass": BlockState("minecraft:glass"),
}
# Widened by the margin (1, 3, 1): x 10..14, y 1..10, z 12..15, all inside chunk (0, 0).
RULE_STRUCTURES = piece_index((11, 4, 13, 13, 7, 14))


def rule_worlds(tmp_path, monkeypatch):
    """Region r.0.0 with terrain that is no natural noise, a piece box, a dungeon, and a few changes.

    Every block of `blocks` is written at its world (x, y, z), with Y 0..31, into both worlds, and the
    entries of `changes` give the clean and the target block of one voxel.
    """
    palette = BlockPalette()
    ids = {name: palette.get_or_add(state) for name, state in RULE_NAMES.items()}
    palette_path = tmp_path / "palette.json"
    palette.save(palette_path)
    blocks = {
        (1, 0, 2): "bedrock",            # outside every box
        (12, 5, 13): "bedrock",          # inside the box
        (10, 1, 12): "sandstone",        # inside the widened box through the margin alone, in X, Y, and Z
        (9, 1, 12): "sandstone",         # one block beyond it in X
        (10, 0, 12): "sandstone",        # ... in Y
        (10, 1, 11): "sandstone",        # ... in Z
        (14, 10, 15): "sandstone",       # the opposite corner of the widened box
        (15, 10, 15): "sandstone",       # one beyond in X
        (14, 11, 15): "sandstone",       # one beyond in Y
        (12, 6, 14): "stone",            # natural noise inside the box
        (20, 20, 40): "spawner",         # a dungeon: reach x 15..25, z 35..45, y 18..25
        (18, 19, 40): "cobblestone",     # its floor
        (25, 25, 45): "mossy_cobblestone",  # the far corner of its reach
        (19, 20, 41): "chest",
        (26, 20, 40): "cobblestone",     # 6 columns off
        (20, 26, 40): "cobblestone",     # 6 above the spawner
        (20, 17, 40): "cobblestone",     # 3 below it
        (21, 20, 40): "planks",          # beside the spawner, but no dungeon material
        (50, 20, 50): "cobblestone",     # far from any spawner and box
    }
    changes = {
        (5, 10, 5): ("planks", "water"),   # water on a significant change
        (6, 10, 5): ("glass", "lava"),     # lava on one
        (7, 10, 5): ("planks", "air"),     # taken away
        (8, 10, 5): ("air", "planks"),     # placed
        (11, 5, 14): ("air", "glass"),     # placed inside the piece box
    }
    clean, target = {}, {}
    for world, entries in ((clean, {**blocks, **{key: pair[0] for key, pair in changes.items()}}),
                           (target, {**blocks, **{key: pair[1] for key, pair in changes.items()}})):
        for (x, y, z), name in entries.items():
            sections = world.setdefault((x // 16, z // 16), {})
            array = sections.setdefault(y // 16, np.full((16, 16, 16), ids["air"], dtype=np.int32))
            array[x % 16, y % 16, z % 16] = ids[name]
    worlds = {}
    for name in ("target_world", "clean_world"):
        (tmp_path / name / "region").mkdir(parents=True)
        (tmp_path / name / "region" / "r.0.0.mca").write_bytes(b"")
        worlds[name] = tmp_path / name

    def fake_load_region_sections(path, _palette):
        chunks = clean if "clean_world" in str(path) else target
        return {key: {y: array.copy() for y, array in sections.items()} for key, sections in chunks.items()}

    monkeypatch.setattr("mcwiz_data.detection.voxel_tiles.load_region_sections", fake_load_region_sections)
    marks_dir = tmp_path / "marks"
    write_proposals(marks_dir / "r.0.0.jsonl", [("m", (0, 10, 0), np.ones((4, 1, 3), dtype=bool))])
    return worlds, marks_dir, palette_path, build_kind_vocabulary([palette_path])


def labels_at(tile, points):
    """Label of each world voxel of the tile at the world origin, whose core starts at index 8."""
    return {point: int(tile["labels"][point[0] + 8, point[1] + 8, point[2] + 8]) for point in points}


def test_generated_needs_a_piece_box_or_a_spawner_room_and_fluids_are_no_player_blocks(tmp_path, monkeypatch):
    worlds, marks_dir, palette_path, vocab = rule_worlds(tmp_path, monkeypatch)

    result = build_voxel_tiles(
        worlds["target_world"], worlds["clean_world"], marks_dir, tmp_path / "tiles", palette_path, vocab,
        structures=RULE_STRUCTURES,
    )

    tile = load_voxel_tile(tmp_path / "tiles" / "voxel_r.0.0_0000.npz")
    assert labels_at(tile, [
        (10, 1, 12), (14, 10, 15), (12, 5, 13),                  # terrain inside the widened box
        (20, 20, 40), (18, 19, 40), (25, 25, 45), (19, 20, 41),  # the dungeon
    ]) == dict.fromkeys([(10, 1, 12), (14, 10, 15), (12, 5, 13), (20, 20, 40), (18, 19, 40), (25, 25, 45), (19, 20, 41)], 1)
    assert labels_at(tile, [
        (1, 0, 2), (9, 1, 12), (10, 0, 12), (10, 1, 11), (15, 10, 15), (14, 11, 15), (12, 6, 14),
        (26, 20, 40), (20, 26, 40), (20, 17, 40), (21, 20, 40), (50, 20, 50),
        (5, 10, 5), (6, 10, 5), (7, 10, 5),
    ]) == dict.fromkeys([
        (1, 0, 2), (9, 1, 12), (10, 0, 12), (10, 1, 11), (15, 10, 15), (14, 11, 15), (12, 6, 14),
        (26, 20, 40), (20, 26, 40), (20, 17, 40), (21, 20, 40), (50, 20, 50),
        (5, 10, 5), (6, 10, 5), (7, 10, 5),
    ], 0)
    # A player's block wins over the piece box it stands in.
    assert labels_at(tile, [(8, 10, 5), (11, 5, 14)]) == {(8, 10, 5): 2, (11, 5, 14): 2}
    assert int((tile["labels"] == 1).sum()) == 7 and int((tile["labels"] == 2).sum()) == 2
    # Only the air counts as taken away; the fluids on the other two changes are not counted.
    assert (result["generated_voxels"], result["player_voxels"], result["removed_voxels"]) == (7, 2, 1)
    assert json.loads((tmp_path / "tiles" / "config.json").read_text())["label_rules"] == LABEL_RULES

    # Without a structure index only the dungeon is generated.
    bare = build_voxel_tiles(
        worlds["target_world"], worlds["clean_world"], marks_dir, tmp_path / "bare", palette_path, vocab,
    )
    tile = load_voxel_tile(tmp_path / "bare" / "voxel_r.0.0_0000.npz")
    assert labels_at(tile, [(10, 1, 12), (12, 5, 13), (18, 19, 40), (11, 5, 14)]) == {
        (10, 1, 12): 0, (12, 5, 13): 0, (18, 19, 40): 1, (11, 5, 14): 2,
    }
    assert (bare["generated_voxels"], bare["player_voxels"]) == (4, 2)

    # With the same world twice the boxes and the dungeon work as before, and the glass placed in
    # the box is the box's.
    same = build_voxel_tiles(
        worlds["target_world"], worlds["target_world"], marks_dir, tmp_path / "same", palette_path, vocab,
        structures=RULE_STRUCTURES,
    )
    tile = load_voxel_tile(tmp_path / "same" / "voxel_r.0.0_0000.npz")
    assert labels_at(tile, [(10, 1, 12), (18, 19, 40), (11, 5, 14), (8, 10, 5), (1, 0, 2)]) == {
        (10, 1, 12): 1, (18, 19, 40): 1, (11, 5, 14): 1, (8, 10, 5): 0, (1, 0, 2): 0,
    }
    assert (same["generated_voxels"], same["player_voxels"]) == (8, 0)


def test_instances_hold_the_diff_proposal_ids_cut_to_the_region(tmp_path, monkeypatch):
    worlds, marks_dir, palette_path, vocab = make_worlds(tmp_path, monkeypatch)
    proposals_dir = tmp_path / "proposals"
    # A non-cubic mask with isolated voxels at asymmetric places, so a swap of X and Z moves every one.
    shaped = np.zeros((3, 5, 7), dtype=bool)
    for x, y, z in ((0, 0, 0), (2, 1, 6), (1, 4, 3), (2, 4, 0)):
        shaped[x, y, z] = True
    border = np.zeros((4, 2, 1), dtype=bool)
    border[0, 0, 0] = border[1, 0, 0] = True                   # x -2 and -1: outside the region
    border[2, 1, 0] = border[3, 1, 0] = True                   # x 0 and 1, one block higher
    write_proposals(proposals_dir / "r.0.0.jsonl", [
        ("landscape", (30, 30, 30), np.ones((2, 2, 2), dtype=bool), "landscape"),   # id 1, left out
        ("shaped", (20, 10, 30), shaped),                                          # id 2
        ("later", (20, 10, 30), np.ones((1, 1, 1), dtype=bool)),                   # id 3, over a voxel of id 2
        ("border", (-2, 12, 5), border),                                           # id 4
        ("above", (3, 65, 4), np.ones((1, 1, 1), dtype=bool)),                     # id 5, in the upper margin
    ])
    # A proposal of the neighbouring region that reaches into this one is not read.
    write_proposals(proposals_dir / "r.-1.0.jsonl", [("neighbour", (-5, 10, 10), np.ones((10, 1, 1), dtype=bool))])

    result = build_voxel_tiles(
        worlds["target_world"], worlds["clean_world"], marks_dir, tmp_path / "with", palette_path, vocab,
        structures=TINY_STRUCTURES, proposals_dir=proposals_dir,
    )
    plain = build_voxel_tiles(
        worlds["target_world"], worlds["clean_world"], marks_dir, tmp_path / "plain", palette_path, vocab,
        structures=TINY_STRUCTURES,
    )

    manifest = json.loads((tmp_path / "with" / "manifest.json").read_text())
    tile = load_voxel_tile(tmp_path / "with" / manifest[0]["file"])
    assert set(tile) == {"kinds", "labels", "marked", "instances"}
    instances = tile["instances"]
    assert instances.shape == (80, 80, 80) and instances.dtype == np.uint16
    # World (x, y, z) is index (x + 8, y + 8, z + 8).
    assert instances[28, 18, 38] == 3                                          # the later entry wins
    assert instances[30, 19, 44] == instances[29, 22, 41] == instances[30, 22, 38] == 2
    assert instances[44, 19, 30] == instances[41, 22, 29] == 0                 # where X and Z swapped would put them
    assert instances[8, 21, 13] == instances[9, 21, 13] == 4                   # the part inside the region
    assert instances[8, 20, 13] == instances[9, 20, 13] == 0                   # the part outside was cut, not shifted
    assert not instances[:8].any()
    assert instances[11, 73, 12] == 5
    assert not instances[38:40, 38:40, 38:40].any()                            # the landscape proposal
    assert not instances[8:13, 18, 18].any()                                   # the neighbour's proposal
    assert np.unique(instances).tolist() == [0, 2, 3, 4, 5] and int(np.count_nonzero(instances)) == 7
    assert (manifest[0]["instance_voxels"], manifest[0]["instances"]) == (6, 3)
    assert all((entry["instance_voxels"], entry["instances"]) == (0, 0) for entry in manifest[1:])

    # Everything else is what a build without proposals writes.
    plain_manifest = json.loads((tmp_path / "plain" / "manifest.json").read_text())
    assert [{k: v for k, v in entry.items() if k not in ("instance_voxels", "instances")} for entry in manifest] == plain_manifest
    for entry in plain_manifest:
        before = load_voxel_tile(tmp_path / "plain" / entry["file"])
        after = load_voxel_tile(tmp_path / "with" / entry["file"])
        assert set(before) == {"kinds", "labels", "marked"} and "instance_voxels" not in entry
        for key in before:
            assert np.array_equal(before[key], after[key]), key

    config = json.loads((tmp_path / "with" / "config.json").read_text())
    assert config["proposals_dir"] == str(proposals_dir) and config["instance_ids"] == INSTANCE_IDS
    assert config["instance_voxels"] == result["instance_voxels"] == 6
    assert config["skipped_landscape_proposals"] == 1
    assert plain["instance_voxels"] == 0


def test_a_region_without_a_proposal_file_gets_empty_instances(tmp_path, monkeypatch):
    worlds, marks_dir, palette_path, vocab = make_worlds(tmp_path, monkeypatch)
    (tmp_path / "no_proposals").mkdir()

    build_voxel_tiles(
        worlds["target_world"], worlds["target_world"], marks_dir, tmp_path / "same", palette_path, vocab,
        proposals_dir=tmp_path / "no_proposals",
    )

    manifest = json.loads((tmp_path / "same" / "manifest.json").read_text())
    assert len(manifest) == 3
    for entry in manifest:
        tile = load_voxel_tile(tmp_path / "same" / entry["file"])
        assert tile["instances"].shape == (80, 80, 80) and not tile["instances"].any()
        assert (entry["instance_voxels"], entry["instances"]) == (0, 0)


def test_ambiguous_stable_swaps_near_player_get_ignore_label_only(tmp_path, monkeypatch):
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "dirt", "stone", "andesite", "oak_planks",
    )}
    palette_path = tmp_path / "palette.json"
    palette.save(palette_path)
    vocab = build_kind_vocabulary([palette_path])

    clean_sec = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    clean_sec[:, :4, :] = ids["dirt"]
    target_sec = clean_sec.copy()
    # A player's plank at (5, 4, 5), with a stone floor swap right beside it (distance 1 & 2)
    # and another stone swap far away (distance 8) that must stay LABEL_NATURAL.
    target_sec[5, 4, 5] = ids["oak_planks"]
    target_sec[5, 3, 5] = ids["stone"]      # distance 1 from player
    target_sec[6, 3, 5] = ids["andesite"]   # distance 2 from player
    target_sec[13, 3, 5] = ids["stone"]     # distance 8 from player: stays natural

    for name in ("target_world", "clean_world"):
        (tmp_path / name / "region").mkdir(parents=True)
        (tmp_path / name / "region" / "r.0.0.mca").write_bytes(b"")

    def fake_load(path, _palette):
        arr = clean_sec if "clean_world" in str(path) else target_sec
        return {(0, 0): {0: arr.copy()}}

    monkeypatch.setattr("mcwiz_data.detection.voxel_tiles.load_region_sections", fake_load)
    marks_dir = tmp_path / "marks"
    write_proposals(marks_dir / "r.0.0.jsonl", [("m", (0, 4, 0), np.ones((4, 1, 3), dtype=bool))])

    result = build_voxel_tiles(
        tmp_path / "target_world", tmp_path / "clean_world", marks_dir, tmp_path / "out", palette_path, vocab,
    )
    tile = load_voxel_tile(tmp_path / "out" / "voxel_r.0.0_0000.npz")
    assert labels_at(tile, [(5, 4, 5), (5, 3, 5), (6, 3, 5), (13, 3, 5)]) == {
        (5, 4, 5): 2,
        (5, 3, 5): LABEL_IGNORE,
        (6, 3, 5): LABEL_IGNORE,
        (13, 3, 5): 0,
    }
    assert result["player_voxels"] == 1 and result["ignored_voxels"] == 2
    assert result["natural_voxels"] == 64 ** 3 - 1 - 2


def test_build_structure_voxel_tiles_samples_and_prefixes_regions(tmp_path, monkeypatch):
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "stone", "oak_planks", "cobblestone",
    )}
    palette_path = tmp_path / "palette.json"
    palette.save(palette_path)
    vocab = build_kind_vocabulary([palette_path])

    sec = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    sec[:, :2, :] = ids["stone"]
    # 6 x 4 x 6 = 144 planks inside a mansion piece box.
    sec[2:8, 2:6, 2:8] = ids["oak_planks"]
    world_dir = tmp_path / "pregen_world"
    (world_dir / "region").mkdir(parents=True)
    (world_dir / "region" / "r.0.0.mca").write_bytes(b"")
    (world_dir / "region" / "r.1.0.mca").write_bytes(b"")

    monkeypatch.setattr(
        "mcwiz_data.detection.voxel_tiles.load_region_sections",
        lambda path, _palette: {(0, 0): {0: sec.copy()}},
    )
    structures = [
        {"region": "r.0.0", "id": "minecraft:mansion", "pieces": [{"template": "a", "bbox": [2, 2, 2, 7, 5, 7]}]},
        {"region": "r.1.0", "id": "minecraft:mansion", "pieces": [{"template": "b", "bbox": [514, 2, 2, 519, 5, 7]}]},
        {"region": "r.0.0", "id": "minecraft:mineshaft", "pieces": [{"template": "c", "bbox": [20, 2, 20, 25, 5, 25]}]},
    ]
    out_dir = tmp_path / "struct_tiles"
    result = build_structure_voxel_tiles(
        world_dir, structures, out_dir, palette_path, vocab,
        kinds=("mansion",), exclude_regions=("r.1.0",), region_prefix="pregen_", min_generated_voxels=32,
    )

    assert result["tiles"] == 1
    assert result["player_voxels"] == 0
    assert result["generated_voxels"] == 144
    assert result["tiles_by_structure_kind"] == {"mansion": 1}
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert len(manifest) == 1
    assert manifest[0]["region"] == "pregen_r.0.0.mca"
    assert manifest[0]["file"] == "voxel_pregen_r.0.0_0000.npz"
    assert manifest[0]["structure_kinds"] == ["mansion"]
    assert manifest[0]["tags"] == ["structure_clean"]
    tile = load_voxel_tile(out_dir / manifest[0]["file"])
    assert int((tile["labels"] == 1).sum()) == 144 and not (tile["labels"] == 2).any()
    assert not tile["marked"].any()


def test_ruined_portal_apron_marks_netherrack_and_magma_as_generated(tmp_path, monkeypatch):
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "stone", "obsidian", "netherrack", "magma_block", "oak_planks",
    )}
    palette_path = tmp_path / "palette.json"
    palette.save(palette_path)
    vocab = build_kind_vocabulary([palette_path])

    sec = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    sec[:, :3, :] = ids["stone"]
    sec[5, 3, 5] = ids["obsidian"]         # inside ruined_portal bb [4, 3, 4, 6, 7, 6]
    sec[11, 2, 5] = ids["netherrack"]      # d=5 outside bb -> generated (apron)
    sec[11, 2, 6] = ids["magma_block"]     # d=5 outside bb -> generated (apron)
    sec[11, 3, 5] = ids["oak_planks"]      # d=5 outside bb, NOT apron material -> stays natural
    sec[11, 3, 6] = ids["obsidian"]        # d=5 outside bb, NOT apron material -> stays natural

    world_dir = tmp_path / "world"
    (world_dir / "region").mkdir(parents=True)
    (world_dir / "region" / "r.0.0.mca").write_bytes(b"")
    monkeypatch.setattr(
        "mcwiz_data.detection.voxel_tiles.load_region_sections",
        lambda path, _palette: {(0, 0): {0: sec.copy()}},
    )
    structures = [
        {"region": "r.0.0", "id": "minecraft:ruined_portal", "pieces": [{"template": "p", "bbox": [4, 3, 4, 6, 7, 6]}]},
    ]
    out_dir = tmp_path / "portal_tiles"
    build_structure_voxel_tiles(
        world_dir, structures, out_dir, palette_path, vocab,
        kinds=("ruined_portal",), min_generated_voxels=1,
    )
    tile = load_voxel_tile(out_dir / "voxel_r.0.0_0000.npz")
    assert labels_at(tile, [(5, 3, 5), (11, 2, 5), (11, 2, 6), (11, 3, 5), (11, 3, 6), (11, 1, 5)]) == {
        (5, 3, 5): 1,
        (11, 2, 5): 1,
        (11, 2, 6): 1,
        (11, 3, 5): 0,
        (11, 3, 6): 0,
        (11, 1, 5): 0,
    }


def test_village_surface_blocks_and_stripped_nbt_clean_fallback(tmp_path, monkeypatch):
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "stone", "grass_block", "dirt_path", "farmland", "oak_planks", "glass", "tuff_bricks",
    )}
    palette_path = tmp_path / "palette.json"
    palette.save(palette_path)
    vocab = build_kind_vocabulary([palette_path])

    clean_sec = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    clean_sec[:, :4, :] = ids["stone"]
    clean_sec[:, 4, :] = ids["grass_block"]
    # Village piece [2, 4, 2, 6, 7, 6]: house plank + dirt_path + farmland.
    clean_sec[3, 5, 3] = ids["oak_planks"]
    clean_sec[4, 4, 3] = ids["dirt_path"]
    clean_sec[5, 4, 3] = ids["farmland"]
    # Clean-only mismatched trial chamber piece [10, 1, 10, 12, 3, 12] absent in target.
    clean_sec[11, 2, 11] = ids["tuff_bricks"]

    target_sec = clean_sec.copy()
    target_sec[11, 2, 11] = ids["stone"]             # clean-only ghost: stone in target
    target_sec[3, 6, 3] = ids["glass"]               # player added glass on village house
    target_sec[13, 4, 13] = ids["dirt_path"]         # player laid dirt_path outside village (>12 away? here test in next chunk)

    # Put player dirt_path in chunk (2, 0) at x=34 (> EXOTIC_CONTEXT_RADIUS=12 from clean dirt_path at x=4).
    clean_far = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    clean_far[:, :4, :] = ids["stone"]
    clean_far[:, 4, :] = ids["grass_block"]
    target_far = clean_far.copy()
    target_far[2, 4, 3] = ids["dirt_path"]           # world (34, 4, 3): player dirt_path

    for name in ("target_world", "clean_world"):
        (tmp_path / name / "region").mkdir(parents=True)
        (tmp_path / name / "region" / "r.0.0.mca").write_bytes(b"")

    def fake_load(path, _palette):
        if "clean_world" in str(path):
            return {(0, 0): {0: clean_sec.copy()}, (2, 0): {0: clean_far.copy()}}
        return {(0, 0): {0: target_sec.copy()}, (2, 0): {0: target_far.copy()}}

    monkeypatch.setattr("mcwiz_data.detection.voxel_tiles.load_region_sections", fake_load)
    marks_dir = tmp_path / "marks"
    write_proposals(marks_dir / "r.0.0.jsonl", [("m", (0, 4, 0), np.ones((4, 1, 3), dtype=bool))])

    clean_structs = [
        {"region": "r.0.0", "id": "minecraft:village_plains", "pieces": [{"template": "v", "bbox": [2, 4, 2, 6, 7, 6]}]},
        {"region": "r.0.0", "id": "minecraft:trial_chambers", "pieces": [{"template": "t", "bbox": [10, 1, 10, 12, 3, 12]}]},
    ]
    # Simulate stripped target NBT (`structures=[]`) with `clean_structures` provided!
    build_voxel_tiles(
        tmp_path / "target_world", tmp_path / "clean_world", marks_dir, tmp_path / "out",
        palette_path, vocab, structures=[], clean_structures=clean_structs,
    )
    tile = load_voxel_tile(tmp_path / "out" / "voxel_r.0.0_0000.npz")
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert labels_at(tile, [
        (3, 5, 3),   # village oak_planks -> generated via clean fallback
        (4, 4, 3),   # village dirt_path -> generated
        (5, 4, 3),   # village farmland -> generated
        (3, 6, 3),   # player glass on village -> player wins
        (34, 4, 3),  # player dirt_path far from clean -> player
        (11, 2, 11), # clean-only trial chamber ghost (stone in target) -> stays natural!
    ]) == {
        (3, 5, 3): 1,
        (4, 4, 3): 1,
        (5, 4, 3): 1,
        (3, 6, 3): 2,
        (34, 4, 3): 2,
        (11, 2, 11): 0,
    }
    assert manifest[0]["structure_kinds"] == ["village"]
