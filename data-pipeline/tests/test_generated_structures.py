from __future__ import annotations

import json
import struct
import zlib
from io import BytesIO

import nbtlib
import numpy as np
import pytest
from nbtlib import Compound, Int, IntArray, List, String

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_scanner import assemble_tile
from mcwiz_data.detection.diff_proposals import DiffProposal
from mcwiz_data.detection.generated_structures import (
    filter_generated_structures,
    filter_region_entries,
    forest_columns,
    is_natural_noise,
    is_placed_foliage,
    is_stable_terrain,
    material_kind,
    mine_hard_negatives,
    mine_quiet_columns,
    pieces_by_region,
    quiet_columns,
    read_structure_starts,
    significant_changes,
    structure_exchanges,
    structure_kind,
)
from mcwiz_data.detection.proposal_bev_pairs import decode_mask_bits_fast, iter_proposal_entries
from mcwiz_data.io.unified import BlockState


HEIGHT = 128   # two 64-block windows starting at Y 0
Y_MIN = 0


def proposal(proposal_id, origin, mask):
    return DiffProposal(
        id=proposal_id, parent_id=None, origin=origin, shape=mask.shape, mask=mask,
        stats={"component_layer": "object"}, category_hint="unknown_modified",
    ).to_json()


def world_mask(entry):
    """Set of world voxels of a proposal record."""
    origin, dims = entry["origin"], entry["dimensions"]
    mask = decode_mask_bits_fast(entry["mask_bits_base64"], (dims["width"], dims["height"], dims["length"]))
    return {
        (origin["x"] + int(x), origin["y"] + int(y), origin["z"] + int(z))
        for x, y, z in np.argwhere(mask)
    }


def empty_world():
    significant = np.zeros((512, HEIGHT, 512), dtype=bool)
    structure_blocks = np.zeros((512, HEIGHT, 512), dtype=bool)
    return significant, structure_blocks


def run(entries, pieces, significant, structure_blocks, region=(0, 0), **kwargs):
    return filter_region_entries(
        entries, region, pieces, significant, structure_blocks, y_min=Y_MIN, window_height=64, **kwargs,
    )


@pytest.mark.parametrize("name", [
    "air", "cave_air", "water", "grass_block", "dirt", "dirt_path", "short_grass", "oak_leaves",
    "wheat", "potatoes", "poppy", "copper_ore", "deepslate_redstone_ore", "stone", "granite",
    "moss_carpet", "cave_vines_plant", "big_dripleaf", "brain_coral_wall_fan", "minecraft:snow[layers=2]",
    "mushroom_stem", "sweet_berry_bush",
])
def test_natural_blocks_are_noise(name):
    assert is_natural_noise(name)


@pytest.mark.parametrize("name", [
    "wood_planks", "wood_log", "cobblestone", "mossy_cobblestone", "mossy_stone_bricks", "torch",
    "chest", "bamboo_planks", "potted_fern", "flower_pot", "glass_pane", "hay_block", "bedrock",
    "obsidian", "white_bed", "oak_door", "stone_bricks", "smooth_stone",
])
def test_building_blocks_are_not_noise(name):
    assert not is_natural_noise(name)


def test_significant_changes_tell_noise_from_dug_or_placed_blocks():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "water", "stone", "andesite", "copper_ore", "sand", "gravel", "short_grass", "oak_planks", "torch",
    )}
    cases = [
        # clean, target, significant
        ("stone", "andesite", False),        # ore and rock blobs differ between two generations
        ("stone", "copper_ore", False),
        ("air", "short_grass", False),       # plants grow
        ("gravel", "water", False),          # gravel falls
        ("water", "sand", False),            # sand falls too, so sand walls in a river stay invisible
        ("water", "air", False),
        ("stone", "air", True),              # stone does not vanish: dug out
        ("water", "stone", True),            # nor appear: placed
        ("copper_ore", "air", True),
        ("air", "torch", True),
        ("oak_planks", "air", True),
        ("oak_planks", "stone", True),
        ("stone", "stone", False),
    ]
    clean = np.array([ids[c] for c, _, _ in cases], dtype=np.int32).reshape(-1, 1, 1)
    target = np.array([ids[t] for _, t, _ in cases], dtype=np.int32).reshape(-1, 1, 1)

    result = significant_changes(target, clean, palette)

    assert result.ravel().tolist() == [expected for _, _, expected in cases]
    assert is_stable_terrain("deepslate_iron_ore") and not is_stable_terrain("sand")


def test_material_kind_ignores_state_and_wood():
    assert material_kind("minecraft:spruce_trapdoor[half=top]") == material_kind("dark_oak_trapdoor") == "wood_trapdoor"
    assert material_kind("stripped_birch_log[axis=y]") == material_kind("wood_log") == "wood_log"
    assert material_kind("pale_oak_fence") == "wood_fence" and material_kind("oak_door") == "wood_door"
    assert material_kind("mossy_stone_bricks") == "mossy_stone_bricks" and material_kind("chest[facing=north]") == "chest"


def wreck_worlds():
    """A wreck whose hull came out differently in the two worlds, in one chunk section at Y 0..15."""
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "water", "sand", "oak_planks", "oak_stairs", "spruce_trapdoor", "dark_oak_trapdoor", "chest",
        "gold_block", "torch", "glass",
    )}
    clean = np.full((16, 16, 16), ids["water"], dtype=np.int32)
    clean[:, 0, :] = ids["sand"]
    target = clean.copy()
    # The same hull in both worlds, and blocks of every kind on each side, at places left alone.
    for world in (clean, target):
        world[4:9, 5, 4] = ids["oak_planks"]
        world[4, 5, 5] = ids["oak_stairs"]
        world[5, 5, 5] = ids["chest"]
    clean[6, 5, 5] = ids["dark_oak_trapdoor"]
    target[6, 5, 5] = ids["dark_oak_trapdoor"]
    return palette, ids, clean, target


def wreck_result(palette, clean, target, pieces, y_start=0):
    air = palette.get_or_add(BlockState("minecraft:air"))
    target_chunks, clean_chunks = {(0, 0): {0: target}}, {(0, 0): {0: clean}}
    exchanges = structure_exchanges(pieces, (0, 0), target_chunks, clean_chunks, palette, air)
    shape = (32, 16, 32)
    return significant_changes(
        assemble_tile(target_chunks, 0, y_start, 0, shape, air_id=air),
        assemble_tile(clean_chunks, 0, y_start, 0, shape, air_id=air),
        palette, None, exchanges, y_start,
    )


WRECK = [("shipwreck", [3, 4, 3, 10, 8, 8])]


def test_a_wreck_that_came_out_differently_is_no_change_a_player_made():
    palette, ids, clean, target = wreck_worlds()
    cases = {
        # place: (clean, target, significant)
        (5, 6, 6): ("water", "oak_planks", False),             # the hull reaches here in the target world only
        (6, 6, 6): ("oak_planks", "water", False),             # ...and here in the clean world only
        (7, 6, 6): ("oak_planks", "oak_stairs", False),        # another shape of the same hull
        (8, 6, 6): ("water", "spruce_trapdoor", False),        # a trapdoor of another wood than the clean one
        (5, 7, 6): ("chest", "water", False),                  # the chest stands elsewhere
        (6, 7, 6): ("water", "torch", True),                   # no wreck holds a torch: a player's
        (7, 7, 6): ("oak_planks", "glass", True),
        (8, 7, 6): ("gold_block", "water", True),              # taken: the target wreck holds no gold at all
        (9, 11, 6): ("water", "oak_planks", False),            # 3 above the recorded box, which can be off by that
        (9, 13, 6): ("water", "oak_planks", True),             # 5 above it
        (13, 6, 6): ("water", "oak_planks", True),             # beside the box
    }
    for (x, y, z), (clean_name, target_name, _) in cases.items():
        clean[x, y, z], target[x, y, z] = ids[clean_name], ids[target_name]

    with_rule = wreck_result(palette, clean, target, WRECK)
    without_rule = wreck_result(palette, clean, target, [])
    as_a_village = wreck_result(palette, clean, target, [("village", WRECK[0][1])])

    for place, (_, _, expected) in cases.items():
        assert bool(with_rule[place]) is expected, place
        assert without_rule[place] and as_a_village[place], place
    assert with_rule.sum() == sum(expected for _, _, expected in cases.values())


def test_structure_exchanges_list_the_kinds_of_both_worlds_over_the_whole_box():
    palette, ids, clean, target = wreck_worlds()
    air = palette.get_or_add(BlockState("minecraft:air"))
    target[5, 6, 6] = ids["torch"]
    fence = palette.get_or_add(BlockState("minecraft:oak_fence"))
    upper_clean = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    upper_target = upper_clean.copy()
    upper_clean[5, 1, 5] = fence           # the mast, in the next section up, stands at another place
    upper_target[6, 2, 5] = fence
    target_chunks = {(0, 0): {0: target, 1: upper_target}}
    clean_chunks = {(0, 0): {0: clean, 1: upper_clean}}
    pieces = [("shipwreck", [3, 4, 3, 10, 20, 8]), ("village", [3, 4, 3, 10, 8, 8]), ("ocean_ruin", [20, 4, 20, 22, 6, 22])]

    exchanges = structure_exchanges(pieces, (0, 0), target_chunks, clean_chunks, palette, air)

    # The village is not on the list of kinds, and the ruin's box holds no structure block in either world.
    assert len(exchanges) == 1
    box, target_kinds, clean_kinds = exchanges[0]
    assert box == (2, 1, 2, 12, 24, 10)
    assert clean_kinds == {"wood_planks", "wood_stairs", "chest", "wood_trapdoor", "wood_fence"}
    assert target_kinds == clean_kinds | {"torch"}
    # Judged one 16-block layer at a time, the mast is still an exchange: the kinds come from the whole box.
    upper = significant_changes(
        assemble_tile(target_chunks, 0, 16, 0, (32, 16, 32), air_id=air),
        assemble_tile(clean_chunks, 0, 16, 0, (32, 16, 32), air_id=air),
        palette, None, exchanges, 16,
    )
    assert not upper.any()
    assert significant_changes(
        assemble_tile(target_chunks, 0, 16, 0, (32, 16, 32), air_id=air),
        assemble_tile(clean_chunks, 0, 16, 0, (32, 16, 32), air_id=air),
        palette,
    ).sum() == 2


def test_what_lava_turns_into_is_noise_where_lava_stood_or_flowed_to_water():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "water", "lava", "obsidian", "cobblestone", "stone",
    )}
    clean = np.full((24, 12, 24), ids["air"], dtype=np.int32)
    clean[2:5, 1, 2:5] = ids["lava"]      # a lava pool with water beside it
    clean[6, 1, 3] = ids["water"]
    clean[20, 8, 3] = ids["lava"]         # lava with no water anywhere near
    target = clean.copy()
    cases = {
        (3, 1, 3): ("obsidian", False),       # the lava itself cooled
        (5, 1, 3): ("cobblestone", False),    # it flowed one block and met the water
        (5, 0, 3): ("stone", False),          # and fell onto water one block down
        (5, 6, 3): ("cobblestone", True),     # five blocks above the pool: lava does not climb
        (12, 1, 12): ("cobblestone", True),   # eight columns away: out of its reach
        (21, 8, 3): ("cobblestone", True),    # beside lava, but no water to cool it
        (20, 8, 3): ("obsidian", False),      # in place of the lava itself no water is asked for
    }
    for position, (name, _) in cases.items():
        target[position] = ids[name]

    result = significant_changes(target, clean, palette)

    assert {position: bool(result[position]) for position in cases} == {
        position: expected for position, (_, expected) in cases.items()
    }
    # The other way round is the same exchange: the clean world may be the one whose lava ran.
    assert not significant_changes(clean, target, palette)[3, 1, 3]
    assert not significant_changes(clean, target, palette)[5, 1, 3]


def marker_result(palette, clean, target, pieces=(), y_start=0):
    air = palette.get_or_add(BlockState("minecraft:air"))
    target_chunks, clean_chunks = {(0, 0): {0: target}}, {(0, 0): {0: clean}}
    exchanges = structure_exchanges(pieces, (0, 0), target_chunks, clean_chunks, palette, air)
    shape = (32, 16, 32)
    return exchanges, significant_changes(
        assemble_tile(target_chunks, 0, y_start, 0, shape, air_id=air),
        assemble_tile(clean_chunks, 0, y_start, 0, shape, air_id=air),
        palette, None, exchanges, y_start,
    )


def test_a_geode_that_came_out_differently_is_no_change_a_player_made():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "stone", "budding_amethyst", "amethyst_block", "calcite", "smooth_basalt", "oak_planks", "oak_fence",
        "rail", "torch", "tuff_bricks",
    )}
    clean = np.full((16, 16, 16), ids["stone"], dtype=np.int32)
    target = clean.copy()
    # Only the target world has the geode: shell, hollow, and a bud nobody could have placed.
    target[4:9, 4:9, 4:9] = ids["smooth_basalt"]
    target[5:8, 5:8, 5:8] = ids["calcite"]
    target[6, 6, 6] = ids["air"]
    target[6, 5, 6] = ids["budding_amethyst"]
    target[7, 6, 6] = ids["amethyst_block"]
    # A mineshaft corridor of both worlds runs through it and is cut at other blocks in each.
    for world in (clean, target):
        world[2, 6, 2:14] = ids["oak_planks"]
        world[3, 6, 2] = ids["oak_fence"]
        world[2, 5, 2] = ids["rail"]
    clean[4:6, 6, 6] = ids["oak_planks"]      # planks the target geode replaced with its shell
    target[9, 6, 6] = ids["oak_planks"]       # and planks the clean world lacks, inside the piece box
    target[6, 9, 6] = ids["torch"]            # a player's torch on top of the geode
    target[6, 6, 10] = ids["tuff_bricks"]     # and a block that neither a geode nor this mineshaft is made of
    corridor = [("mineshaft", [2, 5, 2, 10, 7, 13])]

    exchanges, result = marker_result(palette, clean, target, corridor)

    lo, hi = exchanges.geode
    assert (lo[6, 6], hi[6, 6]) == (5, 5) and lo[6 + 8, 6] == 5 and lo[6 + 9, 6] > hi[6 + 9, 6]
    # The corridor is an exchange box on its own account too, as every mineshaft piece is.
    assert len(exchanges.geode_exchanges) == 1 and len(exchanges) == 1
    assert result.sum() == 2 and result[6, 9, 6] and result[6, 6, 10]
    # Without the bud nothing says geode, so the amethyst block counts as placed. Inside the
    # corridor's exchange box, the hollow, planks, and natural-noise shell blocks are cleared.
    target[6, 5, 6] = ids["calcite"]
    _, plain = marker_result(palette, clean, target, corridor)
    assert plain.sum() == 3 and plain[7, 6, 6] and plain[6, 9, 6] and plain[6, 6, 10]
    # And without the corridor's box or any budding amethyst, the 5x5x5 smooth_basalt/calcite
    # vault replacing stone (125 voxels) plus the three outside changes (torch, tuff_bricks,
    # extra planks) all count as a player's build.
    _, bare = marker_result(palette, clean, target)
    assert bare.sum() == 128 and bare[6, 6, 6] and bare[9, 6, 6] and bare[4, 6, 6] and bare[5, 6, 6]
    # Far above the bud the geode says nothing: the height counts, not only the column.
    target[6, 5, 6] = ids["budding_amethyst"]
    tall_clean = {(0, 0): {0: clean, 2: np.full((16, 16, 16), ids["air"], dtype=np.int32)}}
    built = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    built[6, 4, 6] = ids["amethyst_block"]    # Y 36, thirty blocks over the bud
    air = ids["air"]
    high = structure_exchanges([], (0, 0), {(0, 0): {0: target, 2: built}}, tall_clean, palette, air)
    above = significant_changes(
        assemble_tile({(0, 0): {2: built}}, 0, 32, 0, (32, 16, 32), air_id=air),
        assemble_tile(tall_clean, 0, 32, 0, (32, 16, 32), air_id=air), palette, None, high, 32,
    )
    assert above[6, 4, 6]


def test_a_dungeon_that_only_one_world_has_is_no_change_a_player_made():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "stone", "diorite", "spawner", "cobblestone", "mossy_cobblestone", "chest", "torch", "hopper",
        "cave_air",
    )}
    clean = np.full((16, 16, 16), ids["stone"], dtype=np.int32)
    clean[3:10, 4, 3:10] = ids["diorite"]
    target = clean.copy()
    target[3:10, 4, 3:10] = ids["mossy_cobblestone"]       # floor
    target[3:10, 5:9, 3:10] = ids["cobblestone"]           # walls, then the room dug out of them
    target[4:9, 5:9, 4:9] = ids["cave_air"]
    target[6, 5, 6] = ids["spawner"]
    target[4, 5, 4] = ids["chest"]
    target[7, 5, 6] = ids["torch"]                         # a player lit the room
    target[6, 6, 6] = ids["hopper"]                        # and began a farm on the spawner
    target[14, 5, 14] = ids["cobblestone"]                 # cobblestone out of the room's reach

    exchanges, result = marker_result(palette, clean, target)

    lo, hi = exchanges.spawner
    assert (lo[6, 6], hi[6, 6]) == (5, 5) and lo[6 + 5, 6] == 5 and lo[6 + 6, 6] > hi[6 + 6, 6]
    assert result.sum() == 3 and result[7, 5, 6] and result[6, 6, 6] and result[14, 5, 14]
    # Take the spawner away and the same room is somebody's cobblestone house.
    target[6, 5, 6] = ids["cave_air"]
    _, plain = marker_result(palette, clean, target)
    assert plain[3, 6, 3] and plain[4, 5, 4] and plain.sum() > 100


def test_a_mineshaft_that_came_out_differently_is_no_change_a_player_made():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "deepslate", "oak_planks", "oak_fence", "rail", "chain", "wall_torch", "cave_air", "cobblestone", "chest",
    )}
    clean = np.full((16, 16, 16), ids["deepslate"], dtype=np.int32)
    target = clean.copy()
    # The clean world carved the first corridor and hung it with everything a corridor has.
    clean[2:5, 5:8, 2:14] = ids["cave_air"]
    clean[3, 5, 2:14] = ids["rail"]
    clean[2, 7, 4] = ids["oak_planks"]
    clean[2, 5, 4] = ids["oak_fence"]
    clean[4, 6, 4] = ids["wall_torch"]
    clean[3, 7, 8] = ids["chain"]
    # The target world left that one as rock and carved the second, of the same materials.
    target[8:11, 5:8, 2:14] = ids["cave_air"]
    target[9, 5, 2:14] = ids["rail"]
    target[8, 7, 6] = ids["oak_planks"]
    target[10, 6, 6] = ids["wall_torch"]
    target[9, 7, 9] = ids["chain"]
    target[9, 6, 3] = ids["chest"]                      # somebody left a chest in the corridor
    target[9, 6, 12] = ids["cobblestone"]               # and a block of cobblestone
    target[14, 6, 14] = ids["oak_planks"]               # planks outside every piece box
    pieces = [("mineshaft", [2, 5, 2, 4, 7, 13]), ("mineshaft", [8, 5, 2, 10, 7, 13])]

    exchanges, result = marker_result(palette, clean, target, pieces)

    assert len(exchanges) == 2 and exchanges[0][1] == exchanges[1][2] == frozenset(
        {"wood_planks", "wood_fence", "rail", "chain", "wall_torch"}
    )
    assert {tuple(int(v) for v in voxel) for voxel in np.argwhere(result)} == {(9, 6, 3), (9, 6, 12), (14, 6, 14)}
    # Without the pieces every plank, rail, and dug-out block of the two corridors is a change.
    _, plain = marker_result(palette, clean, target)
    assert plain.sum() > 200


def test_sculk_patches_of_an_ancient_city_are_noise():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "sculk", "deepslate_bricks", "cracked_deepslate_tiles", "stone_bricks", "oak_planks",
    )}
    cases = [
        # clean, target, significant
        ("deepslate_bricks", "sculk", False),          # the patch landed here in the target world only
        ("sculk", "cracked_deepslate_tiles", False),   # ...and here in the clean world only
        ("sculk", "stone_bricks", True),               # no ancient city block: somebody built on the sculk
        ("sculk", "oak_planks", True),
        ("deepslate_bricks", "air", True),             # a city block that is gone was taken
        ("sculk", "air", True),
    ]
    clean = np.array([ids[c] for c, _, _ in cases], dtype=np.int32).reshape(-1, 1, 1)
    target = np.array([ids[t] for _, t, _ in cases], dtype=np.int32).reshape(-1, 1, 1)

    assert significant_changes(target, clean, palette).ravel().tolist() == [expected for _, _, expected in cases]


def test_pools_are_noise_only_where_the_clean_world_has_a_lush_cave():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "water", "stone", "deepslate", "moss_block", "clay", "cave_vines", "oak_planks",
    )}
    clean = np.full((64, 8, 8), ids["stone"], dtype=np.int32)
    clean[0:3, 4, 4] = ids["cave_vines"]               # the clean world has a lush cave at x 0..2
    target = clean.copy()
    target[5, 3, 4] = ids["water"]                     # pool in place of stone, 3 blocks from the cave
    clean[7, 3, 4] = ids["moss_block"]
    target[7, 3, 4] = ids["water"]                     # pool in place of moss
    clean[9, 3, 4] = ids["water"]
    target[9, 3, 4] = ids["clay"]                      # the clean world has the pool, the target has clay
    target[6, 3, 4] = ids["air"]                       # stone dug out next to the pool stays a real change
    target[8, 3, 4] = ids["oak_planks"]                # and so does a plank
    target[40, 3, 4] = ids["water"]                    # the same exchange far from any lush cave: a dug pond
    clean[50, 3, 4] = ids["water"]
    target[50, 3, 4] = ids["stone"]                    # a filled pond
    # Moss a player placed does not make the surroundings a lush cave.
    target[45:48, 4, 4] = ids["moss_block"]
    target[46, 3, 4] = ids["water"]

    result = significant_changes(target, clean, palette)

    assert {tuple(int(v) for v in voxel) for voxel in np.argwhere(result)} == {
        (6, 3, 4), (8, 3, 4), (40, 3, 4), (50, 3, 4), (45, 4, 4), (46, 4, 4), (47, 4, 4), (46, 3, 4),
    }


def test_trunks_are_noise_only_where_the_clean_world_has_a_forest():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "dirt", "oak_log", "jungle_log", "oak_leaves", "vine", "oak_planks", "stripped_oak_log",
    )}
    clean = np.full((64, 12, 8), ids["air"], dtype=np.int32)
    clean[:, 0, :] = ids["dirt"]
    clean[2, 5, 4] = ids["oak_leaves"]                  # the clean world has a tree at x 2
    clean[2, 1:5, 4] = ids["oak_log"]
    target = clean.copy()
    target[2, 1:5, 4] = ids["air"]                      # that tree stands elsewhere in the target world
    target[2, 5, 4] = ids["air"]
    target[6, 1:5, 4] = ids["jungle_log"]               # ...four columns on, and as another kind
    target[6, 5, 4] = ids["oak_leaves"]
    clean[9, 1, 4] = ids["oak_log"]
    target[9, 1, 4] = ids["jungle_log"]                 # a trunk of another kind in the same place
    clean[8, 1, 4] = ids["oak_log"]
    target[8, 1, 4] = ids["vine"]
    target[5, 1, 4] = ids["oak_planks"]                 # a plank among the trees stays a real change
    clean[4, 1, 4] = ids["oak_log"]
    target[4, 1, 4] = ids["stripped_oak_log"]           # and so does a trunk somebody stripped
    target[40, 1:4, 4] = ids["oak_log"]                 # logs far from any tree of the clean world: a build
    # Leaves of the target world do not make the surroundings a forest: this trunk is a build.
    # Its leaves grew, as their state says, and stay noise.
    target[50, 4, 4] = ids["oak_leaves"]
    target[50, 1:4, 4] = ids["oak_log"]

    result = significant_changes(target, clean, palette)

    assert {tuple(int(v) for v in voxel) for voxel in np.argwhere(result)} == {
        (5, 1, 4), (4, 1, 4), (40, 1, 4), (40, 2, 4), (40, 3, 4), (50, 1, 4), (50, 2, 4), (50, 3, 4),
    }


def test_leaves_set_by_hand_and_mushroom_blocks_far_from_a_huge_mushroom_are_a_players():
    palette = BlockPalette()
    names = (
        "air", "dirt", "oak_log", "mushroom_stem", "red_mushroom_block", "water",
        "oak_leaves[distance=2,persistent=false]", "oak_leaves[distance=7,persistent=true]",
        "flowering_azalea_leaves[distance=7,persistent=true]",
    )
    ids = {name: palette.get_or_add(BlockState.from_string(f"minecraft:{name}")) for name in names}
    grown, placed, hedge = ids[names[6]], ids[names[7]], ids[names[8]]
    clean = np.full((96, 12, 8), ids["air"], dtype=np.int32)
    clean[:, 0, :] = ids["dirt"]
    clean[2, 1:4, 4] = ids["oak_log"]                   # a tree of the clean world at x 2
    clean[2, 4, 4] = grown
    clean[30, 1:4, 4] = ids["mushroom_stem"]            # a huge mushroom of the clean world at x 30
    clean[30, 4, 4] = ids["red_mushroom_block"]
    clean[70, 4, 4] = placed                            # leaves of a structure template, in both worlds
    target = clean.copy()
    target[7, 2, 4] = grown                             # leaves that grew: noise, beside a tree
    target[50, 2, 4] = grown                            # ...and far from every tree as well
    target[4, 2, 4] = placed                            # leaves set by hand right under the tree: a player's
    target[20, 1:3, 2:6] = hedge                        # a hedge
    target[2, 4, 4] = placed                            # a grown leaf replaced by a set one
    target[34, 2, 4] = ids["red_mushroom_block"]        # a cap four columns from the mushroom: grown
    target[48, 5, 1:7] = ids["mushroom_stem"]           # a floor of stem far from any mushroom: a player's
    clean[80, 3, 4] = placed                            # set leaves that are gone are no block of the player's
    target[80, 3, 4] = ids["air"]

    result = significant_changes(target, clean, palette)

    expected = np.zeros(result.shape, dtype=bool)
    expected[4, 2, 4] = expected[2, 4, 4] = True
    expected[20, 1:3, 2:6] = True
    expected[48, 5, 1:7] = True
    assert np.array_equal(result, expected)
    assert is_placed_foliage("minecraft:oak_leaves[distance=7,persistent=true]")
    assert not is_placed_foliage("minecraft:oak_leaves[distance=7,persistent=false]")
    assert not is_placed_foliage("minecraft:oak_planks")


def test_dripstone_beside_the_clean_worlds_dripstone_is_noise():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "stone", "dripstone_block", "pointed_dripstone",
    )}
    clean = np.full((48, 12, 8), ids["stone"], dtype=np.int32)
    clean[:, 4:8, :] = ids["air"]                       # a cave
    clean[4, 4, 4] = ids["dripstone_block"]             # with a dripstone cluster at x 4
    clean[4, 5, 4] = ids["pointed_dripstone"]
    target = clean.copy()
    target[4, 4:6, 4] = ids["air"]                      # which the target world has three blocks on
    target[7, 4, 4] = ids["dripstone_block"]
    target[7, 5, 4] = ids["pointed_dripstone"]
    target[9, 3, 4] = ids["dripstone_block"]            # and partly in place of stone
    target[40, 4:7, 4] = ids["dripstone_block"]         # a pillar far from any dripstone: placed

    result = significant_changes(target, clean, palette)

    assert {tuple(int(v) for v in voxel) for voxel in np.argwhere(result)} == {(40, 4, 4), (40, 5, 4), (40, 6, 4)}


def test_coral_and_gradient_blocks_outside_clean_habitat_are_a_players():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "water", "stone", "dead_brain_coral_block", "brain_coral_block",
        "gravel", "sand", "snow", "snow_block", "packed_ice",
    )}
    clean = np.full((64, 12, 8), ids["air"], dtype=np.int32)
    clean[:, 0, :] = ids["stone"]
    # Clean habitats at low x: a reef at x 2, gravel at x 2, snow layer at x 2.
    clean[2, 1, 4] = ids["brain_coral_block"]
    clean[2, 2, 4] = ids["gravel"]
    clean[2, 3, 4] = ids["snow"]
    clean[40, 1, 4] = ids["water"]

    target = clean.copy()
    # Inside clean habitats: live coral, gravel, snow stay natural noise.
    target[8, 2, 4] = ids["brain_coral_block"]          # live coral within CORAL_CONTEXT_RADIUS (16)
    target[6, 2, 4] = ids["gravel"]                     # within GRADIENT_CONTEXT_RADIUS (8)
    target[6, 3, 4] = ids["snow_block"]                 # within EXOTIC_CONTEXT_RADIUS (12) of clean snow
    # Placed into water (not air): gravel stays noise (could be natural shore/lakebed).
    target[40, 1, 4] = ids["gravel"]
    # Far from clean habitat: player's statue / gradient roof / path.
    target[45, 4, 4] = ids["dead_brain_coral_block"]
    target[46, 4, 4] = ids["gravel"]
    target[47, 4, 4] = ids["sand"]
    target[48, 4, 4] = ids["snow_block"]
    target[49, 4, 4] = ids["packed_ice"]

    result = significant_changes(target, clean, palette)

    assert {tuple(int(v) for v in voxel) for voxel in np.argwhere(result)} == {
        (45, 4, 4), (46, 4, 4), (47, 4, 4), (48, 4, 4), (49, 4, 4),
    }


def test_rules6_underground_coral_mushroom_exotic_swaps_excavated_walls_and_logs():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "stone", "diorite", "deepslate", "grass_block", "oak_log", "oak_leaves",
        "dead_horn_coral_block", "mushroom_stem", "clay", "calcite", "moss_block",
        "dirt_path", "farmland", "packed_ice", "polished_diorite", "cave_vines",
    )}
    # Solid underground rock with a surface forest on top (y=11) and a lush cave on the left (x=2).
    clean = np.full((64, 12, 16), ids["stone"], dtype=np.int32)
    clean[:, 10, :] = ids["grass_block"]
    clean[:, 11, :] = ids["air"]
    clean[40, 11, 8] = ids["oak_leaves"]              # surface forest directly above x=40 underground!
    clean[2, 3, 8] = ids["cave_vines"]                # lush cave at x=2
    target = clean.copy()

    # 1) Underground dead coral and mushroom stem replacing solid stone (not air): MUST be player!
    target[35, 3, 8] = ids["dead_horn_coral_block"]
    target[36, 3, 8] = ids["mushroom_stem"]

    # 2) Exotic terrain replacing solid terrain far from clean habitat: MUST be player!
    target[37, 3, 8] = ids["clay"]
    target[38, 3, 8] = ids["calcite"]
    target[39, 3, 8] = ids["packed_ice"]
    target[39, 10, 8] = ids["dirt_path"]
    target[38, 10, 8] = ids["farmland"]
    target[37, 10, 8] = ids["moss_block"]
    # Inside lush cave habitat (x=4, distance 2 <= 12 from cave_vines at x=2): moss & clay stay noise.
    target[4, 3, 8] = ids["moss_block"]
    target[5, 3, 8] = ids["clay"]

    # 3) Underground log replacing solid stone directly underneath the surface forest at x=40: MUST be player!
    target[40, 3, 8] = ids["oak_log"]

    # 4) Excavated cavern at x=45..52, y=2..6, z=5..11 with a 1-block diorite wall (opp_dug),
    # a deepslate turret (dug>=2 near polished_diorite), and a random untouched diorite pocket at x=20.
    target[45:52, 2:6, 5:11] = ids["air"]
    target[48, 2:5, 8] = ids["diorite"]               # 1-block wall with dug air on both +X and -X (and +Z/-Z)
    target[45, 2, 7] = ids["polished_diorite"]        # confirmed player block
    target[45, 3, 7] = ids["deepslate"]               # corner/edge: dug air at +X and +Y, near polished_diorite
    target[20, 3, 8] = ids["diorite"]                 # untouched underground pocket (no dug air): MUST stay noise!

    forest = np.zeros((64, 16), dtype=bool)
    forest[32:49, :] = True                           # surface forest covers x=32..48
    result = significant_changes(target, clean, palette, forest=forest)

    # All player-built underground features are detected:
    for coord in [
        (35, 3, 8), (36, 3, 8), (37, 3, 8), (38, 3, 8), (39, 3, 8),
        (39, 10, 8), (38, 10, 8), (37, 10, 8), (40, 3, 8),
        (48, 2, 8), (48, 3, 8), (48, 4, 8), (45, 2, 7), (45, 3, 7),
    ]:
        assert result[coord], f"expected significant at {coord}"
    # Lush-cave moss/clay and untouched underground diorite pocket stay noise:
    for coord in [(4, 3, 8), (5, 3, 8), (20, 3, 8)]:
        assert not result[coord], f"expected noise at {coord}"


def test_rules6_amethyst_crystals_carved_same_material_walls_dripstone_and_forest_y():
    from mcwiz_data.detection.generated_structures import forest_ranges

    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "stone", "gravel", "diorite", "polished_diorite", "calcite", "dripstone_block",
        "dead_horn_coral_block", "amethyst_cluster", "small_amethyst_bud",
        "oak_log", "oak_leaves",
    )}
    # Clean rock with a diorite vein at x=48, a gravel pocket at x=49, and dripstone at x=20.
    clean = np.full((64, 16, 16), ids["stone"], dtype=np.int32)
    clean[48, 2:5, 8] = ids["diorite"]
    clean[49, 2:6, 8] = ids["gravel"]
    clean[20, 3:5, 8] = ids["dripstone_block"]
    clean[30, 3, 8] = ids["air"]                      # natural cave air far below a high mountain forest
    target = clean.copy()

    # 1) Player replaces clean dripstone with dead coral and calcite: dripped must NOT suppress them!
    target[20, 3, 8] = ids["dead_horn_coral_block"]
    target[20, 4, 8] = ids["calcite"]

    # 2) Player decorates with amethyst crystals far from any geode: MUST be player!
    target[25, 3, 8] = ids["amethyst_cluster"]
    target[25, 4, 8] = ids["small_amethyst_bud"]

    # 3) Excavated cavern where a diorite castle wall overlaps the clean diorite vein (target == clean == diorite!)
    # AND a clean gravel pocket (gravel -> diorite floor with cleared gravel above/below!).
    target[45:52, 2:6, 5:11] = ids["air"]
    target[48, 2, 8] = ids["polished_diorite"]        # base of pillar (changed)
    target[48, 3, 8] = ids["diorite"]                 # UNCHANGED (target == clean), opp_dug + above polished_diorite!
    target[48, 4, 8] = ids["diorite"]                 # UNCHANGED (target == clean), opp_dug + 2 blocks from polished_diorite!
    target[49, 3, 8] = ids["diorite"]                 # clean=gravel -> target=diorite with cleared gravel above & below!

    # 4) Mountain forest high up at Y=120..127 (section 7) must NOT suppress a log placed in cave air at Y=3!
    target[30, 3, 8] = ids["oak_log"]
    high_leaves = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    high_leaves[14, 8:12, 8] = ids["oak_leaves"]      # chunk (1, 0), local x=14 -> world x=30, Y=120..123
    f_ranges = forest_ranges({(1, 0): {7: high_leaves}}, palette)

    result = significant_changes(target, clean, palette, forest=f_ranges, y_start=0)

    for coord in [
        (20, 3, 8), (20, 4, 8), (25, 3, 8), (25, 4, 8),
        (48, 2, 8), (48, 3, 8), (48, 4, 8), (49, 3, 8), (30, 3, 8),
    ]:
        assert result[coord], f"expected significant at {coord}"
    # Untouched natural stone wall of the cavern (dug_nbrs==1, pl_nbrs==0) must NOT be promoted:
    assert not result[44, 3, 8]
    assert not result[52, 3, 8]


def test_mismatched_trial_chamber_layout_uses_clean_materials_while_keeping_player_additions():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in (
        "air", "deepslate", "tuff_bricks", "waxed_copper_block", "light_gray_stained_glass",
    )}
    # Clean world has a trial chamber corridor at x=2..5; target generated it at x=9..12 instead.
    clean = np.full((16, 16, 16), ids["deepslate"], dtype=np.int32)
    clean[2:6, 4:8, 2:10] = ids["tuff_bricks"]
    clean[3:5, 5:7, 3:9] = ids["air"]
    clean[3, 4, 4] = ids["waxed_copper_block"]

    target = np.full((16, 16, 16), ids["deepslate"], dtype=np.int32)
    target[9:13, 4:8, 2:10] = ids["tuff_bricks"]
    target[10:12, 5:7, 3:9] = ids["air"]
    target[10, 4, 4] = ids["waxed_copper_block"]
    # A player built a glass farm inside the target trial chamber: MUST stay significant!
    target[10, 5, 5] = ids["light_gray_stained_glass"]

    t_pieces = [("trial_chambers", [9, 4, 2, 12, 7, 9])]
    c_pieces = [("trial_chambers", [2, 4, 2, 5, 7, 9])]
    air = ids["air"]
    exch = structure_exchanges(
        t_pieces, (0, 0), {(0, 0): {0: target}}, {(0, 0): {0: clean}}, palette, air,
        clean_pieces=c_pieces,
    )
    res = significant_changes(
        assemble_tile({(0, 0): {0: target}}, 0, 0, 0, (16, 16, 16), air_id=air),
        assemble_tile({(0, 0): {0: clean}}, 0, 0, 0, (16, 16, 16), air_id=air),
        palette, None, exch, 0,
    )
    assert {tuple(int(v) for v in voxel) for voxel in np.argwhere(res)} == {(10, 5, 5)}

    # When both worlds agree on the exact same piece boxes, player-placed tuff_bricks is NOT suppressed!
    matching_target = clean.copy()
    matching_target[4, 5, 5] = ids["tuff_bricks"]
    exch_match = structure_exchanges(
        c_pieces, (0, 0), {(0, 0): {0: matching_target}}, {(0, 0): {0: clean}}, palette, air,
        clean_pieces=c_pieces,
    )
    res_match = significant_changes(
        assemble_tile({(0, 0): {0: matching_target}}, 0, 0, 0, (16, 16, 16), air_id=air),
        assemble_tile({(0, 0): {0: clean}}, 0, 0, 0, (16, 16, 16), air_id=air),
        palette, None, exch_match, 0,
    )
    assert res_match[4, 5, 5]


def test_a_trunk_at_the_top_of_a_window_is_judged_by_the_crown_in_the_window_above():
    palette = BlockPalette()
    ids = {name: palette.get_or_add(BlockState(f"minecraft:{name}")) for name in ("air", "dirt", "oak_log", "oak_leaves")}
    # One chunk, sections 0 and 1: ground up to Y 14, a tree with its foot at Y 15 and its crown from Y 16.
    lower = np.full((16, 16, 16), ids["dirt"], dtype=np.int32)
    lower[:, 15, :] = ids["air"]
    upper = np.full((16, 16, 16), ids["air"], dtype=np.int32)
    clean_lower, clean_upper = lower.copy(), upper.copy()
    clean_lower[4, 15, 4] = ids["oak_log"]
    clean_upper[4, 0:3, 4] = ids["oak_log"]
    clean_upper[3:6, 3, 3:6] = ids["oak_leaves"]
    target_lower = lower.copy()
    target_lower[9, 15, 9] = ids["oak_log"]              # the same tree, five columns on
    clean_chunks = {(0, 0): {0: clean_lower, 1: clean_upper}}

    forest = forest_columns(clean_chunks, palette, ids["air"], [0, 16], 16)

    assert forest.shape == (512, 512)
    assert forest[4, 4] and forest[13, 13] and not forest[14, 14] and not forest[300, 300]
    # Seen by itself the lower window holds no leaves, so both trunk feet look like somebody's doing.
    alone = significant_changes(target_lower, clean_lower, palette)
    assert {tuple(int(v) for v in voxel) for voxel in np.argwhere(alone)} == {(4, 15, 4), (9, 15, 9)}
    assert not significant_changes(target_lower, clean_lower, palette, forest[:16, :16]).any()


def test_quiet_columns_keep_a_margin_around_changes_and_along_the_region_border():
    significant = np.zeros((2, 40, 40), dtype=bool)
    significant[0, 20, 20] = True

    quiet = quiet_columns(significant, protect_radius=3)

    assert not quiet[0, 17:24, 17:24].any()             # the change and three columns around it
    assert quiet[0, 16, 20] and quiet[0, 24, 20] and quiet[0, 20, 16] and quiet[0, 24, 24]
    assert quiet[1, 20, 20]                             # another Y window is judged by itself
    assert not quiet[:, :3, :].any() and not quiet[:, -3:, :].any()
    assert not quiet[:, :, :3].any() and not quiet[:, :, -3:].any()
    assert quiet[1, 3, 3]
    assert (quiet_columns(significant, protect_radius=0) == ~significant).all()


def test_mining_takes_the_untouched_columns_of_a_blob_and_leaves_the_edit_alone():
    significant, _ = empty_world()
    significant[110, 20, 110] = True                     # a tunnel through the lush cave
    cave = np.ones((30, 10, 30), dtype=bool)             # world x 100..129, y 10..19, z 100..129
    entries = [proposal("cave", (100, 10, 100), cave)]
    columns = np.stack([significant[:, :64].any(axis=1), significant[:, 64:].any(axis=1)])

    mined, stats = mine_quiet_columns(entries, (0, 0), columns, protect_radius=3, y_min=Y_MIN)

    assert [entry["id"] for entry in mined] == ["cave-quiet"]
    assert mined[0]["tags"] == ["no_change_columns"]
    protected = {(x, y, z) for x in range(107, 114) for y in range(10, 20) for z in range(107, 114)}
    assert world_mask(mined[0]) == world_mask(entries[0]) - protected
    assert stats["column_windows"] == 900 and stats["significant_column_windows"] == 1
    assert stats["quiet_column_windows"] == 900 - 49 and stats["proposals_mined"] == 1


def test_mining_judges_each_window_and_keeps_a_non_cubic_mask_in_place():
    significant, _ = empty_world()
    significant[50, 70, 60] = True                       # an edit in the upper window only
    mask = np.zeros((3, 5, 7), dtype=bool)               # world x 49..51, y 62..66, z 58..64
    for coord in [(0, 0, 0), (2, 4, 6), (1, 3, 2), (0, 4, 1), (2, 0, 5)]:
        mask[coord] = True
    entries = [proposal("odd", (49, 62, 58), mask)]
    columns = np.stack([significant[:, :64].any(axis=1), significant[:, 64:].any(axis=1)])

    mined, stats = mine_quiet_columns(entries, (0, 0), columns, protect_radius=3, y_min=Y_MIN, min_columns=1)

    # Below Y 64 nothing was edited, so both voxels there are taken. Above, only the one four
    # columns away from the edit is.
    assert world_mask(mined[0]) == {(49, 62, 58), (51, 62, 63), (51, 66, 64)}
    assert stats["quiet_column_windows"] == 3

    nothing, stats = mine_quiet_columns(entries, (0, 0), columns, protect_radius=3, y_min=Y_MIN, min_columns=8)
    assert nothing == [] and stats["dropped_small_column_windows"] == 3


def test_structure_kind_merges_variants():
    assert structure_kind("minecraft:village_plains") == "village"
    assert structure_kind("minecraft:ruined_portal_ocean") == "ruined_portal"
    assert structure_kind("minecraft:trial_chambers") == "trial_chambers"


def test_untouched_piece_is_removed_and_everything_else_stays():
    significant, structure_blocks = empty_world()
    # A generated house at x 100..106, y 70..75, z 200..204, and a player house next to it.
    house = [100, 70, 200, 106, 75, 204]
    structure_blocks[100:107, 70:76, 200:205] = True
    significant[120:125, 70:74, 200:205] = True            # the player house differs from the clean world

    blob = np.zeros((30, 12, 9), dtype=bool)               # world x 98..127, y 64..75, z 198..206
    blob[:, 0, :] = True                                   # ground under the whole blob
    blob[2:9, 6:12, 2:7] = True                            # the generated house
    blob[22:27, 6:10, 2:7] = True                          # the player house
    entries = [proposal("blob", (98, 64, 198), blob)]

    kept, removed, stats = run(entries, [("village", house)], significant, structure_blocks)

    before = world_mask(entries[0])
    after = world_mask(kept[0])
    gone = world_mask(removed[0])
    assert after | gone == before and not (after & gone)
    # Exactly the columns of the generated house are gone, with the ground under them.
    assert {(x, z) for x, _, z in gone} == {(x, z) for x in range(100, 107) for z in range(200, 205)}
    assert all((x, y, z) in gone for x in (100, 106) for z in (200, 204) for y in (64, 70, 75))
    # The player house and the rim of the blob are untouched.
    assert all((x, 72, z) in after for x in range(120, 125) for z in range(200, 205))
    assert kept[0]["id"] == "blob" and removed[0]["id"] == "blob-generated"
    assert removed[0]["tags"] == ["generated_structure"]
    assert stats["by_kind"]["village"] == {"intact_pieces": 1, "modified_pieces": 0, "removed_columns": 35}
    assert stats["removed_columns"] == 35
    assert kept[0]["included_blocks"] == len(after)


def test_modified_piece_is_kept_whole():
    significant, structure_blocks = empty_world()
    house = [100, 70, 200, 106, 75, 204]
    structure_blocks[100:107, 70:76, 200:205] = True
    significant[100:103, 70:76, 200] = True                # 18 changed blocks, far over the tolerance
    mask = np.ones((7, 12, 5), dtype=bool)
    entries = [proposal("house", (100, 64, 200), mask)]

    kept, removed, stats = run(entries, [("village", house)], significant, structure_blocks)

    assert kept == entries and removed == []
    assert stats["by_kind"]["village"]["modified_pieces"] == 1


def test_piece_with_a_few_changed_blocks_still_counts_as_generated():
    significant, structure_blocks = empty_world()
    house = [100, 70, 200, 106, 75, 204]
    structure_blocks[100:107, 70:76, 200:205] = True       # 210 generated blocks, so 4 may differ
    significant[100, 70:74, 200] = True                    # 4 changed blocks in one column
    mask = np.ones((7, 12, 5), dtype=bool)
    entries = [proposal("house", (100, 64, 200), mask)]

    kept, removed, stats = run(entries, [("village", house)], significant, structure_blocks)

    assert stats["by_kind"]["village"]["intact_pieces"] == 1
    # The column that holds the change is never removed, even inside a piece judged as generated.
    assert {(x, z) for x, _, z in world_mask(kept[0])} == {(100, 200)}
    assert len({(x, z) for x, _, z in world_mask(removed[0])}) == 34
    assert stats["kept_small_remainders"] == 1


def test_change_above_the_piece_protects_the_column_in_that_window():
    significant, structure_blocks = empty_world()
    corridor = [100, 10, 200, 104, 12, 204]                # a mineshaft piece in window 0..63
    structure_blocks[100:105, 10:13, 200:205] = True
    significant[102, 40, 202] = True                       # something built above it, same window
    significant[103, 70, 203] = True                       # and something in the window above
    mask = np.ones((5, 128, 5), dtype=bool)                # predicted in both windows
    entries = [proposal("shaft", (100, 0, 200), mask)]

    kept, removed, _ = run(entries, [("mineshaft", corridor)], significant, structure_blocks, min_columns=1)

    after = world_mask(kept[0])
    gone = world_mask(removed[0])
    # Window 64..127 is outside the piece and stays everywhere.
    assert all((x, y, z) in after for x in range(100, 105) for z in range(200, 205) for y in (64, 127))
    # In window 0..63 only the column with the change stays.
    assert {(x, z) for x, y, z in after if y < 64} == {(102, 202)}
    assert {(x, z) for x, y, z in gone} == {(x, z) for x in range(100, 105) for z in range(200, 205)} - {(102, 202)}
    assert all(y < 64 for _, y, _ in gone)


def test_small_remainder_without_any_change_goes_with_the_structure():
    significant, structure_blocks = empty_world()
    house = [100, 70, 200, 106, 75, 204]
    structure_blocks[100:107, 70:76, 200:205] = True
    mask = np.ones((9, 12, 5), dtype=bool)                 # the house plus a rim of 10 columns
    entries = [proposal("blob", (99, 64, 200), mask)]

    kept, removed, stats = run(entries, [("village", house)], significant, structure_blocks)

    assert kept == []
    assert world_mask(removed[0]) == world_mask(entries[0])
    assert stats["proposals_removed"] == 1


def test_non_cubic_mask_keeps_its_place_after_trimming():
    significant, structure_blocks = empty_world()
    piece = [50, 64, 60, 50, 70, 60]                       # a single column
    mask = np.zeros((3, 5, 7), dtype=bool)                 # world x 49..51, y 64..68, z 58..64
    for coord in [(0, 0, 0), (2, 4, 6), (1, 3, 2), (0, 4, 1), (2, 0, 5)]:
        mask[coord] = True
    entries = [proposal("odd", (49, 64, 58), mask)]

    kept, removed, _ = run(entries, [("igloo", piece)], significant, structure_blocks, min_columns=1)

    assert world_mask(removed[0]) == {(50, 67, 60)}
    assert world_mask(kept[0]) == world_mask(entries[0]) - {(50, 67, 60)}


def test_drop_unchanged_removes_blobs_nobody_touched():
    significant, structure_blocks = empty_world()
    significant[300:303, 20, 300] = True                   # a real edit under the second blob
    geode = np.ones((6, 10, 6), dtype=bool)                # nothing a player did here
    base = np.ones((8, 10, 8), dtype=bool)
    entries = [proposal("geode", (100, 10, 100), geode), proposal("base", (298, 15, 298), base)]
    changed_columns = np.zeros((2, 512, 512), dtype=bool)
    changed_columns[0, 100:102, 100:106] = True            # ore blobs differ under 12 columns of the geode

    kept, removed, stats = run(
        entries, [], significant, structure_blocks, drop_unchanged=True, changed_columns=changed_columns,
    )

    # The blob with an edit stays whole, also its columns that did not change.
    assert kept == [entries[1]]
    assert [entry["id"] for entry in removed] == ["geode-unchanged"]
    assert removed[0]["tags"] == ["no_change"]
    assert world_mask(removed[0]) == world_mask(entries[0])
    assert removed[0]["stats"]["structure_filter"] == {
        "reason": "no_significant_change", "columns": 36, "column_windows": 36, "changed_column_windows": 12,
    }
    assert stats["proposals_unchanged"] == 1 and stats["unchanged_columns"] == 36
    assert stats["proposals_removed"] == 0 and stats["proposals_changed"] == 0


def test_without_the_flag_unchanged_blobs_stay():
    significant, structure_blocks = empty_world()
    entries = [proposal("geode", (100, 10, 100), np.ones((6, 10, 6), dtype=bool))]

    kept, removed, stats = run(entries, [], significant, structure_blocks)

    assert kept == entries and removed == []
    assert stats["proposals_unchanged"] == 0


def test_a_change_counts_anywhere_in_the_window_but_not_in_the_next_one():
    mask = np.ones((6, 10, 6), dtype=bool)                 # occupies y 10..19, so only window 0..63
    entries = [proposal("blob", (100, 10, 100), mask)]

    significant, structure_blocks = empty_world()
    significant[102, 50, 102] = True                       # above the mask, same window: a block was taken away
    kept, removed, _ = run(entries, [], significant, structure_blocks, drop_unchanged=True)
    assert kept == entries and removed == []

    significant, structure_blocks = empty_world()
    significant[102, 70, 102] = True                       # same column, but in window 64..127
    kept, removed, _ = run(entries, [], significant, structure_blocks, drop_unchanged=True)
    assert kept == [] and removed[0]["id"] == "blob-unchanged"


def test_unchanged_rest_of_a_trimmed_proposal_goes_too():
    significant, structure_blocks = empty_world()
    house = [100, 70, 200, 106, 75, 204]
    structure_blocks[100:107, 70:76, 200:205] = True
    blob = np.ones((17, 12, 5), dtype=bool)                # the house plus 50 columns beside it
    entries = [proposal("blob", (100, 64, 200), blob)]

    kept, removed, stats = run(entries, [("village", house)], significant, structure_blocks)
    assert len({(x, z) for x, _, z in world_mask(kept[0])}) == 50
    assert [entry["id"] for entry in removed] == ["blob-generated"]

    kept, removed, stats = run(entries, [("village", house)], significant, structure_blocks, drop_unchanged=True)
    assert kept == []
    assert [entry["id"] for entry in removed] == ["blob-generated", "blob-unchanged"]
    assert world_mask(removed[0]) | world_mask(removed[1]) == world_mask(entries[0])
    assert not world_mask(removed[0]) & world_mask(removed[1])
    assert stats["removed_columns"] == 35 and stats["unchanged_columns"] == 50
    assert stats["proposals_unchanged"] == 1 and stats["proposals_removed"] == 0


def test_mask_reaching_outside_the_region_is_not_dropped_as_unchanged():
    significant, structure_blocks = empty_world()
    entries = [proposal("edge", (506, 10, 100), np.ones((10, 4, 4), dtype=bool))]   # x 506..515, region ends at 511

    kept, removed, _ = run(entries, [], significant, structure_blocks, drop_unchanged=True)

    assert kept == entries and removed == []


def test_piece_boxes_are_listed_under_every_region_they_reach():
    structures = [{"region": "r.0.0", "id": "minecraft:village_plains", "pieces": [
        {"template": "a", "bbox": [500, 70, 10, 520, 75, 20]},
        {"template": "b", "bbox": [10, 70, -5, 20, 75, 5]},
    ]}]

    by_region = pieces_by_region(structures)

    assert set(by_region) == {(0, 0), (1, 0), (0, -1)}
    assert by_region[(1, 0)] == [("village", [500, 70, 10, 520, 75, 20])]


def write_region(path, chunks):
    """Minimal Anvil region file holding the given `{chunk index: nbt compound}`."""
    header = bytearray(8192)
    body = bytearray()
    sector = 2
    for index, compound in chunks.items():
        raw = BytesIO()
        nbtlib.File(compound).write(raw)
        payload = zlib.compress(raw.getvalue())
        record = struct.pack(">IB", len(payload) + 1, 2) + payload
        sectors = (len(record) + 4095) // 4096
        struct.pack_into(">I", header, 4 * index, (sector << 8) | sectors)
        body += record.ljust(sectors * 4096, b"\0")
        sector += sectors
    path.write_bytes(bytes(header) + bytes(body))


def test_read_structure_starts_from_a_region_file(tmp_path):
    with_village = Compound({
        "structures": Compound({
            "starts": Compound({
                "minecraft:village_plains": Compound({
                    "id": String("minecraft:village_plains"),
                    "Children": List[Compound]([
                        Compound({
                            "id": String("minecraft:jigsaw"),
                            "BB": IntArray([10, 70, 20, 16, 76, 26]),
                            "pool_element": Compound({
                                "location": String("minecraft:village/plains/houses/plains_small_house_1"),
                            }),
                        }),
                        Compound({"id": String("minecraft:jigsaw"), "BB": IntArray([1, 2, 3])}),
                    ]),
                }),
                "minecraft:mineshaft": Compound({"id": String("INVALID"), "Children": List[Compound]([])}),
            }),
            "References": Compound({}),
        }),
        "xPos": Int(0),
    })
    plain = Compound({"structures": Compound({"starts": Compound({})}), "xPos": Int(1)})
    region_path = tmp_path / "r.0.0.mca"
    write_region(region_path, {0: with_village, 33: plain})

    structures = read_structure_starts(region_path)

    assert structures == [{
        "region": "r.0.0",
        "id": "minecraft:village_plains",
        "pieces": [{
            "template": "minecraft:village/plains/houses/plains_small_house_1",
            "bbox": [10, 70, 20, 16, 76, 26],
        }],
    }]


def test_filter_generated_structures_end_to_end(tmp_path, monkeypatch):
    palette = BlockPalette()
    air = palette.get_or_add(BlockState("minecraft:air"))
    dirt = palette.get_or_add(BlockState("minecraft:dirt"))
    grass = palette.get_or_add(BlockState("minecraft:grass_block"))
    planks = palette.get_or_add(BlockState("minecraft:oak_planks"))
    glass = palette.get_or_add(BlockState("minecraft:glass"))
    palette_path = tmp_path / "palette.json"
    palette.save(palette_path)

    worlds = {}
    for name in ("target", "clean"):
        world = tmp_path / name
        (world / "region").mkdir(parents=True)
        for region in ("r.0.0.mca", "r.1.0.mca"):
            (world / "region" / region).write_bytes(b"")
        worlds[name] = world

    clean = np.full((16, 16, 16), air, dtype=np.int32)
    clean[:, :4, :] = dirt
    clean[2:6, 4:8, 2:6] = planks                          # generated hut A
    clean[9:13, 4:8, 9:13] = planks                        # generated hut B
    target = clean.copy()
    target[:, 3, :] = grass                                # dirt became grass everywhere: noise
    target[9:13, 4:8, 9] = glass                           # a player replaced one wall of hut B with glass

    def fake_load_region_sections(path, _palette):
        if not str(path).endswith("r.0.0.mca"):
            return {}
        return {(0, 0): {0: target if "target" in str(path) else clean}}

    monkeypatch.setattr(
        "mcwiz_data.detection.generated_structures.load_region_sections", fake_load_region_sections,
    )

    proposals_dir = tmp_path / "proposals"
    proposals_dir.mkdir()
    blob = np.zeros((16, 8, 16), dtype=bool)
    blob[:, :4, :] = True
    blob[2:6, 4:8, 2:6] = True
    blob[9:13, 4:8, 9:13] = True
    (proposals_dir / "r.0.0.jsonl").write_text(json.dumps(proposal("blob", (0, 0, 0), blob)) + "\n")
    far = proposal("far", (600, 0, 10), np.ones((4, 4, 4), dtype=bool))
    (proposals_dir / "r.1.0.jsonl").write_text(json.dumps(far) + "\n")

    structures = [{"region": "r.0.0", "id": "minecraft:village_plains", "pieces": [
        {"template": "hut_a", "bbox": [2, 4, 2, 5, 7, 5]},
        {"template": "hut_b", "bbox": [9, 4, 9, 12, 7, 12]},
    ]}]
    output_dir = tmp_path / "filtered"
    removed_dir = tmp_path / "removed"
    result = filter_generated_structures(
        proposals_dir, worlds["target"], worlds["clean"], output_dir, palette_path,
        structures=structures, removed_dir=removed_dir, y_min=0, y_max=64, min_columns=4,
    )

    assert result["regions"] == 2 and result["regions_filtered"] == 1 and result["regions_copied"] == 1
    assert result["by_kind"]["village"] == {"intact_pieces": 1, "modified_pieces": 1, "removed_columns": 16}
    kept = list(iter_proposal_entries(output_dir / "r.0.0.jsonl"))
    removed = list(iter_proposal_entries(removed_dir / "r.0.0.jsonl"))
    assert {(x, z) for x, _, z in world_mask(removed[0])} == {(x, z) for x in range(2, 6) for z in range(2, 6)}
    # Hut B was modified, so all of it stays, also the columns that did not change, and so does the ground.
    assert all((x, y, z) in world_mask(kept[0]) for x in range(9, 13) for z in range(9, 13) for y in (0, 5, 7))
    assert (0, 0, 0) in world_mask(kept[0])
    # A region without pieces under its proposals is copied byte for byte.
    assert (output_dir / "r.1.0.jsonl").read_text() == (proposals_dir / "r.1.0.jsonl").read_text()
    assert (removed_dir / "r.1.0.jsonl").read_text() == ""
    assert json.loads((output_dir / "structure_filter.json").read_text())["removed_columns"] == 16


def test_filter_generated_structures_drop_unchanged_compares_every_region(tmp_path, monkeypatch):
    palette = BlockPalette()
    air = palette.get_or_add(BlockState("minecraft:air"))
    stone = palette.get_or_add(BlockState("minecraft:stone"))
    planks = palette.get_or_add(BlockState("minecraft:oak_planks"))
    palette_path = tmp_path / "palette.json"
    palette.save(palette_path)
    worlds = {}
    for name in ("target", "clean"):
        world = tmp_path / name
        (world / "region").mkdir(parents=True)
        (world / "region" / "r.0.0.mca").write_bytes(b"")
        worlds[name] = world

    clean = np.full((16, 16, 16), stone, dtype=np.int32)
    clean[:, 8:, :] = air
    target = clean.copy()
    target[2:5, 8:11, 2:5] = planks                        # a hut somebody built

    monkeypatch.setattr(
        "mcwiz_data.detection.generated_structures.load_region_sections",
        lambda path, _palette: {(0, 0): {0: target if "target" in str(path) else clean}},
    )
    proposals_dir = tmp_path / "proposals"
    proposals_dir.mkdir()
    hut = proposal("hut", (1, 0, 1), np.ones((5, 11, 5), dtype=bool))
    rock = proposal("rock", (9, 0, 9), np.ones((5, 8, 5), dtype=bool))
    (proposals_dir / "r.0.0.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in (hut, rock)))

    result = filter_generated_structures(
        proposals_dir, worlds["target"], worlds["clean"], tmp_path / "filtered", palette_path,
        structures=[], removed_dir=tmp_path / "removed", y_min=0, y_max=64, drop_unchanged=True,
    )

    assert result["regions_filtered"] == 1 and result["proposals_unchanged"] == 1
    assert result["unchanged_columns"] == 25
    assert [entry["id"] for entry in iter_proposal_entries(tmp_path / "filtered" / "r.0.0.jsonl")] == ["hut"]
    assert [entry["id"] for entry in iter_proposal_entries(tmp_path / "removed" / "r.0.0.jsonl")] == ["rock-unchanged"]

    # Without the flag a region whose proposals touch no generated piece is not even compared.
    plain = filter_generated_structures(
        proposals_dir, worlds["target"], worlds["clean"], tmp_path / "plain", palette_path,
        structures=[], y_min=0, y_max=64,
    )
    assert plain["regions_filtered"] == 0 and plain["regions_copied"] == 1
    assert (tmp_path / "plain" / "r.0.0.jsonl").read_text() == (proposals_dir / "r.0.0.jsonl").read_text()


def test_ruined_portal_apron_suppresses_netherrack_and_magma_but_keeps_player_blocks():
    palette = BlockPalette()
    air = palette.get_or_add(BlockState("minecraft:air"))
    stone = palette.get_or_add(BlockState("minecraft:stone"))
    dirt = palette.get_or_add(BlockState("minecraft:dirt"))
    netherrack = palette.get_or_add(BlockState("minecraft:netherrack"))
    magma = palette.get_or_add(BlockState("minecraft:magma_block"))
    obsidian = palette.get_or_add(BlockState("minecraft:obsidian"))
    planks = palette.get_or_add(BlockState("minecraft:oak_planks"))

    clean_sec = np.full((16, 16, 16), air, dtype=np.int32)
    clean_sec[:, :4, :] = stone
    clean_sec[12, 3, 5] = netherrack                         # clean-only apron splatter (d=5 from bb x=5..7)
    clean_sec[12, 3, 6] = magma                              # clean-only magma splatter (d=5)
    target_sec = clean_sec.copy()
    target_sec[6, 4:7, 6] = obsidian                         # portal frame inside bb [5, 3, 5, 7, 8, 7]
    target_sec[12, 3, 5] = stone                             # target kept stone where clean spread netherrack
    target_sec[12, 3, 6] = dirt                              # target kept dirt where clean spread magma
    target_sec[12, 3, 7] = netherrack                        # target spread netherrack where clean had stone
    target_sec[12, 3, 8] = magma                             # target spread magma where clean had stone
    target_sec[12, 4, 5] = planks                            # player block on apron -> MUST stay significant
    target_sec[12, 4, 6] = obsidian                          # player obsidian outside bb -> MUST stay significant
    target_sec[12, 4, 7] = stone                             # player stone wall in air on apron -> MUST stay significant

    clean_far = np.full((16, 16, 16), air, dtype=np.int32)
    clean_far[:, :4, :] = stone
    target_far = clean_far.copy()
    target_far[4, 3, 6] = netherrack                         # x=20 (d=13 from bb x=5..7): outside apron -> player

    pieces = [("ruined_portal", [5, 3, 5, 7, 8, 7])]
    t_chunks = {(0, 0): {0: target_sec}, (1, 0): {0: target_far}}
    c_chunks = {(0, 0): {0: clean_sec}, (1, 0): {0: clean_far}}
    exchanges = structure_exchanges(pieces, (0, 0), t_chunks, c_chunks, palette, air)

    target_vol = np.full((32, 16, 16), air, dtype=np.int32)
    clean_vol = np.full((32, 16, 16), air, dtype=np.int32)
    target_vol[:16], target_vol[16:] = target_sec, target_far
    clean_vol[:16], clean_vol[16:] = clean_sec, clean_far

    sig = significant_changes(target_vol, clean_vol, palette, exchanges=exchanges, y_start=0)
    # Apron netherrack/magma <-> terrain exchanges are suppressed.
    for pt in ((12, 3, 5), (12, 3, 6), (12, 3, 7), (12, 3, 8)):
        assert not sig[pt], f"expected apron exchange suppressed at {pt}"
    # Real player placements on the apron and netherrack outside the apron stay significant.
    for pt in ((12, 4, 5), (12, 4, 6), (12, 4, 7), (20, 3, 6)):
        assert sig[pt], f"expected player placement kept at {pt}"


def test_rules7_tree_crafted_wood_target_forest_and_embedded_logs():
    from mcwiz_data.detection.generated_structures import forest_ranges, wild_forest_ranges

    palette = BlockPalette()
    states = (
        "air", "dirt", "oak_planks",
        "oak_log[axis=y]", "oak_log[axis=x]", "oak_wood[axis=y]", "crimson_hyphae[axis=y]",
        "oak_leaves[distance=2,persistent=false]", "oak_leaves[distance=7,persistent=true]",
    )
    ids = {s: palette.get_or_add(BlockState.from_string(f"minecraft:{s}")) for s in states}
    wild_leaf = ids["oak_leaves[distance=2,persistent=false]"]
    placed_leaf = ids["oak_leaves[distance=7,persistent=true]"]
    v_log = ids["oak_log[axis=y]"]
    h_log = ids["oak_log[axis=x]"]

    # Clean forest across the entire x=0..47 strip (sections 0..2).
    clean_secs = {}
    for cx in range(3):
        sec = np.full((16, 16, 16), ids["air"], dtype=np.int32)
        sec[:, 0, :] = ids["dirt"]
        sec[4, 5, 4] = wild_leaf
        sec[12, 5, 4] = wild_leaf
        clean_secs[(cx, 0)] = {0: sec}

    target_secs = {k: {0: v[0].copy()} for k, v in clean_secs.items()}
    # Chunk (0, 0): cleared forest -> NO wild leaves in target; player builds vertical log, horizontal log,
    # crafted oak_wood, and a custom tree with persistent=true leaves!
    t0 = target_secs[(0, 0)][0]
    t0[4, 5, 4] = ids["air"]
    t0[12, 5, 4] = ids["air"]
    t0[4, 1:4, 4] = v_log
    t0[4, 4, 4] = placed_leaf
    t0[6, 2, 4] = h_log
    t0[8, 1, 4] = ids["oak_wood[axis=y]"]
    t0[9, 1, 4] = ids["crimson_hyphae[axis=y]"]

    # Chunk (2, 0) (world x=32..47): surviving wild leaves at local x=4 and x=12!
    t2 = target_secs[(2, 0)][0]
    t2[4, 1:5, 4] = v_log                      # genuine regenerated wild tree under wild leaves -> noise!
    t2[5, 1, 4] = ids["oak_planks"]            # 1 single plank next to wild tree must NOT promote wild tree!
    # House beam & embedded corner pillar next to wild leaves at local x=12:
    t2[11, 2, 4] = ids["oak_planks"]
    t2[12, 2, 4] = h_log                       # horizontal log touching 1 plank -> rescued!
    t2[12, 1, 5] = ids["oak_planks"]
    t2[11, 1, 4] = ids["oak_planks"]
    t2[12, 1, 4] = v_log                       # vertical log touching 2 planks (and h_log) -> rescued!
    t2[12, 1, 6] = ids["oak_wood[axis=y]"]     # crafted oak_wood right under wild leaves -> always player!

    clean_f = forest_ranges(clean_secs, palette)
    target_f = wild_forest_ranges(target_secs, palette)
    target_vol = assemble_tile(target_secs, 0, 0, 0, (48, 16, 16), air_id=ids["air"])
    clean_vol = assemble_tile(clean_secs, 0, 0, 0, (48, 16, 16), air_id=ids["air"])
    sig = significant_changes(target_vol, clean_vol, palette, clean_f, None, 0, target_forest=target_f)

    # Cleared forest / custom tree / crafted wood -> all player!
    for pt in [(4, 1, 4), (4, 2, 4), (4, 3, 4), (4, 4, 4), (6, 2, 4), (8, 1, 4), (9, 1, 4)]:
        assert sig[pt], f"expected player in cleared forest at {pt}"
    # Surviving wild forest: embedded horizontal beam, corner pillar, and crafted wood -> player!
    for pt in [(32 + 12, 2, 4), (32 + 12, 1, 4), (32 + 12, 1, 6)]:
        assert sig[pt], f"expected embedded/crafted wood rescued at {pt}"
    # Genuine wild tree trunk (even with 1 plank beside base) -> stays noise!
    for y in (1, 2, 3, 4):
        assert not sig[32 + 4, y, 4], f"wild tree trunk at y={y} should stay noise"


def test_rules7_exotic_and_attached_decorative_blocks():
    palette = BlockPalette()
    names = (
        "air", "stone", "oak_planks",
        "sculk", "sculk_shrieker", "sculk_sensor", "sculk_catalyst", "sculk_vein", "calibrated_sculk_sensor",
        "mangrove_roots", "muddy_mangrove_roots", "mangrove_leaves",
        "melon", "pumpkin", "cobweb", "sea_pickle", "brain_coral_block",
        "moss_block", "moss_carpet", "vine", "glow_lichen", "bee_nest",
    )
    ids = {n: palette.get_or_add(BlockState(f"minecraft:{n}")) for n in names}
    assert not is_natural_noise("calibrated_sculk_sensor")

    clean = np.full((64, 16, 16), ids["air"], dtype=np.int32)
    clean[:, 0, :] = ids["stone"]
    # Natural habitats on the left (x=2):
    clean[2, 1, 4] = ids["sculk"]
    clean[2, 2, 4] = ids["mangrove_leaves"]
    clean[2, 3, 4] = ids["brain_coral_block"]
    clean[2, 4, 4] = ids["moss_block"]
    target = clean.copy()

    # Inside clean habitats (x=5, d=3 <= 12): stay noise, EXCEPT calibrated_sculk_sensor (crafted)!
    target[5, 1, 4] = ids["sculk_shrieker"]
    target[5, 2, 4] = ids["mangrove_roots"]
    target[5, 3, 4] = ids["sea_pickle"]
    target[5, 4, 4] = ids["moss_carpet"]
    target[5, 8, 4] = ids["calibrated_sculk_sensor"]
    # Wild vine & glow_lichen far from any player blocks: stay noise!
    target[20, 1, 4] = ids["vine"]
    target[20, 2, 4] = ids["glow_lichen"]

    # Far from clean habitats (x=40): exotic blocks -> player!
    exotic_pts = {
        (40, 1, 4): "sculk_shrieker",
        (40, 2, 4): "sculk_sensor",
        (40, 3, 4): "sculk_catalyst",
        (40, 4, 4): "sculk_vein",
        (41, 1, 4): "mangrove_roots",
        (41, 2, 4): "muddy_mangrove_roots",
        (42, 1, 4): "melon",
        (42, 2, 4): "pumpkin",
        (43, 1, 4): "cobweb",
        (43, 2, 4): "sea_pickle",
        (44, 1, 4): "moss_carpet",
    }
    for pt, name in exotic_pts.items():
        target[pt] = ids[name]

    # Attached decorative blocks touching a confirmed oak_planks balcony (x=50, y=6, z=4),
    # including a hanging vine curtain going 3 blocks down (y=5, 4, 3):
    target[50, 6, 4] = ids["oak_planks"]
    target[51, 6, 4] = ids["glow_lichen"]
    target[49, 6, 4] = ids["bee_nest"]
    target[50, 5, 4] = ids["vine"]
    target[50, 4, 4] = ids["vine"]
    target[50, 3, 4] = ids["vine"]

    sig = significant_changes(target, clean, palette)
    assert sig[5, 8, 4], "crafted calibrated_sculk_sensor must always be player"
    for pt in [(5, 1, 4), (5, 2, 4), (5, 3, 4), (5, 4, 4), (20, 1, 4), (20, 2, 4)]:
        assert not sig[pt], f"expected natural noise at {pt}"
    for pt in exotic_pts:
        assert sig[pt], f"expected exotic block significant at {pt}"
    for pt in [(51, 6, 4), (49, 6, 4), (50, 5, 4), (50, 4, 4), (50, 3, 4)]:
        assert sig[pt], f"expected attached/hanging decorative block significant at {pt}"
