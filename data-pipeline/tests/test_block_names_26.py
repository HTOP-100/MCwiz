"""Naming rules for the blocks Minecraft added after the training world (1.21.3)."""

from __future__ import annotations

from mcwiz_data.detection.bev_features import KIND_MATERIALS, block_kind, block_material_and_shape, uncoloured_leaves
from mcwiz_data.detection.generated_structures import material_kind, structure_kind
from mcwiz_data.detection.voxel_tiles import vocabulary_kind


def test_poplar_is_a_wood_like_any_other():
    # 26.3: without this a whole Dappled Forest is made of materials no model has a channel for.
    assert block_kind("minecraft:poplar_log[axis=y]") == material_kind("poplar_log") == "wood_log"
    assert block_kind("poplar_planks") == "wood_planks" and material_kind("poplar_fence_gate") == "wood_fence_gate"
    assert block_material_and_shape("poplar_fence_gate") == ("wood_planks", "fence")
    assert vocabulary_kind("minecraft:stripped_poplar_log[axis=x]") == "stripped_wood_log_horizontal"
    assert "wood_log" in KIND_MATERIALS and "wood_leaves" in KIND_MATERIALS


def test_poplar_leaves_of_every_colour_are_leaves():
    for colour in ("red", "orange", "yellow"):
        name = f"minecraft:{colour}_poplar_leaves[distance=7,persistent=false]"
        assert block_kind(name) == material_kind(name) == vocabulary_kind(name) == "wood_leaves"
    assert vocabulary_kind("minecraft:red_poplar_leaves[distance=7,persistent=true]") == "wood_leaves_placed"


def test_only_leaves_of_a_coloured_tree_lose_their_colour():
    assert uncoloured_leaves("red_poplar_leaves") == "poplar_leaves"
    assert uncoloured_leaves("oak_leaves") == "oak_leaves"
    assert uncoloured_leaves("red_sand") == "red_sand" and uncoloured_leaves("red_mushroom_block") == "red_mushroom_block"
    assert uncoloured_leaves("crimson_poplar_leaves") == "crimson_poplar_leaves"


def test_shelves_are_wood_whatever_the_tree():
    assert block_kind("oak_shelf") == block_kind("poplar_shelf") == material_kind("pale_oak_shelf") == "wood_shelf"


def test_wool_and_concrete_shapes_keep_their_material():
    # 26.3: the tent of an abandoned camp is made of white wool stairs.
    assert block_kind("white_wool_stairs") == block_kind("red_wool_stairs") == "wool_stairs"
    assert block_material_and_shape("white_wool_stairs") == ("wool", "stairs")
    assert block_material_and_shape("lime_concrete_slab") == ("concrete", "slab")


def test_abandoned_camps_of_every_biome_are_one_kind():
    assert structure_kind("minecraft:abandoned_camp_old_growth_pine_taiga") == "abandoned_camp"
    assert structure_kind("minecraft:abandoned_camp_meadow") == "abandoned_camp"


def test_aliases_map_an_old_name_to_the_index_of_the_new_one():
    import numpy as np

    from mcwiz_data.convert.palette import BlockPalette
    from mcwiz_data.detection.voxel_tiles import KIND_ALIASES, alias_table, kind_lookup
    from mcwiz_data.io.unified import BlockState

    vocab = ["air", "<other>", "<outside>", "chain", "iron_chain", "short_grass", "stone"]
    palette = BlockPalette()
    ids = [palette.get_or_add(BlockState(f"minecraft:{name}")) for name in ("chain", "iron_chain", "grass", "stone")]

    plain = kind_lookup(palette, vocab)
    aliased = kind_lookup(palette, vocab, KIND_ALIASES)

    assert plain[ids].tolist() == [3, 4, 1, 6]  # `grass` of 1.20.2 is unknown without the alias
    assert aliased[ids].tolist() == [4, 4, 5, 6]
    # Tiles cut before the model aliased hold the old index.
    assert alias_table(vocab, KIND_ALIASES).tolist() == [0, 1, 2, 4, 4, 5, 6]
    assert alias_table(vocab, None) is None and alias_table(["air", "<other>", "stone"], KIND_ALIASES) is None
    assert np.array_equal(plain, kind_lookup(palette, vocab, {}))


def test_a_vocabulary_grows_by_appending():
    from mcwiz_data.detection.voxel_tiles import compatible_vocabularies, extend_kind_vocabulary

    old = ["air", "<other>", "<outside>", "stone", "tuff"]
    new = extend_kind_vocabulary(old, ["sulfur", "cinnabar", "stone"])

    assert new == [*old, "cinnabar", "sulfur"]
    assert compatible_vocabularies(old, new) and compatible_vocabularies(new, old)
    assert not compatible_vocabularies(old, ["air", "<other>", "<outside>", "tuff", "stone"])
