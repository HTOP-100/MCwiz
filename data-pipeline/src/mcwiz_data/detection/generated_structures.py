"""Generated structures recorded in a world, and a filter that takes untouched ones out of proposals.

Minecraft stores what the world generator placed: every chunk NBT has
`structures.starts`, and a start lists each piece of the structure with its
template and bounding box. A detector that only looks at blocks cannot tell a
village house from a small player house, but this record can.

The filter removes a proposal column only when all of this holds:

- it lies in the box of a generated piece that is still as generated;
- it lies in no box of a piece that was modified;
- nothing in that column differs from the clean world in a way a player could
  have caused.

"As generated" is judged against the clean world, because a regenerated world
is the only exact template there is: structure processors randomise blocks, and
streets follow the terrain. Even so the two worlds never match block for block
(grass, leaves, crops, ore blobs), so differences between two natural blocks are
ignored and a piece may differ in a few blocks. One kind of natural-to-natural
difference still counts: stone, dirt, or ore where the other world has air or
water. Such blocks do not move on their own, so somebody dug or placed them.
Sand, gravel, ice, and plants do move, melt, and grow, and stay noise. That
makes mass edits in those materials invisible here, for example a river drained
with sand walls; this filter only ever acts inside generated pieces, where that
is an acceptable loss.

The last condition is the invariant that matters: a column holding any change
that is not natural noise is never removed, so nothing a player built can be
lost, whatever the piece verdicts are.
"""

from __future__ import annotations

import gzip
import json
import shutil
import struct
import time
import zlib
from io import BytesIO
from pathlib import Path
from typing import Iterable

import nbtlib
import numpy as np
from scipy import ndimage

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_features import WOOD_SPECIES, uncoloured_leaves
from mcwiz_data.detection.bev_scanner import REGION_SIZE, assemble_tile, load_region_sections
from mcwiz_data.detection.diff_proposals import (
    AIR_BLOCKS,
    DRIPSTONE_NOISE_BLOCKS,
    FLUID_BLOCKS,
    GEOLOGICAL_CAVE_NOISE_BLOCKS,
    LUSH_GEODE_NOISE_BLOCKS,
    NATURAL_VEGETATION_TOKENS,
    SCULK_NOISE_BLOCKS,
    SCULK_PATCH_HOSTS,
    SNOW_LAYER_NOISE_BLOCKS,
    build_column_mask,
    crop_mask,
    encode_mask_bits,
    is_natural_tree_wood_name,
)
from mcwiz_data.detection.proposal_bev_pairs import decode_mask_bits_fast, iter_proposal_entries
from mcwiz_data.io.anvil import overworld_region_dir
from mcwiz_data.io.unified import BlockState


STRUCTURE_INDEX_FORMAT = "mcwiz_structure_index_v1"
# Which differences from the clean world `significant_changes` takes for a player's. Datasets and
# evaluation references record it, since labels made under different rules are not comparable.
# 1: the noise rules of 2026-11-22. 2: structure exchanges (2026-11-23). 3: what lava turns into,
# and the surroundings of budding amethyst and of spawners (2026-11-24). 4: leaves set by hand
# (`persistent=true`) and mushroom blocks far from the clean world's huge mushrooms are a player's,
# dripstone beside the clean world's dripstone is not, and mineshafts are exchange boxes (2026-11-25).
# 5: coral far from the clean world's coral, and gradient blocks (gravel, sand, snow_block,
# packed/blue ice) appearing in air far from clean occurrences of the same family, are a player's.
# 6: coral and mushroom blocks outside their clean habitat count on any change (not only in air);
# biome-specific natural blocks (moss, clay, calcite, smooth_basalt, sculk, mud, podzol, mycelium,
# coarse/rooted dirt, farmland, dirt_path, snow/packed/blue ice) replacing terrain outside their
# clean-world habitat count as a player's; different-material terrain swaps standing inside
# player-excavated air count as a player's; and surface forests no longer suppress logs replacing
# underground rock (2026-11-26).
# 7: crafted *_wood/*_hyphae are never natural tree trunks; target logs require wild (non-persistent)
# leaves nearby in the target world when `target_forest` is supplied, and logs embedded in confirmed
# player blocks are rescued; exotic/decorative blocks (full sculk family, calibrated_sculk_sensor,
# mangrove roots, melon, pumpkin, cobweb, sea_pickle, moss_carpet) outside their clean habitat or
# attached to confirmed player blocks (plus vine, glow_lichen, bee_nest) count as a player's (2026-11-27).
SIGNIFICANCE_RULES = 7
CHUNKS_PER_REGION = 32

# Blocks that differ between a world and its regeneration without anyone touching them.
NATURAL_NOISE_BASES = (
    AIR_BLOCKS
    | FLUID_BLOCKS
    | GEOLOGICAL_CAVE_NOISE_BLOCKS
    | SCULK_NOISE_BLOCKS
    | DRIPSTONE_NOISE_BLOCKS
    | LUSH_GEODE_NOISE_BLOCKS
    | SNOW_LAYER_NOISE_BLOCKS
    | {
        "bubble_column", "stone", "infested_stone", "infested_deepslate", "grass_block", "podzol",
        "mycelium", "mud", "sand", "red_sand", "clay", "snow_block", "powder_snow", "ice",
        "packed_ice", "blue_ice", "frosted_ice", "calcite", "smooth_basalt", "raw_copper_block",
        "raw_iron_block", "dirt_path", "farmland", "suspicious_sand", "suspicious_gravel",
        "pumpkin", "melon", "melon_stem", "pumpkin_stem", "attached_melon_stem",
        "attached_pumpkin_stem", "lily_pad", "sea_pickle", "cobweb", "bee_nest", "leaf_litter",
        "mangrove_propagule", "pink_petals", "closed_eyeblossom", "open_eyeblossom",
        # Flowers whose names hold no vegetation token.
        "dandelion", "poppy", "blue_orchid", "allium", "azure_bluet", "red_tulip", "orange_tulip",
        "white_tulip", "pink_tulip", "oxeye_daisy", "lily_of_the_valley", "lilac", "peony",
    }
)
NATURAL_NOISE_TOKENS = NATURAL_VEGETATION_TOKENS + (
    "dripleaf", "wheat", "carrots", "potatoes", "beetroots", "berry", "bush", "lichen",
)
# Natural blocks that stay where they are: where one of them faces air or water in the other world,
# it was dug out or placed.
STABLE_TERRAIN_BASES = {
    "stone", "infested_stone", "infested_deepslate", "deepslate", "tuff", "granite", "diorite",
    "andesite", "dirt", "coarse_dirt", "rooted_dirt", "grass_block", "podzol", "mycelium", "mud",
    "clay", "calcite", "smooth_basalt", "dripstone_block", "raw_copper_block", "raw_iron_block",
    "moss_block", "sculk", "dirt_path", "farmland",
}
EMPTY_BLOCKS = AIR_BLOCKS | FLUID_BLOCKS | {"bubble_column"}
# Blocks that only a lush cave generates. Where the clean world holds one nearby, a pool of water
# in place of the cave floor is the generator's doing: lush caves get clay pools at other places in
# every generation.
LUSH_CAVE_MARKERS = {
    "moss_block", "moss_carpet", "cave_vines", "cave_vines_plant", "big_dripleaf", "big_dripleaf_stem",
    "small_dripleaf", "spore_blossom", "azalea", "flowering_azalea",
}
LUSH_CONTEXT_RADIUS = 8
# Trees stand at other places in every generation. Where the clean world has foliage within this
# many columns, a trunk that appeared, vanished, or changed kind is the generator's doing.
TREE_CONTEXT_RADIUS = 8
# Huge mushrooms are trees of another kind: where the clean world has one within this many columns
# (in the same Y window), mushroom blocks that appeared are the generator's. Anywhere else they
# were put there: the floor of a castle on PepeLand 9 is 1638 blocks of mushroom stem at Y 127.
MUSHROOM_BLOCKS = {"mushroom_stem", "brown_mushroom_block", "red_mushroom_block"}
MUSHROOM_CONTEXT_RADIUS = 8
# Coral (especially dead coral blocks used in stone/gray statue gradients) placed in empty space
# far from any coral of the clean world is a player's; inside a reef it stays generation noise.
CORAL_CONTEXT_RADIUS = 16
# Natural blocks often used in building gradients and roofs (gravel, sand, red_sand) that fall
# naturally and can appear in cave pockets. Appearing in air far from any clean-world occurrence
# of their family, they are a player's.
GRADIENT_CONTEXT_RADIUS = 8
GRADIENT_FAMILIES: tuple[tuple[set[str], set[str]], ...] = (
    ({"gravel"}, {"gravel"}),
    ({"sand", "red_sand"}, {"sand", "red_sand"}),
)
# Biome-specific natural blocks that never spontaneously appear in stone/dirt outside their
# clean-world habitat. Replacing either air or solid terrain farther than EXOTIC_CONTEXT_RADIUS
# columns from any clean-world habitat block, they are a player's (catches underground builds in
# clay/calcite/sculk, moss/podzol/coarse_dirt terraforming, player dirt_path/farmland outside
# villages, and inlaid snow/packed_ice/blue_ice floors and boat roads).
EXOTIC_CONTEXT_RADIUS = 12
EXOTIC_TERRAIN_FAMILIES: tuple[tuple[set[str], set[str]], ...] = (
    ({"moss_block", "moss_carpet"}, {"moss_block", "moss_carpet"} | LUSH_CAVE_MARKERS),
    ({"clay"}, {"clay"} | LUSH_CAVE_MARKERS),
    ({"calcite"}, {"calcite", "budding_amethyst", "amethyst_block"}),
    ({"smooth_basalt"}, {"smooth_basalt", "budding_amethyst", "amethyst_block"}),
    (
        {"sculk", "sculk_catalyst", "sculk_sensor", "sculk_shrieker", "sculk_vein"},
        {"sculk", "sculk_catalyst", "sculk_sensor", "sculk_shrieker", "sculk_vein"},
    ),
    (
        {"mud", "mangrove_roots", "muddy_mangrove_roots"},
        {"mud", "mangrove_roots", "muddy_mangrove_roots", "mangrove_log", "mangrove_leaves"},
    ),
    ({"podzol"}, {"podzol"}),
    ({"mycelium"}, {"mycelium"}),
    ({"coarse_dirt"}, {"coarse_dirt"}),
    ({"rooted_dirt"}, {"rooted_dirt"} | LUSH_CAVE_MARKERS),
    ({"farmland"}, {"farmland"}),
    ({"dirt_path"}, {"dirt_path"}),
    ({"melon"}, {"melon", "jungle_log", "jungle_leaves"}),
    ({"pumpkin"}, {"pumpkin"}),
    ({"cobweb"}, {"cobweb"}),
    (
        {"sea_pickle"},
        {
            "sea_pickle",
            "brain_coral", "bubble_coral", "fire_coral", "horn_coral", "tube_coral",
            "brain_coral_block", "bubble_coral_block", "fire_coral_block", "horn_coral_block", "tube_coral_block",
            "brain_coral_fan", "bubble_coral_fan", "fire_coral_fan", "horn_coral_fan", "tube_coral_fan",
        },
    ),
    ({"snow_block", "packed_ice", "blue_ice"}, {"snow", "snow_block", "powder_snow", "ice", "packed_ice", "blue_ice"}),
    (
        {"amethyst_cluster", "small_amethyst_bud", "medium_amethyst_bud", "large_amethyst_bud"},
        {"budding_amethyst", "amethyst_cluster", "small_amethyst_bud", "medium_amethyst_bud", "large_amethyst_bud"},
    ),
)
# Decorative natural blocks that also count as a player's when changed and directly attached
# (face-adjacent) to confirmed player blocks, even inside their natural biome/habitat.
ATTACHED_DECORATIVE_BASES = {
    "vine", "glow_lichen", "bee_nest", "moss_carpet", "sea_pickle",
    "cobweb", "pumpkin", "melon", "mangrove_roots", "muddy_mangrove_roots",
}
HANGING_DECORATIVE_BASES = {"vine"}
# Natural tree trunks (vertical/branching logs & stems); excludes crafted all-bark *_wood/*_hyphae
# and stripped_* variants which never generate in wild Overworld forests.
NATURAL_TRUNK_SUFFIXES = ("_log", "_stem")
# Horizontal/vertical reach of wild (persistent=false) leaves in the target world around a wild tree trunk.
TARGET_TREE_LEAF_RADIUS = 3
TARGET_TREE_ABOVE_REACH = 4
GRADIENT_PLACED_BLOCKS = frozenset().union(
    *(placed for placed, _ in GRADIENT_FAMILIES),
    *(placed for placed, _ in EXOTIC_TERRAIN_FAMILIES),
)
# Underground rock that natural trees never replace; a log in place of one of these is a player's
# even when a forest grows on the surface far above the same (X, Z) column.
UNDERGROUND_ROCK_BASES = {
    "stone", "infested_stone", "deepslate", "infested_deepslate", "tuff", "granite", "diorite",
    "andesite", "calcite", "smooth_basalt", "dripstone_block", "sculk",
}
# Radius around confirmed player voxels within which a different-material terrain swap facing
# >=2 player-excavated air voxels counts as a player's wall/arch rather than a random rock blob.
EXCAVATED_SWAP_PLAYER_RADIUS = 2
# Vertical extent of a natural tree trunk relative to its clean-world foliage (tallest 2x2 jungle
# and spruce trunks reach ~24 blocks below their leaves).
TREE_BELOW_REACH = 24
TREE_ABOVE_REACH = 6
# Dripstone clusters come out at other blocks in every generation. Dripstone block is stable
# terrain, so without this rule a cluster that only one world has counts as placed or dug out:
# four held-out voxel tiles had 158 to 1007 such blocks labelled as a player's.
DRIPSTONE_BLOCKS = {"dripstone_block", "pointed_dripstone"}
DRIPSTONE_CONTEXT_RADIUS = 8
# These never occur in the name of something crafted.
ALWAYS_NATURAL_TOKENS = ("coral", "amethyst_bud", "amethyst_cluster")
# A vegetation token inside one of these names is a coincidence: `bamboo_planks`, `mossy_stone_bricks`,
# `potted_fern`, `torchflower`.
CRAFTED_NAME_PARTS = (
    "planks", "slab", "stairs", "wall", "fence", "door", "sign", "brick", "cobblestone", "button",
    "pressure_plate", "mosaic", "potted", "flower_pot", "torch", "stripped", "dried_kelp", "bamboo_block",
)
# Structures the generator does not repeat block for block. Both worlds record the same template at
# the same place, yet a shipwreck of PepeLand 9 matches its clean copy in only 0.5 to 0.7 of its
# blocks: one end of the hull is the same and the other is decayed in another pattern, and no shift
# or mirror brings the two together. Inside the box of such a piece an exchange of the structure's
# own materials is taken for the generator's doing (`structure_exchanges`). The list holds only
# kinds nobody lives in: in a village the rule would hide every plank a player adds to a house.
EXCHANGE_STRUCTURE_KINDS = ("shipwreck", "ocean_ruin", "ruined_portal", "trail_ruins")
# Ruined portals scatter netherrack and magma_block up to ~9 blocks horizontally and ~8 blocks
# vertically outside their recorded piece bounding box (`RuinedPortalPiece.spreadNetherrack`),
# with decoration RNG differences between worlds. On this outer apron only exchanges involving
# netherrack/magma_block against natural terrain or each other are suppressed as the generator's
# doing; any player blocks (including stone/dirt walls in air or crafted blocks) stay significant.
RUINED_PORTAL_SPREAD_MARGIN = (9, 8, 9)
RUINED_PORTAL_SPREAD_MATERIALS = frozenset({"netherrack", "magma_block"})
# A mineshaft is recorded with the same pieces in both worlds and still differs: a corridor is
# carved in one and left as rock in the other, supports hang on chains where the floor is missing,
# a geode or a cave cuts it elsewhere. Seen in held-out voxel tiles of 2026-11-24: corridors with
# 218 blocks of deepslate, 65 rails, and 159 chains labelled as a player's. Its pieces are judged
# like those of a wreck, with one difference: what counts as the mineshaft's own material is read
# off the clean world's mineshaft pieces of the whole region, so that nothing a player brought
# into a corridor can pass for it. Nobody lives in a mineshaft; a player's rail or plank inside a
# piece box goes unseen, and so does rock dug out there.
OWN_MATERIAL_EXCHANGE_KINDS = ("mineshaft",)
# Generated structures whose jigsaw layout or vertical placement can differ between the target
# world and its clean regeneration (e.g. a server started on 1.21.0/1.21.1 vs a clean world
# pregenerated on 1.21.3: trial chamber corridors branch differently and igloo basements shift
# in Y). When `clean_pieces` is passed to `structure_exchanges` and a region's piece bounding
# boxes differ between target and clean, all pieces of that kind in either world become
# own-material exchange boxes judged by the clean world's materials of that kind.
# Villages are excluded because players routinely live in and remodel them with planks.
MISMATCH_EXCHANGE_KINDS = (
    "trial_chambers", "igloo", "desert_pyramid", "jungle_pyramid",
    "pillager_outpost", "ancient_city", "monument", "stronghold",
)
# Minecraft's Beardifier carves an air/rock transition shell up to ~10-12 blocks outside a
# structure piece box. Around mismatched pieces only (`t_boxes != c_boxes`), a noise-only
# exchange box of this width clears the ghost rock-vs-air beardifier halo while keeping every
# non-noise player block (planks, rails, glass, walls, concrete) intact.
MISMATCH_BEARD_MARGIN = (10, 10, 10)
# X, Y, Z. The box a world records for a piece is up to 3 blocks off in Y from where it stands.
EXCHANGE_BOX_MARGIN = (1, 3, 1)
# Blocks nobody can place or carry off in survival, so where one stands the generator put it and
# what surrounds it in the generator's materials is the generator's too. Seen on 2026-11-24: of 39
# false positives the user noted, 12 were geodes and 11 spawner rooms, and the three that the
# labels called builds were geodes that a mineshaft or a trial chamber crosses.
GEODE_MARKERS = {"budding_amethyst"}
GEODE_MATERIALS = {
    "amethyst_block", "budding_amethyst", "calcite", "smooth_basalt", "amethyst_cluster",
    "small_amethyst_bud", "medium_amethyst_bud", "large_amethyst_bud",
}
# Columns around a budding amethyst, and blocks above the highest and below the lowest one found
# there: a geode is up to 16 blocks across and the buds sit in its inner shell.
GEODE_CONTEXT_RADIUS = 8
GEODE_CONTEXT_HEIGHT = 8
# A geode cuts these where it meets them, and at other blocks in every generation.
GEODE_EXCHANGE_KINDS = ("mineshaft", "trial_chambers")
SPAWNER_MARKERS = {"spawner"}
SPAWNER_ROOM_MATERIALS = {"cobblestone", "mossy_cobblestone", "spawner", "chest"}
# A dungeon is at most 9 x 9 with its walls, the spawner in the middle of its floor.
SPAWNER_ROOM_RADIUS = 5
SPAWNER_ROOM_BELOW = 2
SPAWNER_ROOM_ABOVE = 5
# What lava turns into where it meets water. A world that was played in has had its fluids
# ticking for months, its regenerated copy has not.
LAVA_PRODUCTS = {"obsidian", "cobblestone", "stone"}
# Lava flows 3 blocks sideways and falls as far as there is room; the product stands where the
# flow met water, so beside or below the lava and next to water.
LAVA_REACH = 4
LAVA_ABOVE = 24
LAVA_BELOW = 2
WATER_REACH = 4


def is_natural_noise(name: str) -> bool:
    """True for a block that appears, disappears, or changes kind without a player.

    Tree trunks are deliberately not on the list: generated houses are built of
    logs too, and a missing log is better kept as a change than waved through.
    """
    name = name.split("[", 1)[0].removeprefix("minecraft:")
    # Dead coral never generates naturally in vanilla worlds; treating it as a player material
    # prevents dripstone or mineshaft exchange boxes from suppressing dead-coral builds.
    if name.startswith("dead_") and "coral" in name:
        return False
    if name in NATURAL_NOISE_BASES:
        return True
    if name.endswith("_ore") or any(token in name for token in ALWAYS_NATURAL_TOKENS):
        return True
    if any(part in name for part in CRAFTED_NAME_PARTS):
        return False
    return any(token in name for token in NATURAL_NOISE_TOKENS)


def is_stable_terrain(name: str) -> bool:
    """True for a natural block that neither falls, melts, grows, nor spreads."""
    name = name.split("[", 1)[0].removeprefix("minecraft:")
    return name in STABLE_TERRAIN_BASES or name.endswith("_ore")


def natural_noise_lookup(palette: BlockPalette) -> np.ndarray:
    """Boolean table indexed by palette id: True for natural-noise blocks."""
    return _name_lookup(palette, is_natural_noise)


def _name_lookup(palette: BlockPalette, predicate) -> np.ndarray:
    size = max(palette.id_to_block, default=0) + 1
    table = np.zeros(size, dtype=bool)
    for block_id, raw in palette.id_to_block.items():
        table[int(block_id)] = predicate(str(raw))
    return table


def _is_foliage(raw: str) -> bool:
    return "leaves" in raw.split("[", 1)[0]


def is_natural_trunk(raw: str) -> bool:
    """True for unstripped tree trunks/stems that can generate in wild forests (never *_wood/*_hyphae)."""
    base = raw.split("[", 1)[0].removeprefix("minecraft:")
    if base == "big_dripleaf_stem" or base.startswith("stripped_"):
        return False
    return base.endswith(NATURAL_TRUNK_SUFFIXES)


def is_horizontal_trunk(raw: str) -> bool:
    """True for a natural trunk placed horizontally (`axis=x` or `axis=z`)."""
    return is_natural_trunk(raw) and ("axis=x" in raw or "axis=z" in raw)


def _is_wild_foliage(raw: str) -> bool:
    """True for naturally grown leaves (`persistent=false` or no persistent property)."""
    return _is_foliage(raw) and not is_placed_foliage(raw)


def is_placed_foliage(raw: str) -> bool:
    """True for leaves that were set by hand: the game marks them `persistent=true`.

    Leaves of a tree that generated or grew from a sapling are `persistent=false`
    and decay when the trunk goes. In the spawn region of PepeLand 9 71376 of the
    90228 leaf blocks are persistent, hedges and the crowns of built trees, and
    not one of the 258321 of its clean copy; a wild region has none in either
    world. A few templates of generated structures hold persistent leaves, the
    same ones in both worlds, so they never show as a difference.
    """
    return _is_foliage(raw) and "persistent=true" in raw


def _near_columns(columns: np.ndarray, radius: int) -> np.ndarray:
    """Columns within `radius` of a True column, in a square neighbourhood."""
    return ndimage.maximum_filter(columns.astype(np.uint8), size=2 * radius + 1, mode="constant", cval=0) > 0


def forest_ranges(clean_chunks: dict, palette: BlockPalette) -> tuple[np.ndarray, np.ndarray]:
    """`(lo, hi)` world-Y bounds per `(512, 512)` column where a natural tree trunk can stand.

    Uses clean-world foliage (`lo - TREE_BELOW_REACH .. hi + TREE_ABOVE_REACH`) and lush-cave
    markers (`lo .. 320`, since azalea trees grow above lush caves), spread horizontally by
    `TREE_CONTEXT_RADIUS`. Passing this tuple as `forest` to `significant_changes` prevents a
    forest on a high mountain from suppressing player logs inside an underground build below it.
    """
    foliage = _name_lookup(palette, _is_foliage)
    lush = _named_lookup(palette, LUSH_CAVE_MARKERS)
    (f_lo, f_hi), (l_lo, l_hi) = _region_marker_extents([clean_chunks], [foliage, lush])
    f_lo, f_hi = _spread_range(f_lo, f_hi, TREE_CONTEXT_RADIUS)
    l_lo, l_hi = _spread_range(l_lo, l_hi, TREE_CONTEXT_RADIUS)
    inf_lo, inf_hi = np.iinfo(np.int16).max, np.iinfo(np.int16).min
    has_f = f_lo <= f_hi
    has_l = l_lo <= l_hi
    lo_f = np.where(has_f, np.maximum(f_lo.astype(np.int32) - TREE_BELOW_REACH, -64), inf_lo)
    hi_f = np.where(has_f, np.minimum(f_hi.astype(np.int32) + TREE_ABOVE_REACH, 320), inf_hi)
    lo_l = np.where(has_l, l_lo.astype(np.int32), inf_lo)
    hi_l = np.where(has_l, 320, inf_hi)
    return np.minimum(lo_f, lo_l).astype(np.int16), np.maximum(hi_f, hi_l).astype(np.int16)


def wild_forest_ranges(target_chunks: dict, palette: BlockPalette) -> tuple[np.ndarray, np.ndarray]:
    """`(lo, hi)` world-Y bounds per `(512, 512)` column where a wild tree trunk can stand in `target`.

    Uses ONLY non-persistent (wild) leaves (`_is_wild_foliage`), spread by `TARGET_TREE_LEAF_RADIUS`.
    A log placed in a cleared forest (or under player-placed `persistent=true` leaves of a custom tree)
    has no wild leaves nearby in `target` and is therefore not suppressed as a regenerated forest tree.
    """
    wild_foliage = _name_lookup(palette, _is_wild_foliage)
    (f_lo, f_hi), = _region_marker_extents([target_chunks], [wild_foliage])
    f_lo, f_hi = _spread_range(f_lo, f_hi, TARGET_TREE_LEAF_RADIUS)
    inf_lo, inf_hi = np.iinfo(np.int16).max, np.iinfo(np.int16).min
    has_f = f_lo <= f_hi
    lo_f = np.where(has_f, np.maximum(f_lo.astype(np.int32) - TREE_BELOW_REACH, -64), inf_lo)
    hi_f = np.where(has_f, np.minimum(f_hi.astype(np.int32) + TARGET_TREE_ABOVE_REACH, 320), inf_hi)
    return lo_f.astype(np.int16), hi_f.astype(np.int16)


def forest_columns(
    clean_chunks: dict,
    palette: BlockPalette,
    air_id: int,
    y_starts: Iterable[int],
    window_height: int,
) -> np.ndarray:
    """`(512, 512)` bool: columns of a region where the clean world has foliage nearby, at any height.

    Pass it to `significant_changes` when comparing a region one Y window at a
    time. A window only holds the leaves of its own 64 blocks, and a tree
    standing on ground at Y 63 has its crown in the window above.

    Columns over a lush cave of the clean world count too: a lush cave sends an
    azalea tree up to the surface, at another place in every generation, and its
    leaves and trunk are no more a player's than those of a forest tree.
    """
    foliage = _name_lookup(palette, _is_foliage) | _named_lookup(palette, LUSH_CAVE_MARKERS)
    leaves = np.zeros((REGION_SIZE, REGION_SIZE), dtype=bool)
    for y_start in y_starts:
        clean = assemble_tile(clean_chunks, 0, y_start, 0, (REGION_SIZE, window_height, REGION_SIZE), air_id=air_id)
        leaves |= foliage[clean].any(axis=1)
    return _near_columns(leaves, TREE_CONTEXT_RADIUS)


def material_kind(name: str) -> str:
    """Block name without its state and without the wood it is made of.

    `spruce_trapdoor[half=top]` and `dark_oak_trapdoor` are both `wood_trapdoor`,
    the way the palette already makes every kind of planks `wood_planks`.
    """
    base = uncoloured_leaves(name.split("[", 1)[0].removeprefix("minecraft:").removeprefix("stripped_"))
    for species in WOOD_SPECIES:
        if base.startswith(species + "_"):
            return "wood_" + base[len(species) + 1:]
    return base


class StructureExchanges(list):
    """What `structure_exchanges` returns: the exchange boxes of a region as a list, plus its markers.

    `geode` and `spawner` are `(lo, hi)` planes of `(512, 512)` int16: the lowest
    and the highest world Y of a budding amethyst, or of a spawner, within reach
    of the column in either world, with `lo > hi` where there is none.
    `geode_exchanges` are exchange boxes like the list itself, for the mineshaft
    and trial chamber pieces that stand near a geode.
    """

    geode: tuple[np.ndarray, np.ndarray] | None = None
    spawner: tuple[np.ndarray, np.ndarray] | None = None
    geode_exchanges: list = []
    portal_apron_boxes: list = []


def marker_ranges(
    volumes: Iterable[tuple[np.ndarray, int]],
    marker: np.ndarray,
    radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Lowest and highest world Y of a marker block within `radius` columns of each column.

    `volumes` are `(ids, y_start)` pairs of `(X, Y, Z)` arrays over the same
    columns, `marker` a boolean table by palette id. Returns two `(X, Z)` int16
    planes; `lo > hi` where no marker is near.
    """
    (extent,) = _marker_extents(volumes, [marker])
    return _spread_range(*extent, radius)


def _marker_extents(
    volumes: Iterable[tuple[np.ndarray, int]],
    markers: list[np.ndarray],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per marker table: the lowest and the highest world Y of such a block in each column, one volume at a time."""
    extents: list[tuple[np.ndarray, np.ndarray]] | None = None
    for ids, y_start in volumes:
        if extents is None:
            plane = (ids.shape[0], ids.shape[2])
            extents = [
                (np.full(plane, np.iinfo(np.int16).max, dtype=np.int16), np.full(plane, np.iinfo(np.int16).min, dtype=np.int16))
                for _ in markers
            ]
        for index, marker in enumerate(markers):
            found = marker[ids]
            columns = found.any(axis=1)
            if not columns.any():
                continue
            lo, hi = extents[index]
            first = (found.argmax(axis=1) + y_start).astype(np.int16)
            last = (ids.shape[1] - 1 - found[:, ::-1, :].argmax(axis=1) + y_start).astype(np.int16)
            extents[index] = (np.where(columns, np.minimum(lo, first), lo), np.where(columns, np.maximum(hi, last), hi))
    if extents is None:
        raise ValueError("no volume to look for markers in")
    return extents


def _region_marker_extents(
    chunk_sets: Iterable[dict],
    markers: list[np.ndarray],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """`_marker_extents` for whole regions, read chunk section by chunk section instead of from slabs.

    `chunk_sets` are the parsed chunks of the same region in several worlds; a
    marker in any of them counts. Most sections hold none, and are passed over
    after one lookup.
    """
    low, high = np.iinfo(np.int16).max, np.iinfo(np.int16).min
    extents = [
        (np.full((REGION_SIZE, REGION_SIZE), low, dtype=np.int16), np.full((REGION_SIZE, REGION_SIZE), high, dtype=np.int16))
        for _ in markers
    ]
    wanted = np.logical_or.reduce(markers) if markers else np.zeros(0, dtype=bool)
    for chunks in chunk_sets:
        for (cx, cz), sections in chunks.items():
            if not (0 <= cx < CHUNKS_PER_REGION and 0 <= cz < CHUNKS_PER_REGION):
                continue
            columns = np.s_[cx * 16:(cx + 1) * 16, cz * 16:(cz + 1) * 16]
            for section_y, section in sections.items():
                if not wanted[section].any():
                    continue
                for (lo, hi), marker in zip(extents, markers):
                    found = marker[section]
                    present = found.any(axis=1)
                    if not present.any():
                        continue
                    first = found.argmax(axis=1) + section_y * 16
                    last = section.shape[1] - 1 - found[:, ::-1, :].argmax(axis=1) + section_y * 16
                    lo[columns] = np.where(present, np.minimum(lo[columns], first), lo[columns])
                    hi[columns] = np.where(present, np.maximum(hi[columns], last), hi[columns])
    return extents


def _spread_range(lo: np.ndarray, hi: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    size = 2 * radius + 1
    return (
        ndimage.minimum_filter(lo, size=size, mode="constant", cval=np.iinfo(np.int16).max),
        ndimage.maximum_filter(hi, size=size, mode="constant", cval=np.iinfo(np.int16).min),
    )


def _base_id_lookup(palette: BlockPalette) -> np.ndarray:
    """`int32` table by palette id: equal iff two block states share the same base block name."""
    table = np.zeros(max(palette.id_to_block, default=0) + 1, dtype=np.int32)
    base_ids: dict[str, int] = {}
    for block_id, raw in palette.id_to_block.items():
        base = str(raw).split("[", 1)[0].removeprefix("minecraft:")
        table[int(block_id)] = base_ids.setdefault(base, len(base_ids) + 1)
    return table


def _near_mask_bbox(source: np.ndarray, candidates: np.ndarray, radius: int) -> np.ndarray:
    """`candidates` voxels within Chebyshev `radius` of `source`, computed on the tight bbox of `candidates`."""
    out = np.zeros_like(candidates)
    if not source.any() or not candidates.any():
        return out
    xs, ys, zs = np.nonzero(candidates)
    x0, x1 = max(int(xs.min()) - radius, 0), min(int(xs.max()) + radius + 1, source.shape[0])
    y0, y1 = max(int(ys.min()) - radius, 0), min(int(ys.max()) + radius + 1, source.shape[1])
    z0, z1 = max(int(zs.min()) - radius, 0), min(int(zs.max()) + radius + 1, source.shape[2])
    sub = np.s_[x0:x1, y0:y1, z0:z1]
    if not source[sub].any():
        return out
    near = ndimage.maximum_filter(source[sub].astype(np.uint8), size=2 * radius + 1, mode="constant", cval=0) > 0
    out[sub] = candidates[sub] & near
    return out


def _face_neighbor_count(mask: np.ndarray) -> np.ndarray:
    """Number of 6-connected True neighbors of each voxel in a 3D boolean array."""
    src = mask.astype(np.uint8)
    counts = np.zeros_like(src)
    counts[1:, :, :] += src[:-1, :, :]
    counts[:-1, :, :] += src[1:, :, :]
    counts[:, 1:, :] += src[:, :-1, :]
    counts[:, :-1, :] += src[:, 1:, :]
    counts[:, :, 1:] += src[:, :, :-1]
    counts[:, :, :-1] += src[:, :, 1:]
    return counts


def _named_lookup(palette: BlockPalette, names: set[str]) -> np.ndarray:
    return _name_lookup(palette, lambda raw: raw.split("[", 1)[0].removeprefix("minecraft:") in names)


def structure_exchanges(
    pieces: Iterable[tuple[str, list[int]]],
    region: tuple[int, int],
    target_chunks: dict,
    clean_chunks: dict,
    palette: BlockPalette,
    air_id: int,
    kinds: Iterable[str] = EXCHANGE_STRUCTURE_KINDS,
    margin: tuple[int, int, int] = EXCHANGE_BOX_MARGIN,
    clean_pieces: Iterable[tuple[str, list[int]]] | None = None,
) -> StructureExchanges:
    """The boxes of one region in which a structure's own materials changed places.

    `pieces` are the `(kind, bbox)` of `pieces_by_region` for this region. For
    every piece of one of `kinds` it returns the box, wider by `margin` and cut
    to the region, as `(x0, y0, z0, x1, y1, z1)` with X and Z counted from the
    region corner, Y in world blocks, and the upper ends exclusive; then the
    `material_kind` of every block in that box that is not natural noise, first
    for the target world and then for the clean one. `significant_changes`
    takes the list. The kinds are read over the whole height of the box, so a
    mast that reaches into the next Y window is judged like the hull below it.

    Mineshaft pieces (`OWN_MATERIAL_EXCHANGE_KINDS`) are added to the list with
    one set of kinds for all of them, the kinds the clean world holds in the
    mineshaft pieces of this region. When `clean_pieces` (from the clean world's
    structure index) is also given, any structure in `MISMATCH_EXCHANGE_KINDS`
    whose piece boxes differ between target and clean (e.g. a trial chamber whose
    jigsaw layout changed between minor versions, or an igloo whose basement
    shifted vertically) gets the same clean-material exchange boxes over the union
    of its target and clean pieces, so regenerated-differently structure rooms
    become `generated` (in target) or `natural` (in clean-only ghost boxes) rather
    than false `player` voxels.

    The result also carries where the region holds budding amethyst and
    spawners, in either world, and the exchange boxes of the mineshaft and trial
    chamber pieces near a geode; `significant_changes` reads them off it, so a
    caller that passes the result on gets the geode and the spawner rule too.
    """
    pieces = list(pieces)
    clean_list = list(clean_pieces) if clean_pieces is not None else None
    exchange_pieces = pieces
    if clean_list is not None:
        seen = {(k, tuple(b)) for k, b in pieces}
        exchange_pieces = pieces + [p for p in clean_list if (p[0], tuple(p[1])) not in seen]
    result = StructureExchanges(_exchange_boxes(exchange_pieces, region, target_chunks, clean_chunks, palette, air_id, kinds, margin))
    portal_aprons: list[tuple[int, int, int, int, int, int]] = []
    rx, ry, rz = RUINED_PORTAL_SPREAD_MARGIN
    world_x0, world_z0 = region[0] * REGION_SIZE, region[1] * REGION_SIZE
    for kind, bbox in exchange_pieces:
        if kind != "ruined_portal":
            continue
        x0 = max(bbox[0] - world_x0 - rx, 0)
        x1 = min(bbox[3] - world_x0 + rx + 1, REGION_SIZE)
        z0 = max(bbox[2] - world_z0 - rz, 0)
        z1 = min(bbox[5] - world_z0 + rz + 1, REGION_SIZE)
        y0, y1 = bbox[1] - ry, bbox[4] + ry + 1
        if x0 < x1 and z0 < z1:
            portal_aprons.append((x0, y0, z0, x1, y1, z1))
    result.portal_apron_boxes = portal_aprons
    for kind in OWN_MATERIAL_EXCHANGE_KINDS:
        source_for_own = [p for p in (clean_list if clean_list is not None else pieces) if p[0] == kind]
        all_for_kind = [p for p in exchange_pieces if p[0] == kind]
        if not all_for_kind:
            continue
        own_boxes = _exchange_boxes(source_for_own or all_for_kind, region, target_chunks, clean_chunks, palette, air_id, (kind,), margin)
        own = frozenset().union(*(clean_kinds for _, _, clean_kinds in own_boxes))
        all_boxes = own_boxes if all_for_kind is source_for_own else _exchange_boxes(
            all_for_kind, region, target_chunks, clean_chunks, palette, air_id, (kind,), margin,
        )
        result.extend((box, own, own) for box, _, _ in all_boxes)
    if clean_list is not None:
        world_x0, world_z0 = region[0] * REGION_SIZE, region[1] * REGION_SIZE
        for kind in MISMATCH_EXCHANGE_KINDS:
            t_boxes = {tuple(b) for k, b in pieces if k == kind}
            c_boxes = {tuple(b) for k, b in clean_list if k == kind}
            if t_boxes == c_boxes or not c_boxes:
                continue
            clean_only_entries = [(kind, list(b)) for b in sorted(c_boxes)]
            own_boxes = _exchange_boxes(
                clean_only_entries, region, target_chunks, clean_chunks, palette, air_id, (kind,), margin,
            )
            own = frozenset().union(*(clean_kinds for _, _, clean_kinds in own_boxes))
            if not own:
                continue
            empty_kinds: frozenset[str] = frozenset()
            bx, by, bz = MISMATCH_BEARD_MARGIN
            for bbox in sorted(t_boxes | c_boxes):
                x0 = max(bbox[0] - world_x0 - margin[0], 0)
                x1 = min(bbox[3] - world_x0 + margin[0] + 1, REGION_SIZE)
                z0 = max(bbox[2] - world_z0 - margin[2], 0)
                z1 = min(bbox[5] - world_z0 + margin[2] + 1, REGION_SIZE)
                y0, y1 = bbox[1] - margin[1], bbox[4] + margin[1] + 1
                if x0 < x1 and z0 < z1:
                    result.append(((x0, y0, z0, x1, y1, z1), own, own))
                # Clear the Beardifier rock<->air carving halo around mismatched pieces without
                # touching any non-noise player blocks outside the piece itself.
                hx0 = max(bbox[0] - world_x0 - bx, 0)
                hx1 = min(bbox[3] - world_x0 + bx + 1, REGION_SIZE)
                hz0 = max(bbox[2] - world_z0 - bz, 0)
                hz1 = min(bbox[5] - world_z0 + bz + 1, REGION_SIZE)
                hy0, hy1 = bbox[1] - by, bbox[4] + by + 1
                if hx0 < hx1 and hz0 < hz1:
                    result.append(((hx0, hy0, hz0, hx1, hy1, hz1), empty_kinds, empty_kinds))
    geode, spawner = _region_marker_extents(
        (target_chunks, clean_chunks), [_named_lookup(palette, GEODE_MARKERS), _named_lookup(palette, SPAWNER_MARKERS)]
    )
    result.geode = _spread_range(*geode, GEODE_CONTEXT_RADIUS)
    result.spawner = _spread_range(*spawner, SPAWNER_ROOM_RADIUS)
    near_geode = result.geode[0] <= result.geode[1]
    result.geode_exchanges = []
    if near_geode.any():
        world_x0, world_z0 = region[0] * REGION_SIZE, region[1] * REGION_SIZE
        near = []
        for kind, bbox in pieces:
            if kind not in GEODE_EXCHANGE_KINDS:
                continue
            x0, x1 = max(bbox[0] - world_x0 - margin[0], 0), min(bbox[3] - world_x0 + margin[0] + 1, REGION_SIZE)
            z0, z1 = max(bbox[2] - world_z0 - margin[2], 0), min(bbox[5] - world_z0 + margin[2] + 1, REGION_SIZE)
            if x0 < x1 and z0 < z1 and near_geode[x0:x1, z0:z1].any():
                near.append((kind, bbox))
        geode_materials = _named_lookup(palette, GEODE_MATERIALS)
        for kind in GEODE_EXCHANGE_KINDS:
            boxes = _exchange_boxes(
                [piece for piece in near if piece[0] == kind], region, target_chunks, clean_chunks, palette, air_id,
                (kind,), margin, extra_noise=geode_materials,
            )
            # Where a geode swallowed a corridor whole, one world's box holds none of the corridor's
            # materials. So a piece is judged by what the pieces of its kind beside geodes are made of
            # in this region, not by its own box alone; and that is read off the clean world, where
            # nothing a player brought can pass for the piece's own.
            own = frozenset().union(*(clean_kinds for _, _, clean_kinds in boxes))
            result.geode_exchanges += [(box, own, own) for box, _, _ in boxes]
    return result


def _exchange_boxes(
    pieces: Iterable[tuple[str, list[int]]],
    region: tuple[int, int],
    target_chunks: dict,
    clean_chunks: dict,
    palette: BlockPalette,
    air_id: int,
    kinds: Iterable[str],
    margin: tuple[int, int, int],
    extra_noise: np.ndarray | None = None,
) -> list[tuple[tuple[int, int, int, int, int, int], frozenset[str], frozenset[str]]]:
    """For every piece of one of `kinds`: its box and the kinds of block each world holds in it."""
    wanted = set(kinds)
    noise = natural_noise_lookup(palette)
    if extra_noise is not None:
        noise = noise | extra_noise
    names: dict[int, str] = {}

    def present(chunks: dict, origin: tuple[int, int, int], shape: tuple[int, int, int]) -> frozenset[str]:
        blocks = np.unique(assemble_tile(chunks, *origin, shape, air_id=air_id))
        found = set()
        for block_id in blocks.tolist():
            if block_id < noise.size and noise[block_id]:
                continue
            if block_id not in names:
                names[block_id] = material_kind(str(palette.id_to_block.get(block_id, "")))
            found.add(names[block_id])
        return frozenset(found)

    exchanges = []
    world_x0, world_z0 = region[0] * REGION_SIZE, region[1] * REGION_SIZE
    for kind, bbox in pieces:
        if kind not in wanted:
            continue
        x0 = max(bbox[0] - world_x0 - margin[0], 0)
        x1 = min(bbox[3] - world_x0 + margin[0] + 1, REGION_SIZE)
        z0 = max(bbox[2] - world_z0 - margin[2], 0)
        z1 = min(bbox[5] - world_z0 + margin[2] + 1, REGION_SIZE)
        y0, y1 = bbox[1] - margin[1], bbox[4] + margin[1] + 1
        if x0 >= x1 or z0 >= z1:
            continue
        shape = (x1 - x0, y1 - y0, z1 - z0)
        target_kinds = present(target_chunks, (x0, y0, z0), shape)
        clean_kinds = present(clean_chunks, (x0, y0, z0), shape)
        if target_kinds or clean_kinds:
            exchanges.append(((x0, y0, z0, x1, y1, z1), target_kinds, clean_kinds))
    return exchanges


def _clear_structure_exchanges(
    result: np.ndarray,
    target: np.ndarray,
    clean: np.ndarray,
    palette: BlockPalette,
    noise: np.ndarray,
    exchanges: list[tuple[tuple[int, int, int, int, int, int], frozenset[str], frozenset[str]]],
    y_start: int,
) -> None:
    """Take out of `result` the voxels where a structure's own materials changed places."""
    kind_ids: dict[str, int] = {}
    kind_of = np.zeros(noise.size, dtype=np.int32)
    for block_id, raw in palette.id_to_block.items():
        kind_of[int(block_id)] = kind_ids.setdefault(material_kind(str(raw)), len(kind_ids))
    for (x0, y0, z0, x1, y1, z1), target_kinds, clean_kinds in exchanges:
        ya, yb = max(y0 - y_start, 0), min(y1 - y_start, result.shape[1])
        if ya >= yb:
            continue
        box = np.s_[x0:x1, ya:yb, z0:z1]
        found = result[box]
        if not found.any():
            continue
        target_box, clean_box = target[box], clean[box]
        in_clean = np.isin(kind_of[target_box], [kind_ids[k] for k in clean_kinds if k in kind_ids])
        in_target = np.isin(kind_of[clean_box], [kind_ids[k] for k in target_kinds if k in kind_ids])
        found &= ~((noise[target_box] | in_clean) & (noise[clean_box] | in_target))


def significant_changes(
    target: np.ndarray,
    clean: np.ndarray,
    palette: BlockPalette,
    forest: np.ndarray | None = None,
    exchanges: list[tuple[tuple[int, int, int, int, int, int], frozenset[str], frozenset[str]]] | None = None,
    y_start: int = 0,
    target_forest: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Voxels where the target differs from the clean world in a way that is not natural noise.

    A difference between two natural blocks is noise, unless a stable terrain
    block stands where the other world is empty. Three exchanges the generator
    makes at other places in every generation are noise as well:

    - sculk in place of an ancient city block (`SCULK_PATCH_HOSTS`);
    - water in place of stable terrain within `LUSH_CONTEXT_RADIUS` blocks of a
      lush cave block of the clean world, the clay pools of lush caves;
    - a tree trunk in place of a natural block or of another trunk, where the
      clean world has leaves within `TREE_CONTEXT_RADIUS` columns: the trees of
      a forest. Felling and planting in a forest are waved through with it, and
      so is a log a player set down among trees with nothing else around it.

    The clean world decides where a lush cave or a forest is, so moss or leaves
    a player placed do not switch these rules on. Both look at the surroundings,
    so the verdict for a voxel near the edge of the arrays can differ from the
    verdict inside a larger array. `forest` is the `(X, Z)` plane of columns
    with foliage nearby, axis 1 of the arrays being Y; without it only the
    leaves inside `clean` are seen, which misses the crown of a tree whose foot
    is at the top of a Y window. `forest_columns` gives it for a whole region.

    `exchanges`, from `structure_exchanges`, adds a fourth: inside the box of a
    shipwreck, an ocean ruin, a ruined portal, or trail ruins, a difference is
    noise when the target block is natural or of a kind the clean world holds
    in that box, and the clean block is natural or of a kind the target world
    holds there. A plank where the clean wreck has water is the generator's; a
    torch on the wreck is a player's. A player's own planks inside such a box
    go unseen with it. The arrays must then start at the corner of the region
    in X and Z, and `y_start` is the world Y of their first layer.

    Leaves and mushroom blocks are natural noise by name, with two exceptions
    since rules 4. Leaves the game marks as set by hand (`is_placed_foliage`)
    are a player's wherever they differ from the clean world: a hedge maze, the
    crown of a built tree, also in the middle of a forest. And a mushroom block
    that appeared in empty space with no mushroom block of the clean world within
    `MUSHROOM_CONTEXT_RADIUS` columns was put there, like the floor of mushroom
    stem in a castle; near a huge mushroom of the clean world it stays noise.
    Dripstone standing where the other world is empty, or the reverse, is noise
    within `DRIPSTONE_CONTEXT_RADIUS` blocks of the clean world's dripstone.

    A fifth needs nothing passed in: obsidian, cobblestone, or stone where the
    other world has lava, or where it is empty with lava beside or above and
    water within `WATER_REACH` blocks, is what lava turns into, in a world whose
    fluids have been running.

    Two more come with the result of `structure_exchanges`, which knows where
    the region holds blocks no player can place. Near a budding amethyst
    (`GEODE_CONTEXT_RADIUS` columns, `GEODE_CONTEXT_HEIGHT` blocks above and
    below) a difference between geode materials, natural blocks, and empty
    space is the geode coming out differently, also where rock gave way to its
    hollow, and inside the box of a mineshaft or trial chamber piece there the
    piece's own materials may change places with the geode's. Around a spawner
    (`SPAWNER_ROOM_RADIUS` columns) cobblestone, mossy cobblestone, a chest, and
    the spawner itself in place of natural blocks are a dungeon that the other
    world lacks or has elsewhere. A torch, a plank outside a piece box, or a
    hopper there stays a player's.
    """
    noise = natural_noise_lookup(palette)
    stable = _name_lookup(palette, is_stable_terrain)

    def named(names: set[str]) -> np.ndarray:
        return _named_lookup(palette, names)

    empty = named(EMPTY_BLOCKS)
    sculk, sculk_host = named({"sculk"}), named(SCULK_PATCH_HOSTS)
    water = named({"water"})
    trunk = _name_lookup(palette, is_natural_trunk) & ~noise
    rock = _name_lookup(
        palette,
        lambda raw: (
            raw.split("[", 1)[0].removeprefix("minecraft:") in UNDERGROUND_ROCK_BASES
            or raw.split("[", 1)[0].endswith("_ore")
        ),
    )
    base_of = _base_id_lookup(palette)
    # Only the differing voxels are classified: they are a few percent of a region.
    differs = target != clean
    target_ids, clean_ids = target[differs], clean[differs]
    base_diff_ids = base_of[target_ids] != base_of[clean_ids]
    both_natural = noise[target_ids] & noise[clean_ids]
    moved_terrain = (empty[target_ids] & stable[clean_ids]) | (empty[clean_ids] & stable[target_ids])
    sculk_patch = (sculk[target_ids] & sculk_host[clean_ids]) | (sculk[clean_ids] & sculk_host[target_ids])
    pool = (water[target_ids] & stable[clean_ids]) | (water[clean_ids] & stable[target_ids])
    if pool.any():
        lush = named(LUSH_CAVE_MARKERS)[clean].astype(np.uint8)
        near_lush = ndimage.maximum_filter(lush, size=2 * LUSH_CONTEXT_RADIUS + 1, mode="constant", cval=0)
        pool &= near_lush[differs] > 0
    # Natural trees never replace underground rock (stone/deepslate/ores) and never generate
    # crafted *_wood/*_hyphae blocks. A trunk standing in `target` (`tree_target`) is only a
    # regenerated wild tree when `clean` has a forest there AND (when `target_forest` is given)
    # `target` actually has wild (non-persistent) leaves nearby; logs that merely disappeared
    # (`tree_removed`) stay noise inside the clean forest.
    tree_target = trunk[target_ids] & ((noise[clean_ids] & ~rock[clean_ids]) | trunk[clean_ids])
    tree_removed = trunk[clean_ids] & ~trunk[target_ids] & (noise[target_ids] & ~rock[target_ids])
    tree = tree_target | tree_removed
    if tree.any() and target.ndim == 3:
        xs_t = ys_t = zs_t = wy_t = None
        if isinstance(forest, tuple):
            f_lo = forest[0][:target.shape[0], :target.shape[2]]
            f_hi = forest[1][:target.shape[0], :target.shape[2]]
            xs_t, ys_t, zs_t = np.nonzero(differs)
            wy_t = ys_t + y_start
            in_clean_forest = (wy_t >= f_lo[xs_t, zs_t].astype(np.int32)) & (wy_t <= f_hi[xs_t, zs_t].astype(np.int32))
        else:
            if forest is None:
                forest = _near_columns(
                    (_name_lookup(palette, _is_foliage) | named(LUSH_CAVE_MARKERS))[clean].any(axis=1), TREE_CONTEXT_RADIUS
                )
            in_clean_forest = np.broadcast_to(forest[:target.shape[0], None, :target.shape[2]], differs.shape)[differs]
        tree_target &= in_clean_forest
        tree_removed &= in_clean_forest
        if tree_target.any() and target_forest is not None:
            if isinstance(target_forest, tuple):
                tf_lo = target_forest[0][:target.shape[0], :target.shape[2]]
                tf_hi = target_forest[1][:target.shape[0], :target.shape[2]]
                if xs_t is None:
                    xs_t, ys_t, zs_t = np.nonzero(differs)
                    wy_t = ys_t + y_start
                in_target_wild = (wy_t >= tf_lo[xs_t, zs_t].astype(np.int32)) & (wy_t <= tf_hi[xs_t, zs_t].astype(np.int32))
            else:
                in_target_wild = np.broadcast_to(
                    target_forest[:target.shape[0], None, :target.shape[2]], differs.shape
                )[differs]
            tree_target &= in_target_wild
        tree = tree_target | tree_removed
    else:
        tree_target[:] = False
        tree_removed[:] = False
        tree[:] = False
    # Leaves set by hand, mushroom blocks and coral outside their clean habitat (on any change,
    # including underground builds replacing stone), gradient blocks (gravel, sand) in air outside
    # their habitat, and biome-specific exotic terrain blocks replacing air or rock outside their
    # clean-world habitat.
    leafed = _name_lookup(palette, is_placed_foliage)[target_ids]
    mushroom = named(MUSHROOM_BLOCKS)
    capped = mushroom[target_ids] & base_diff_ids
    if capped.any() and target.ndim == 3:
        clean_mush = mushroom[clean].any(axis=1)
        if clean_mush.any():
            capped &= ~np.broadcast_to(
                _near_columns(clean_mush, MUSHROOM_CONTEXT_RADIUS)[:, None, :], differs.shape
            )[differs]
    else:
        capped[:] = False
    coral = _name_lookup(palette, lambda raw: "coral" in raw.split("[", 1)[0])
    coraled = coral[target_ids] & base_diff_ids
    if coraled.any() and target.ndim == 3:
        clean_coral = coral[clean].any(axis=1)
        if clean_coral.any():
            coraled &= ~np.broadcast_to(
                _near_columns(clean_coral, CORAL_CONTEXT_RADIUS)[:, None, :], differs.shape
            )[differs]
    else:
        coraled[:] = False
    air = named(AIR_BLOCKS)
    graded = np.zeros(target_ids.shape, dtype=bool)
    if target.ndim == 3:
        for placed_names, habitat_names in GRADIENT_FAMILIES:
            cand = named(placed_names)[target_ids] & air[clean_ids]
            if cand.any():
                habitat = named(habitat_names)[clean].any(axis=1)
                if habitat.any():
                    cand &= ~np.broadcast_to(
                        _near_columns(habitat, GRADIENT_CONTEXT_RADIUS)[:, None, :], differs.shape
                    )[differs]
                graded |= cand
        for placed_names, habitat_names in EXOTIC_TERRAIN_FAMILIES:
            cand = named(placed_names)[target_ids] & base_diff_ids
            if cand.any():
                habitat = named(habitat_names)[clean].any(axis=1)
                if habitat.any():
                    cand &= ~np.broadcast_to(
                        _near_columns(habitat, EXOTIC_CONTEXT_RADIUS)[:, None, :], differs.shape
                    )[differs]
                graded |= cand
    planted = leafed | capped | coraled | graded
    # Dripstone that one world has and the other lacks, beside the clean world's dripstone.
    # Never suppress explicitly planted player materials (calcite, placed leaves, coral, mushrooms)
    # that replaced a clean-world dripstone block.
    dripstone = named(DRIPSTONE_BLOCKS)
    dripped = (dripstone[target_ids] & (empty[clean_ids] | noise[clean_ids])) | (
        dripstone[clean_ids] & (empty[target_ids] | noise[target_ids])
    )
    dripped &= ~planted
    if dripped.any() and target.ndim == 3:
        near_dripstone = ndimage.maximum_filter(
            dripstone[clean].astype(np.uint8), size=2 * DRIPSTONE_CONTEXT_RADIUS + 1, mode="constant", cval=0
        )
        dripped &= near_dripstone[differs] > 0
    else:
        dripped[:] = False
    # What lava turned into: in place of the lava itself, or where it flowed to and met water.
    product, lava = named(LAVA_PRODUCTS), named({"lava"})
    cooled = (product[target_ids] & lava[clean_ids]) | (product[clean_ids] & lava[target_ids])
    flowed = (product[target_ids] & empty[clean_ids] & ~lava[clean_ids]) | (
        product[clean_ids] & empty[target_ids] & ~lava[target_ids]
    )
    if flowed.any() and target.ndim == 3:
        flowed &= _lava_met_water(lava[target] | lava[clean], water[target] | water[clean])[differs]
    else:
        flowed[:] = False

    markers = exchanges if isinstance(exchanges, StructureExchanges) and target.ndim == 3 else None
    marked = np.zeros(target_ids.shape, dtype=bool)
    near_geode = None
    if markers is not None:
        xs, ys, zs = np.nonzero(differs)
        world_y = ys + y_start
        if markers.geode is not None:
            lo, hi = (plane[:target.shape[0], :target.shape[2]] for plane in markers.geode)
            geode_side = noise | named(GEODE_MATERIALS)
            marked |= (
                (world_y >= lo[xs, zs].astype(np.int32) - GEODE_CONTEXT_HEIGHT)
                & (world_y <= hi[xs, zs].astype(np.int32) + GEODE_CONTEXT_HEIGHT)
                & geode_side[target_ids] & geode_side[clean_ids]
            )
            near_geode = (lo, hi)
        if markers.spawner is not None:
            lo, hi = (plane[:target.shape[0], :target.shape[2]] for plane in markers.spawner)
            room_side = noise | named(SPAWNER_ROOM_MATERIALS)
            marked |= (
                (world_y >= lo[xs, zs].astype(np.int32) - SPAWNER_ROOM_BELOW)
                & (world_y <= hi[xs, zs].astype(np.int32) + SPAWNER_ROOM_ABOVE)
                & room_side[target_ids] & room_side[clean_ids]
            )

    result = np.zeros(differs.shape, dtype=bool)
    result[differs] = (
        (~both_natural | (moved_terrain & ~pool) | planted)
        & ~sculk_patch & ~tree & ~cooled & ~flowed & ~marked & ~dripped
    )
    if exchanges:
        _clear_structure_exchanges(result, target, clean, palette, noise, exchanges, y_start)
    if markers is not None and markers.portal_apron_boxes and result.any():
        portal_mat = named(set(RUINED_PORTAL_SPREAD_MATERIALS))
        for x0, y0, z0, x1, y1, z1 in markers.portal_apron_boxes:
            ya, yb = max(y0 - y_start, 0), min(y1 - y_start, result.shape[1])
            if ya >= yb:
                continue
            box = np.s_[x0:x1, ya:yb, z0:z1]
            found = result[box]
            if not found.any():
                continue
            t_box, c_box = target[box], clean[box]
            is_portal_t, is_portal_c = portal_mat[t_box], portal_mat[c_box]
            found &= ~((is_portal_t | is_portal_c) & (noise[t_box] | is_portal_t) & (noise[c_box] | is_portal_c))
    if markers is not None and markers.geode_exchanges and near_geode is not None and result.any():
        # A mineshaft or a trial chamber that a geode cuts: judged like a wreck, but only beside the geode.
        cleared = result.copy()
        _clear_structure_exchanges(
            cleared, target, clean, palette, noise | named(GEODE_MATERIALS), markers.geode_exchanges, y_start
        )
        lo, hi = near_geode
        heights = (y_start + np.arange(target.shape[1], dtype=np.int32))[None, :, None]
        beside = (heights >= lo[:, None, :].astype(np.int32) - GEODE_CONTEXT_HEIGHT) & (
            heights <= hi[:, None, :].astype(np.int32) + GEODE_CONTEXT_HEIGHT
        )
        result = np.where(beside, cleared, result)
    # Rescue player-built logs/pillars/beams that happened to stand near surviving wild leaves:
    # horizontal logs directly touching any confirmed player block, or vertical logs touching >=2
    # confirmed player blocks (2 passes), without ever promoting a wild tree beside a single plank.
    if target.ndim == 3 and tree_target.any() and result.any():
        tree_target_full = np.zeros(differs.shape, dtype=bool)
        tree_target_full[differs] = tree_target
        horiz_trunk = _name_lookup(palette, is_horizontal_trunk)
        cand_logs = tree_target_full & ~result
        for _ in range(2):
            if not cand_logs.any():
                break
            confirmed_logs = result & ~empty[target]
            if not confirmed_logs.any():
                break
            pl_nbrs_logs = _face_neighbor_count(confirmed_logs)
            rescued_logs = (cand_logs & horiz_trunk[target] & (pl_nbrs_logs >= 1)) | (cand_logs & (pl_nbrs_logs >= 2))
            if not rescued_logs.any():
                break
            if exchanges:
                _clear_structure_exchanges(rescued_logs, target, clean, palette, noise, exchanges, y_start)
            result |= rescued_logs
            cand_logs &= ~rescued_logs
    # Natural-to-natural terrain swaps standing inside player-excavated space (e.g. stone -> diorite
    # or stone -> deepslate walls/arches/spires built inside a dug-out cavern or sculpted hill).
    # Computed after structure/geode/dripstone/lava suppressions so dug mineshafts or caves never
    # trigger it.
    if target.ndim == 3 and result.any():
        dug = result & air[target] & stable[clean]
        falling = named({"gravel", "sand", "red_sand"})
        solid_natural = stable | falling
        dug_any = dug | (air[target] & falling[clean])
        if dug_any.any():
            suppressed = np.zeros(differs.shape, dtype=bool)
            suppressed[differs] = sculk_patch | tree | cooled | flowed | marked | dripped
            swap = ~result & differs & ~suppressed & stable[target] & solid_natural[clean] & (base_of[target] != base_of[clean])
            same_stable = ~result & ~differs & stable[target]
            confirmed_init = result & ~empty[target]
            if swap.any() or (same_stable.any() and confirmed_init.any()):
                dug_nbrs = _face_neighbor_count(dug_any)
                opp_dug = np.zeros_like(dug)
                opp_dug[1:-1, :, :] |= dug[:-2, :, :] & dug[2:, :, :]
                opp_dug[:, 1:-1, :] |= dug[:, :-2, :] & dug[:, 2:, :]
                opp_dug[:, :, 1:-1] |= dug[:, :, :-2] & dug[:, :, 2:]
                opp_dug_any = np.zeros_like(dug_any)
                opp_dug_any[1:-1, :, :] |= dug_any[:-2, :, :] & dug_any[2:, :, :]
                opp_dug_any[:, 1:-1, :] |= dug_any[:, :-2, :] & dug_any[:, 2:, :]
                opp_dug_any[:, :, 1:-1] |= dug_any[:, :, :-2] & dug_any[:, :, 2:]
                if swap.any():
                    excavated = swap & opp_dug
                    if confirmed_init.any():
                        cand_opp = swap & ~excavated & opp_dug_any
                        if cand_opp.any():
                            excavated |= _near_mask_bbox(confirmed_init, cand_opp, EXCAVATED_SWAP_PLAYER_RADIUS)
                        cand_dug2 = swap & ~excavated & (dug_nbrs >= 2)
                        if cand_dug2.any():
                            excavated |= _near_mask_bbox(confirmed_init, cand_dug2, EXCAVATED_SWAP_PLAYER_RADIUS)
                        cand_inlaid = swap & ~excavated & (dug_nbrs >= 1)
                        if cand_inlaid.any():
                            pl_nbrs = _face_neighbor_count(confirmed_init)
                            excavated |= cand_inlaid & (pl_nbrs >= 2)
                    if excavated.any():
                        if exchanges:
                            _clear_structure_exchanges(excavated, target, clean, palette, noise, exchanges, y_start)
                        result |= excavated
                # Carved-in-place / coincident-material walls: when a player excavates a cavern or cliff
                # and builds a diorite/stone/deepslate wall overlapping a natural vein of the same block
                # (`target == clean`), promote unchanged terrain blocks directly embedded inside the
                # player's excavated wall (2 passes to bridge 2-3 block patches cleanly, while never
                # leaking into flat cave walls or quarries where confirmed player blocks are absent).
                if same_stable.any() and (result & ~empty[target]).any():
                    for _ in range(2):
                        confirmed = result & ~empty[target]
                        pl_nbrs_same = _face_neighbor_count(confirmed)
                        cand_opp = same_stable & opp_dug_any
                        promoted = (
                            (same_stable & (dug_nbrs >= 2) & (pl_nbrs_same >= 1))
                            | (same_stable & (dug_nbrs >= 1) & (pl_nbrs_same >= 2))
                            | (same_stable & (pl_nbrs_same >= 4))
                        )
                        if cand_opp.any():
                            promoted |= _near_mask_bbox(confirmed, cand_opp, EXCAVATED_SWAP_PLAYER_RADIUS)
                        if not promoted.any():
                            break
                        if exchanges:
                            _clear_structure_exchanges(promoted, target, clean, palette, noise, exchanges, y_start)
                        result |= promoted
                        same_stable &= ~promoted
    # Decorative blocks (vines, glow lichen, bee nests, moss carpet, sea pickles, cobwebs, etc.)
    # directly attached to confirmed player blocks (even inside their natural biome/habitat),
    # plus downward hanging vines draped from confirmed player blocks.
    if target.ndim == 3 and result.any():
        decor = named(ATTACHED_DECORATIVE_BASES)
        cand_decor = differs & ~result & decor[target] & (base_of[target] != base_of[clean])
        if cand_decor.any():
            suppressed_env = np.zeros(differs.shape, dtype=bool)
            suppressed_env[differs] = sculk_patch | cooled | flowed | marked | dripped
            cand_decor &= ~suppressed_env
        if cand_decor.any():
            confirmed_decor = result & ~empty[target]
            if confirmed_decor.any():
                pl_nbrs_decor = _face_neighbor_count(confirmed_decor)
                attached = cand_decor & (pl_nbrs_decor >= 1)
                if attached.any():
                    if exchanges:
                        _clear_structure_exchanges(attached, target, clean, palette, noise, exchanges, y_start)
                    result |= attached
                hanging = cand_decor & ~result & named(HANGING_DECORATIVE_BASES)[target]
                if hanging.any() and result.shape[1] > 1:
                    for _ in range(4):
                        above_pl = np.zeros_like(hanging)
                        above_pl[:, :-1, :] = (result & ~empty[target])[:, 1:, :]
                        draped = hanging & above_pl
                        if not draped.any():
                            break
                        if exchanges:
                            _clear_structure_exchanges(draped, target, clean, palette, noise, exchanges, y_start)
                        result |= draped
                        hanging &= ~draped
    return result


def _lava_met_water(lava: np.ndarray, water: np.ndarray) -> np.ndarray:
    """Voxels that lava can flow to and that have water near: `(X, Y, Z)` bool, axis 1 being Y.

    Lava within `LAVA_REACH` columns that lies no more than `LAVA_BELOW` blocks
    lower and no more than `LAVA_ABOVE` blocks higher, since it falls; water
    within `WATER_REACH` blocks in every direction.
    """
    reach = ndimage.maximum_filter(
        lava.astype(np.uint8), size=(2 * LAVA_REACH + 1, 1, 2 * LAVA_REACH + 1), mode="constant", cval=0
    )
    # Any lava from LAVA_BELOW under a voxel to LAVA_ABOVE over it, by a running count along Y.
    count = np.concatenate([np.zeros_like(reach[:, :1, :], dtype=np.int32), np.cumsum(reach, axis=1, dtype=np.int32)], axis=1)
    height = lava.shape[1]
    top = np.minimum(np.arange(height) + LAVA_ABOVE + 1, height)
    bottom = np.maximum(np.arange(height) - LAVA_BELOW, 0)
    near_lava = (count[:, top, :] - count[:, bottom, :]) > 0
    if not near_lava.any():
        return near_lava
    near_water = ndimage.maximum_filter(water.astype(np.uint8), size=2 * WATER_REACH + 1, mode="constant", cval=0) > 0
    return near_lava & near_water


def structure_kind(structure_id: str) -> str:
    """`minecraft:village_plains` and `minecraft:village_taiga` are both `village`."""
    name = structure_id.removeprefix("minecraft:")
    # `abandoned_camp_<biome>` since 26.3: one structure id per biome the camp stands in.
    for prefix in ("village", "ruined_portal", "ocean_ruin", "shipwreck", "mineshaft", "abandoned_camp"):
        if name.startswith(prefix):
            return prefix
    return name


def read_structure_starts(region_path: str | Path) -> list[dict]:
    """Structures that start in one region file, with the bounding box of every piece."""
    region_path = Path(region_path)
    data = region_path.read_bytes()
    structures: list[dict] = []
    if len(data) < 8192:
        return structures

    for index in range(CHUNKS_PER_REGION * CHUNKS_PER_REGION):
        location = struct.unpack_from(">I", data, 4 * index)[0]
        if location == 0:
            continue
        offset = (location >> 8) * 4096
        if offset + 5 > len(data):
            continue
        length = struct.unpack_from(">I", data, offset)[0]
        compression = data[offset + 4]
        body = data[offset + 5: offset + 4 + length]
        try:
            if compression == 2:
                chunk = zlib.decompress(body)
            elif compression == 1:
                chunk = gzip.decompress(body)
            else:
                continue
        except Exception:
            continue
        # Parsing a chunk is slow and most chunks start no structure.
        if b"Children" not in chunk:
            continue

        root = nbtlib.File.parse(BytesIO(chunk))
        if "" in root:
            root = root[""]
        starts = (root.get("structures") or {}).get("starts") or {}
        for key, start in starts.items():
            pieces = []
            for child in start.get("Children") or []:
                bbox = [int(value) for value in child.get("BB", [])]
                if len(bbox) != 6:
                    continue
                element = child.get("pool_element") or {}
                template = element.get("location") or child.get("Template") or child.get("id") or "unknown"
                pieces.append({"template": str(template), "bbox": bbox})
            if pieces:
                structures.append({
                    "region": region_path.stem,
                    "id": str(start.get("id", key)),
                    "pieces": pieces,
                })
    return structures


def index_world_structures(world_dir: str | Path, workers: int = 1) -> list[dict]:
    """Every structure start of a world. Takes seconds per hundred regions with a few workers."""
    region_files = sorted(str(path) for path in (overworld_region_dir(Path(world_dir))).glob("r.*.*.mca"))
    structures: list[dict] = []
    if workers <= 1 or len(region_files) <= 1:
        for path in region_files:
            structures.extend(read_structure_starts(path))
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(workers, len(region_files))) as pool:
            for found in pool.map(read_structure_starts, region_files, chunksize=4):
                structures.extend(found)
    return structures


def save_structure_index(structures: list[dict], path: str | Path, world_dir: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "format": STRUCTURE_INDEX_FORMAT,
        "world_dir": str(world_dir),
        "structures": structures,
    }))


def load_structure_index(path: str | Path) -> list[dict]:
    root = json.loads(Path(path).read_text())
    if not isinstance(root, dict) or root.get("format") != STRUCTURE_INDEX_FORMAT:
        raise ValueError(f"{path} is not a {STRUCTURE_INDEX_FORMAT} file")
    return list(root["structures"])


def pieces_by_region(structures: Iterable[dict]) -> dict[tuple[int, int], list[tuple[str, list[int]]]]:
    """`(kind, bbox)` of every piece, listed under each region its box reaches into."""
    result: dict[tuple[int, int], list[tuple[str, list[int]]]] = {}
    for structure in structures:
        kind = structure_kind(str(structure["id"]))
        for piece in structure["pieces"]:
            bbox = piece["bbox"]
            for rx in range(bbox[0] // REGION_SIZE, bbox[3] // REGION_SIZE + 1):
                for rz in range(bbox[2] // REGION_SIZE, bbox[5] // REGION_SIZE + 1):
                    result.setdefault((rx, rz), []).append((kind, bbox))
    return result


def structure_cover_planes(
    pieces: list[tuple[str, list[int]]],
    region: tuple[int, int],
    y_starts: list[int],
    window_height: int,
) -> tuple[np.ndarray, list[str]]:
    """Piece boxes of one region as `(windows, 512, 512)` planes of kind ids.

    A column is covered in a Y window when the box of a generated piece stands
    on it and reaches into that window. 0 means no piece, and `kinds[id - 1]`
    names the structure otherwise; where boxes of different kinds overlap, the
    alphabetically later kind is kept.

    This reads nothing but the record the world keeps of its own generation,
    so it is available for any world, with or without a clean copy.
    """
    kinds = sorted({kind for kind, _ in pieces})
    planes = np.zeros((len(y_starts), REGION_SIZE, REGION_SIZE), dtype=np.int16)
    world_x0 = region[0] * REGION_SIZE
    world_z0 = region[1] * REGION_SIZE
    for kind, bbox in sorted(pieces, key=lambda piece: piece[0]):
        x0, x1 = max(bbox[0] - world_x0, 0), min(bbox[3] - world_x0, REGION_SIZE - 1)
        z0, z1 = max(bbox[2] - world_z0, 0), min(bbox[5] - world_z0, REGION_SIZE - 1)
        if x0 > x1 or z0 > z1:
            continue
        kind_id = kinds.index(kind) + 1
        for window_index, y_start in enumerate(y_starts):
            if bbox[1] < y_start + window_height and bbox[4] >= y_start:
                planes[window_index, x0:x1 + 1, z0:z1 + 1] = kind_id
    return planes, kinds


def filter_region_entries(
    entries: list[dict],
    region: tuple[int, int],
    pieces: list[tuple[str, list[int]]],
    significant: np.ndarray,
    clean_structure_blocks: np.ndarray,
    y_min: int = -64,
    window_height: int = 64,
    max_changed_voxels: int = 4,
    max_changed_ratio: float = 0.02,
    min_columns: int = 16,
    drop_unchanged: bool = False,
    changed_columns: np.ndarray | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """Take untouched generated structures out of the proposals of one region.

    Args:
        entries: proposal JSON records of the region.
        pieces: `(kind, [x0, y0, z0, x1, y1, z1])` in world coordinates, inclusive.
        significant: `(512, height, 512)` bool in `(X, Y, Z)` order, True where
            the target differs from the clean world and not both blocks are
            natural noise. `height` starts at `y_min`.
        clean_structure_blocks: same shape, True where the clean world holds a
            block that is not natural noise. It scales the tolerance of a piece.
        drop_unchanged: also remove a proposal when none of its columns holds a
            significant change in the windows it occupies. Whatever stands
            there, no player made it: a geode, an ore vein, a dungeon. A build
            made only of sand, gravel, ice, snow, plants, or fluids looks the
            same to this rule and goes too.
        changed_columns: `(windows, 512, 512)` bool, True where a column differs
            from the clean world at all in that window. Only used to record how
            much natural noise a proposal removed as unchanged holds.

    A column is judged per Y window of `window_height` blocks, the unit a BEV
    model predicts in. A piece that crosses a region border is judged by the
    part inside this region.

    Returns the proposals that remain, the removed parts as proposals of their
    own, and statistics.
    """
    height = significant.shape[1]
    windows = height // window_height
    world_x0 = region[0] * REGION_SIZE
    world_z0 = region[1] * REGION_SIZE

    intact_cover = np.zeros((windows, REGION_SIZE, REGION_SIZE), dtype=bool)
    modified_cover = np.zeros((windows, REGION_SIZE, REGION_SIZE), dtype=bool)
    kinds = sorted({kind for kind, _ in pieces})
    kind_cover = np.zeros((windows, REGION_SIZE, REGION_SIZE), dtype=np.int16)
    stats = {
        "pieces": 0,
        "by_kind": {kind: {"intact_pieces": 0, "modified_pieces": 0, "removed_columns": 0} for kind in kinds},
        "proposals": len(entries),
        "proposals_changed": 0,
        "proposals_removed": 0,
        "removed_columns": 0,
        "removed_voxels": 0,
        "kept_small_remainders": 0,
        "proposals_unchanged": 0,
        "unchanged_columns": 0,
    }

    for kind, bbox in pieces:
        x0, x1 = max(bbox[0] - world_x0, 0), min(bbox[3] - world_x0, REGION_SIZE - 1)
        z0, z1 = max(bbox[2] - world_z0, 0), min(bbox[5] - world_z0, REGION_SIZE - 1)
        y0, y1 = max(bbox[1] - y_min, 0), min(bbox[4] - y_min, height - 1)
        if x0 > x1 or z0 > z1 or y0 > y1:
            continue
        box = np.s_[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1]
        changed = int(significant[box].sum())
        allowed = max(max_changed_voxels, int(max_changed_ratio * int(clean_structure_blocks[box].sum())))
        intact = changed <= allowed
        stats["pieces"] += 1
        stats["by_kind"][kind]["intact_pieces" if intact else "modified_pieces"] += 1
        cover = intact_cover if intact else modified_cover
        for window in range(y0 // window_height, y1 // window_height + 1):
            cover[window, x0:x1 + 1, z0:z1 + 1] = True
            if intact:
                kind_cover[window, x0:x1 + 1, z0:z1 + 1] = kinds.index(kind) + 1

    significant_columns = np.stack([
        significant[:, window * window_height:(window + 1) * window_height, :].any(axis=1)
        for window in range(windows)
    ])
    drop = intact_cover & ~modified_cover & ~significant_columns
    kept: list[dict] = []
    removed: list[dict] = []
    if not drop.any() and not drop_unchanged:
        return list(entries), removed, stats

    for entry in entries:
        origin, dims = entry["origin"], entry["dimensions"]
        width, mask_height, length = int(dims["width"]), int(dims["height"]), int(dims["length"])
        mask = decode_mask_bits_fast(str(entry["mask_bits_base64"]), (width, mask_height, length))
        local_x = int(origin["x"]) - world_x0
        local_y = int(origin["y"]) - y_min
        local_z = int(origin["z"]) - world_z0
        # Only the part of the mask inside this region can be judged.
        a0, a1 = max(-local_x, 0), min(REGION_SIZE - local_x, width)
        b0, b1 = max(-local_z, 0), min(REGION_SIZE - local_z, length)
        taken = np.zeros(mask.shape, dtype=bool)
        taken_kinds: dict[str, int] = {}
        if a0 < a1 and b0 < b1:
            for window in range(max(local_y, 0) // window_height, min(local_y + mask_height - 1, height - 1) // window_height + 1):
                c0 = max(window * window_height - local_y, 0)
                c1 = min((window + 1) * window_height - local_y, mask_height)
                if c0 >= c1:
                    continue
                plane = np.s_[local_x + a0:local_x + a1, local_z + b0:local_z + b1]
                columns = drop[window][plane] & mask[a0:a1, c0:c1, b0:b1].any(axis=1)
                if not columns.any():
                    continue
                taken[a0:a1, c0:c1, b0:b1] |= mask[a0:a1, c0:c1, b0:b1] & columns[:, None, :]
                for kind_id in np.unique(kind_cover[window][plane][columns]):
                    if kind_id > 0:
                        name = kinds[int(kind_id) - 1]
                        taken_kinds[name] = taken_kinds.get(name, 0) + int(
                            (columns & (kind_cover[window][plane] == kind_id)).sum()
                        )
        rest = mask & ~taken
        rest_columns = int(rest.any(axis=1).sum())
        local_origin = (local_x, local_y, local_z)
        rest_changed = rest_columns > 0 and _column_windows(rest, local_origin, significant_columns, window_height)[0] > 0
        unchanged = drop_unchanged and rest_columns > 0 and not rest_changed
        if not taken.any() and not unchanged:
            kept.append(entry)
            continue

        note: dict = {}
        if taken.any():
            if 0 < rest_columns < min_columns and not rest_changed:
                # What is left is a rim around the removed structure, too small to be a proposal.
                taken = mask
                rest = np.zeros(mask.shape, dtype=bool)
                rest_columns = 0
                unchanged = False
            elif 0 < rest_columns < min_columns:
                stats["kept_small_remainders"] += 1

            removed_columns = int(taken.any(axis=1).sum())
            stats["removed_columns"] += removed_columns
            stats["removed_voxels"] += int(taken.sum())
            for name, count in taken_kinds.items():
                stats["by_kind"][name]["removed_columns"] += count
            note = {"removed_columns": removed_columns, "removed_voxels": int(taken.sum()), "kinds": taken_kinds}
            removed.append(_with_mask(
                entry, taken, entry_id=f"{entry['id']}-generated", tags=["generated_structure"], note=note,
            ))

        if unchanged:
            # Nothing in what is left differs from the clean world in a way a player could have caused.
            _, column_windows = _column_windows(rest, local_origin, significant_columns, window_height)
            unchanged_note = {"reason": "no_significant_change", "columns": rest_columns, "column_windows": column_windows}
            if changed_columns is not None:
                unchanged_note["changed_column_windows"] = _column_windows(
                    rest, local_origin, changed_columns, window_height
                )[0]
            stats["proposals_unchanged"] += 1
            stats["unchanged_columns"] += rest_columns
            removed.append(_with_mask(
                entry, rest, entry_id=f"{entry['id']}-unchanged", tags=["no_change"], note=unchanged_note,
            ))
        elif rest_columns == 0:
            stats["proposals_removed"] += 1
        else:
            stats["proposals_changed"] += 1
            kept.append(_with_mask(entry, rest, entry_id=str(entry["id"]), tags=[], note=note))
    return kept, removed, stats


def _column_windows(
    mask: np.ndarray,
    local_origin: tuple[int, int, int],
    planes: np.ndarray,
    window_height: int,
) -> tuple[int, int]:
    """Count the `(column, Y window)` pairs a mask occupies: those flagged in `planes`, and all of them.

    `planes` is `(windows, 512, 512)`. A part of the mask outside the region
    cannot be judged, so each of its pairs counts as flagged.
    """
    local_x, local_y, local_z = local_origin
    width, mask_height, length = mask.shape
    windows = planes.shape[0]
    a0, a1 = max(-local_x, 0), min(planes.shape[1] - local_x, width)
    b0, b1 = max(-local_z, 0), min(planes.shape[2] - local_z, length)
    flagged = total = 0
    for window in range(local_y // window_height, (local_y + mask_height - 1) // window_height + 1):
        c0 = max(window * window_height - local_y, 0)
        c1 = min((window + 1) * window_height - local_y, mask_height)
        if c0 >= c1:
            continue
        columns = mask[:, c0:c1, :].any(axis=1)
        count = int(columns.sum())
        total += count
        if not 0 <= window < windows or a0 >= a1 or b0 >= b1:
            flagged += count
            continue
        inside = columns[a0:a1, b0:b1]
        flagged += count - int(inside.sum())
        flagged += int((inside & planes[window][local_x + a0:local_x + a1, local_z + b0:local_z + b1]).sum())
    return flagged, total


def _with_mask(entry: dict, mask: np.ndarray, entry_id: str, tags: list[str], note: dict) -> dict:
    """A copy of a proposal record holding another mask of the same box, cropped to its content."""
    cropped, (off_x, off_y, off_z) = crop_mask(mask)
    origin = entry["origin"]
    result = dict(entry)
    result["id"] = entry_id
    result["origin"] = {
        "x": int(origin["x"]) + off_x,
        "y": int(origin["y"]) + off_y,
        "z": int(origin["z"]) + off_z,
    }
    result["dimensions"] = {"width": cropped.shape[0], "height": cropped.shape[1], "length": cropped.shape[2]}
    result["included_blocks"] = int(cropped.sum())
    result["mask_bits_base64"] = encode_mask_bits(cropped)
    result["column_mask"] = build_column_mask(cropped)
    result["tags"] = list(entry.get("tags") or []) + tags
    stats = dict(entry.get("stats") or {})
    stats["structure_filter"] = note
    if "world_bounds" in stats:
        low = [result["origin"]["x"], result["origin"]["y"], result["origin"]["z"]]
        stats["world_bounds"] = {"min": low, "max": [low[i] + cropped.shape[i] - 1 for i in range(3)]}
    result["stats"] = stats
    return result


_WORKER: dict = {}


def _load_worker(palette_path: str) -> None:
    palette = BlockPalette.load(palette_path)
    _WORKER.clear()
    _WORKER.update({"palette": palette, "air_id": palette.get_or_add(BlockState("minecraft:air"))})


def _filter_region(task: dict) -> tuple[str, dict]:
    """Filter the proposals of one region and write the result. Runs in a worker process."""
    palette, air_id = _WORKER["palette"], _WORKER["air_id"]
    region = tuple(task["region"])
    source = Path(task["source"])
    entries = list(iter_proposal_entries(source))
    y_min, y_max, window_height = task["y_min"], task["y_max"], task["window_height"]
    height = y_max - y_min

    target_chunks = load_region_sections(task["target_region"], palette)
    clean_chunks = load_region_sections(task["clean_region"], palette)
    # Loading can grow the palette, so the tables are built afterwards.
    noise = natural_noise_lookup(palette)
    significant = np.zeros((REGION_SIZE, height, REGION_SIZE), dtype=bool)
    clean_structure_blocks = np.zeros((REGION_SIZE, height, REGION_SIZE), dtype=bool)
    changed_columns = np.zeros((height // window_height, REGION_SIZE, REGION_SIZE), dtype=bool)
    slab_shape = (REGION_SIZE, window_height, REGION_SIZE)
    forest = forest_ranges(clean_chunks, palette)
    target_forest = wild_forest_ranges(target_chunks, palette)
    exchanges = structure_exchanges(task["pieces"], region, target_chunks, clean_chunks, palette, air_id)
    for window, y_start in enumerate(range(y_min, y_max, window_height)):
        target = assemble_tile(target_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        clean = assemble_tile(clean_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        rows = np.s_[:, y_start - y_min:y_start - y_min + window_height, :]
        significant[rows] = significant_changes(
            target, clean, palette, forest, exchanges, y_start, target_forest=target_forest,
        )
        clean_structure_blocks[rows] = ~noise[clean]
        changed_columns[window] = (target != clean).any(axis=1)
    del target_chunks, clean_chunks

    kept, removed, stats = filter_region_entries(
        entries,
        region,
        task["pieces"],
        significant,
        clean_structure_blocks,
        y_min=y_min,
        window_height=window_height,
        max_changed_voxels=task["max_changed_voxels"],
        max_changed_ratio=task["max_changed_ratio"],
        min_columns=task["min_columns"],
        drop_unchanged=task["drop_unchanged"],
        changed_columns=changed_columns,
    )
    _write_entries(Path(task["output"]), kept)
    if task["removed_output"]:
        _write_entries(Path(task["removed_output"]), removed)
    return task["region_name"], stats


def _write_entries(path: Path, entries: list[dict]) -> None:
    tmp_path = path.with_suffix(".jsonl.tmp")
    with open(tmp_path, "w") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, separators=(",", ":")) + "\n")
    tmp_path.replace(path)


def _reaches(pieces: list[tuple[str, list[int]]], entries: list[dict]) -> bool:
    """True when a piece box overlaps the box of a proposal."""
    for entry in entries:
        origin, dims = entry["origin"], entry["dimensions"]
        x0, y0, z0 = int(origin["x"]), int(origin["y"]), int(origin["z"])
        x1, y1, z1 = x0 + int(dims["width"]) - 1, y0 + int(dims["height"]) - 1, z0 + int(dims["length"]) - 1
        for _, bbox in pieces:
            if bbox[0] <= x1 and bbox[3] >= x0 and bbox[1] <= y1 and bbox[4] >= y0 and bbox[2] <= z1 and bbox[5] >= z0:
                return True
    return False


def filter_generated_structures(
    proposals_dir: str | Path,
    target_world_dir: str | Path,
    clean_world_dir: str | Path,
    output_dir: str | Path,
    palette_path: str | Path,
    structures: list[dict] | None = None,
    removed_dir: str | Path | None = None,
    regions: Iterable[str] | None = None,
    y_min: int = -64,
    y_max: int = 320,
    window_height: int = 64,
    max_changed_voxels: int = 4,
    max_changed_ratio: float = 0.02,
    min_columns: int = 16,
    drop_unchanged: bool = False,
    workers: int = 1,
) -> dict:
    """Write a copy of a proposal directory without untouched generated structures.

    `structures` defaults to the structure starts of the target world. Regions
    whose proposals touch no piece box are copied as they are; regions without a
    clean region file are copied too and counted, since nothing can be judged
    there. `removed_dir` receives what was taken out, as proposals, so that the
    removed parts can be looked at in-game on their own.

    With `drop_unchanged`, a proposal that holds no significant change against
    the clean world is removed as well, whether or not a structure lies under
    it; see `filter_region_entries`. Every region with proposals is then
    compared with the clean world. The removed proposals carry the tag
    `no_change`; they are false positives by construction and can serve as hard
    negatives for training.
    """
    proposals_dir = Path(proposals_dir)
    target_world_dir = Path(target_world_dir)
    clean_world_dir = Path(clean_world_dir)
    output_dir = Path(output_dir)
    if output_dir.resolve() == proposals_dir.resolve():
        raise ValueError("output_dir must differ from proposals_dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    if removed_dir is not None:
        removed_dir = Path(removed_dir)
        removed_dir.mkdir(parents=True, exist_ok=True)
    if (y_max - y_min) % window_height:
        raise ValueError(f"Y range {y_min}..{y_max} is not a whole number of {window_height}-block windows")
    if structures is None:
        structures = index_world_structures(target_world_dir, workers=max(workers, 1))
    by_region = pieces_by_region(structures)

    files = sorted(proposals_dir.glob("r.*.*.jsonl"))
    if regions is not None:
        wanted = {name.removesuffix(".mca").removesuffix(".jsonl") for name in regions}
        files = [path for path in files if path.stem in wanted]
    if not files:
        raise ValueError(f"No proposal files under {proposals_dir}")

    tasks = []
    copied = 0
    missing_clean = 0
    for path in files:
        parts = path.stem.split(".")
        region = (int(parts[1]), int(parts[2]))
        pieces = by_region.get(region, [])
        target_region = overworld_region_dir(target_world_dir) / f"{path.stem}.mca"
        clean_region = overworld_region_dir(clean_world_dir) / f"{path.stem}.mca"
        entries = list(iter_proposal_entries(path)) if pieces or drop_unchanged else []
        needed = bool(entries) and (drop_unchanged or _reaches(pieces, entries))
        if not needed or not target_region.exists() or not clean_region.exists():
            if needed:
                missing_clean += 1
            shutil.copyfile(path, output_dir / path.name)
            if removed_dir is not None:
                (removed_dir / path.name).write_text("")
            copied += 1
            continue
        tasks.append({
            "region": region,
            "region_name": path.stem,
            "source": str(path),
            "output": str(output_dir / path.name),
            "removed_output": str(removed_dir / path.name) if removed_dir is not None else None,
            "target_region": str(target_region),
            "clean_region": str(clean_region),
            "pieces": pieces,
            "y_min": y_min,
            "y_max": y_max,
            "window_height": window_height,
            "max_changed_voxels": max_changed_voxels,
            "max_changed_ratio": max_changed_ratio,
            "min_columns": min_columns,
            "drop_unchanged": drop_unchanged,
        })

    print(
        f"Filtering generated structures in {len(tasks)} regions; {copied} copied unchanged"
        + (f" ({missing_clean} of them without a clean region to compare with)" if missing_clean else ""),
        flush=True,
    )
    per_region: dict[str, dict] = {}
    start_time = time.perf_counter()

    def record(done: int, region_name: str, stats: dict) -> None:
        per_region[region_name] = stats
        print(
            f"  [{done}/{len(tasks)}] {region_name}: {stats['removed_columns']} columns removed, "
            f"{stats['proposals_removed']} proposals gone, {stats['proposals_changed']} trimmed"
            + (f", {stats['proposals_unchanged']} without any change" if drop_unchanged else "")
            + f" ({time.perf_counter() - start_time:.0f}s)",
            flush=True,
        )

    if workers <= 1 or len(tasks) <= 1:
        _load_worker(str(palette_path))
        for index, task in enumerate(tasks, start=1):
            record(index, *_filter_region(task))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)), initializer=_load_worker, initargs=(str(palette_path),),
        ) as pool:
            futures = [pool.submit(_filter_region, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), start=1):
                record(index, *future.result())

    by_kind: dict[str, dict] = {}
    totals = {key: 0 for key in (
        "pieces", "proposals", "proposals_changed", "proposals_removed",
        "removed_columns", "removed_voxels", "kept_small_remainders",
        "proposals_unchanged", "unchanged_columns",
    )}
    for stats in per_region.values():
        for key in totals:
            totals[key] += int(stats[key])
        for kind, values in stats["by_kind"].items():
            bucket = by_kind.setdefault(kind, {"intact_pieces": 0, "modified_pieces": 0, "removed_columns": 0})
            for key, value in values.items():
                bucket[key] += int(value)
    summary = {
        "format": "mcwiz_structure_filter_v1",
        "proposals_dir": str(proposals_dir),
        "target_world_dir": str(target_world_dir),
        "clean_world_dir": str(clean_world_dir),
        "removed_dir": str(removed_dir) if removed_dir is not None else None,
        "max_changed_voxels": max_changed_voxels,
        "max_changed_ratio": max_changed_ratio,
        "min_columns": min_columns,
        "drop_unchanged": drop_unchanged,
        "window_height": window_height,
        "regions": len(files),
        "regions_filtered": len(tasks),
        "regions_copied": copied,
        "regions_without_clean": missing_clean,
        **totals,
        "by_kind": dict(sorted(by_kind.items(), key=lambda item: -item[1]["removed_columns"])),
        "per_region": dict(sorted(per_region.items())),
    }
    (output_dir / "structure_filter.json").write_text(json.dumps(summary, indent=2))
    summary["output_dir"] = str(output_dir)
    return summary


# As wide as the widest margin the proposal filters keep around build evidence
# (`VEGETATION_BUILD_PROTECTION_RADIUS`), so the green rim of a build is not cut off. On PepeLand 9
# a radius of 3 takes 0.4% to 1.9% of the proposal columns of a town for untouched, 4 takes 0.2% to
# 1.5%, and both take about 85% of those in a region of lush caves.
QUIET_PROTECT_RADIUS = 4


def quiet_columns(significant_columns: np.ndarray, protect_radius: int = QUIET_PROTECT_RADIUS) -> np.ndarray:
    """Per Y window, the columns far enough from every significant change to be called untouched.

    `significant_columns` is `(windows, X, Z)` for one region. A column is quiet
    when neither it nor any column within `protect_radius` of it, in a square
    neighbourhood, holds a significant change in that window. The margin keeps
    the rim of a build out: lawns, paths, and leaves around a house differ from
    the clean world only by natural noise and still belong to the build. A strip
    of the same width along the region border is never quiet, because the
    changes of the neighbouring region are not known here.
    """
    if protect_radius <= 0:
        return ~significant_columns
    size = 2 * protect_radius + 1
    near = ndimage.maximum_filter(
        significant_columns.astype(np.uint8), size=(1, size, size), mode="constant", cval=1
    )
    return near == 0


def mine_quiet_columns(
    entries: list[dict],
    region: tuple[int, int],
    significant_columns: np.ndarray,
    protect_radius: int = QUIET_PROTECT_RADIUS,
    y_min: int = -64,
    window_height: int = 64,
    min_columns: int = 8,
) -> tuple[list[dict], dict]:
    """Cut out of model proposals the columns where no player changed anything.

    `filter_region_entries` with `drop_unchanged` only finds false positives
    that are a whole proposal. A model blob on a lush cave or an ancient city
    survives that rule because a few of its columns do hold a real change: a
    tunnel dug through, a chest room under the moss. Here every proposal is
    judged column by column instead, so the untouched nine tenths of such a
    blob become hard negatives while the tunnel and its surroundings stay out.

    `significant_columns` is `(windows, 512, 512)` bool, True where a column
    holds a significant change in that Y window; see `quiet_columns` for which
    columns count as untouched. Parts under `min_columns` are dropped.

    Returns the quiet parts as proposals tagged `no_change_columns`, and
    statistics. The blind spot of `significant_changes` applies in full: a
    field, a path, or a drained lake differs from the clean world only by
    natural noise, so where a model marks one, it is mined as well.
    """
    quiet = quiet_columns(significant_columns, protect_radius)
    windows = quiet.shape[0]
    world_x0 = region[0] * REGION_SIZE
    world_z0 = region[1] * REGION_SIZE
    stats = {
        "proposals": len(entries),
        "proposals_mined": 0,
        "column_windows": 0,
        "significant_column_windows": 0,
        "quiet_column_windows": 0,
        "dropped_small_column_windows": 0,
    }
    mined: list[dict] = []
    for entry in entries:
        origin, dims = entry["origin"], entry["dimensions"]
        width, mask_height, length = int(dims["width"]), int(dims["height"]), int(dims["length"])
        mask = decode_mask_bits_fast(str(entry["mask_bits_base64"]), (width, mask_height, length))
        local_x = int(origin["x"]) - world_x0
        local_y = int(origin["y"]) - y_min
        local_z = int(origin["z"]) - world_z0
        # Only the part of the mask inside this region can be judged.
        a0, a1 = max(-local_x, 0), min(REGION_SIZE - local_x, width)
        b0, b1 = max(-local_z, 0), min(REGION_SIZE - local_z, length)
        if a0 >= a1 or b0 >= b1:
            continue
        part = np.zeros(mask.shape, dtype=bool)
        count = 0
        plane = np.s_[local_x + a0:local_x + a1, local_z + b0:local_z + b1]
        for window in range(max(local_y, 0) // window_height, min((local_y + mask_height - 1) // window_height, windows - 1) + 1):
            c0 = max(window * window_height - local_y, 0)
            c1 = min((window + 1) * window_height - local_y, mask_height)
            if c0 >= c1:
                continue
            columns = mask[a0:a1, c0:c1, b0:b1].any(axis=1)
            stats["column_windows"] += int(columns.sum())
            stats["significant_column_windows"] += int((columns & significant_columns[window][plane]).sum())
            taken = columns & quiet[window][plane]
            if not taken.any():
                continue
            part[a0:a1, c0:c1, b0:b1] |= mask[a0:a1, c0:c1, b0:b1] & taken[:, None, :]
            count += int(taken.sum())
        if count < min_columns:
            stats["dropped_small_column_windows"] += count
            continue
        stats["proposals_mined"] += 1
        stats["quiet_column_windows"] += count
        mined.append(_with_mask(
            entry, part, entry_id=f"{entry['id']}-quiet", tags=["no_change_columns"],
            note={"reason": "no_significant_change_nearby", "column_windows": count, "protect_radius": protect_radius},
        ))
    return mined, stats


def _mine_region(task: dict) -> tuple[str, dict]:
    """Mine the proposals of one region and write the result. Runs in a worker process."""
    palette, air_id = _WORKER["palette"], _WORKER["air_id"]
    y_min, y_max, window_height = task["y_min"], task["y_max"], task["window_height"]
    target_chunks = load_region_sections(task["target_region"], palette)
    clean_chunks = load_region_sections(task["clean_region"], palette)
    slab_shape = (REGION_SIZE, window_height, REGION_SIZE)
    significant_columns = np.zeros(((y_max - y_min) // window_height, REGION_SIZE, REGION_SIZE), dtype=bool)
    forest = forest_ranges(clean_chunks, palette)
    target_forest = wild_forest_ranges(target_chunks, palette)
    exchanges = structure_exchanges(
        task["pieces"], tuple(task["region"]), target_chunks, clean_chunks, palette, air_id,
    )
    for window, y_start in enumerate(range(y_min, y_max, window_height)):
        target = assemble_tile(target_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        clean = assemble_tile(clean_chunks, 0, y_start, 0, slab_shape, air_id=air_id)
        significant_columns[window] = significant_changes(
            target, clean, palette, forest, exchanges, y_start, target_forest=target_forest,
        ).any(axis=1)
    del target_chunks, clean_chunks

    mined, stats = mine_quiet_columns(
        list(iter_proposal_entries(Path(task["source"]))),
        tuple(task["region"]),
        significant_columns,
        protect_radius=task["protect_radius"],
        y_min=y_min,
        window_height=window_height,
        min_columns=task["min_columns"],
    )
    _write_entries(Path(task["output"]), mined)
    return task["region_name"], stats


def mine_hard_negatives(
    proposals_dir: str | Path,
    target_world_dir: str | Path,
    clean_world_dir: str | Path,
    output_dir: str | Path,
    palette_path: str | Path,
    regions: Iterable[str] | None = None,
    protect_radius: int = QUIET_PROTECT_RADIUS,
    min_columns: int = 8,
    y_min: int = -64,
    y_max: int = 320,
    window_height: int = 64,
    workers: int = 1,
    structures: list[dict] | None = None,
) -> dict:
    """Write the untouched columns of a model's proposals as hard negatives, one file per region.

    `proposals_dir` is the unfiltered output of `export-bev-proposals`. The
    result has the proposal format, so `build-proposal-bev-pairs
    --hard-negatives-dir` takes it and the plugin can show it in-game. Regions
    without a clean region file are skipped, since nothing can be judged there.
    `structures` is the structure index of the target world; with it a wreck or
    a ruin that came out differently in the clean world counts as untouched,
    see `structure_exchanges`.
    """
    proposals_dir = Path(proposals_dir)
    target_world_dir = Path(target_world_dir)
    clean_world_dir = Path(clean_world_dir)
    output_dir = Path(output_dir)
    if output_dir.resolve() == proposals_dir.resolve():
        raise ValueError("output_dir must differ from proposals_dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    if (y_max - y_min) % window_height:
        raise ValueError(f"Y range {y_min}..{y_max} is not a whole number of {window_height}-block windows")

    files = sorted(proposals_dir.glob("r.*.*.jsonl"))
    if regions is not None:
        wanted = {name.removesuffix(".mca").removesuffix(".jsonl") for name in regions}
        files = [path for path in files if path.stem in wanted]
    if not files:
        raise ValueError(f"No proposal files under {proposals_dir}")

    region_pieces = pieces_by_region(structures) if structures else {}
    tasks = []
    skipped = 0
    for path in files:
        parts = path.stem.split(".")
        target_region = overworld_region_dir(target_world_dir) / f"{path.stem}.mca"
        clean_region = overworld_region_dir(clean_world_dir) / f"{path.stem}.mca"
        if path.stat().st_size == 0 or not target_region.exists() or not clean_region.exists():
            (output_dir / path.name).write_text("")
            skipped += 1
            continue
        tasks.append({
            "region": (int(parts[1]), int(parts[2])),
            "region_name": path.stem,
            "source": str(path),
            "output": str(output_dir / path.name),
            "target_region": str(target_region),
            "clean_region": str(clean_region),
            "pieces": region_pieces.get((int(parts[1]), int(parts[2])), []),
            "protect_radius": protect_radius,
            "min_columns": min_columns,
            "y_min": y_min,
            "y_max": y_max,
            "window_height": window_height,
        })

    print(f"Mining hard negatives in {len(tasks)} regions; {skipped} skipped", flush=True)
    per_region: dict[str, dict] = {}
    start_time = time.perf_counter()

    def record(done: int, region_name: str, stats: dict) -> None:
        per_region[region_name] = stats
        print(
            f"  [{done}/{len(tasks)}] {region_name}: {stats['quiet_column_windows']} of "
            f"{stats['column_windows']} predicted columns untouched, in {stats['proposals_mined']} of "
            f"{stats['proposals']} proposals ({time.perf_counter() - start_time:.0f}s)",
            flush=True,
        )

    if workers <= 1 or len(tasks) <= 1:
        _load_worker(str(palette_path))
        for index, task in enumerate(tasks, start=1):
            record(index, *_mine_region(task))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)), initializer=_load_worker, initargs=(str(palette_path),),
        ) as pool:
            futures = [pool.submit(_mine_region, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), start=1):
                record(index, *future.result())

    totals = {key: 0 for key in (
        "proposals", "proposals_mined", "column_windows", "significant_column_windows",
        "quiet_column_windows", "dropped_small_column_windows",
    )}
    for stats in per_region.values():
        for key in totals:
            totals[key] += int(stats[key])
    summary = {
        "format": "mcwiz_hard_negatives_v1",
        "proposals_dir": str(proposals_dir),
        "target_world_dir": str(target_world_dir),
        "clean_world_dir": str(clean_world_dir),
        "protect_radius": protect_radius,
        "min_columns": min_columns,
        "window_height": window_height,
        "regions": len(files),
        "regions_mined": len(tasks),
        "regions_skipped": skipped,
        **totals,
        "per_region": dict(sorted(per_region.items())),
    }
    (output_dir / "hard_negatives.json").write_text(json.dumps(summary, indent=2))
    summary["output_dir"] = str(output_dir)
    return summary
