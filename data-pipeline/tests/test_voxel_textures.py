"""Tests of the block texture lookup of the voxel viewer, on a fake client jar."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from mcwiz_data.detection.voxel_textures import (
    MISSING_LAYER,
    TEXTURE_PREFIX,
    build_texture_atlas,
    load_texture_atlas,
    resolve_faces,
    texture_bases,
)

AVAILABLE = {
    "oak_planks", "oak_log", "oak_log_top", "stone_bricks", "black_wool", "red_wool", "grass_block_top",
    "grass_block_side", "grass_block_side_overlay", "dirt", "water_still", "oak_leaves", "crimson_stem",
    "crimson_stem_top", "cut_copper", "tube_coral_fan", "furnace_top", "furnace_side", "furnace_front",
    "smooth_stone", "cobbled_deepslate", "flower_pot", "sandstone_top", "cake",
}


@pytest.mark.parametrize("kind, faces", [
    ("wood_planks", ("oak_planks", "oak_planks", "oak_planks")),
    ("wood_log", ("oak_log_top", "oak_log", "oak_log_top")),
    ("wood_log_horizontal", ("oak_log", "oak_log", "oak_log")),
    ("wood_wood", ("oak_log_top", "oak_log", "oak_log_top")),
    ("wood_stem", ("crimson_stem_top", "crimson_stem", "crimson_stem_top")),
    ("wood_leaves_placed", ("oak_leaves", "oak_leaves", "oak_leaves")),
    ("stone_brick_stairs", ("stone_bricks", "stone_bricks", "stone_bricks")),
    ("cobbled_deepslate_wall", ("cobbled_deepslate",) * 3),
    ("black_carpet", ("black_wool",) * 3),
    ("red_bed", ("red_wool",) * 3),
    ("red_wall_banner", ("red_wool",) * 3),
    ("grass_block", ("grass_block_top", "grass_block_side", "dirt")),
    ("water", ("water_still",) * 3),
    ("waxed_cut_copper_slab", ("cut_copper",) * 3),
    ("tube_coral_wall_fan", ("tube_coral_fan",) * 3),
    ("furnace", ("furnace_top", "furnace_side", "furnace_top")),
    ("stone_slab", ("smooth_stone",) * 3),
    ("potted_poppy", ("flower_pot",) * 3),
    ("smooth_sandstone_stairs", ("sandstone_top",) * 3),
    ("lime_candle_cake", ("cake",) * 3),
])
def test_resolve_faces(kind, faces):
    assert resolve_faces(kind, AVAILABLE) == faces


def test_unmatched_and_invisible_kinds_have_no_texture():
    assert resolve_faces("zombie_head", AVAILABLE) is None
    assert resolve_faces("air", AVAILABLE | {"air"}) is None
    assert resolve_faces("<other>", AVAILABLE) is None


def test_wood_is_swapped_as_a_token_only():
    assert "oak_planks" in texture_bases("wood_planks")
    assert all("woodoak" not in base for base in texture_bases("wood_wood"))


def _png(color, size=(16, 16)) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGBA", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _fake_jar(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as jar:
        jar.writestr(TEXTURE_PREFIX + "oak_planks.png", _png((200, 150, 80, 255)))
        jar.writestr(TEXTURE_PREFIX + "oak_log.png", _png((100, 70, 40, 255)))
        jar.writestr(TEXTURE_PREFIX + "oak_log_top.png", _png((180, 140, 90, 255)))
        jar.writestr(TEXTURE_PREFIX + "oak_leaves.png", _png((120, 120, 120, 200)))  # grey, tinted green
        jar.writestr(TEXTURE_PREFIX + "water_still.png", _png((200, 200, 200, 180), (16, 64)))  # animated strip
        jar.writestr(TEXTURE_PREFIX + "stone.png", _png((128, 128, 128, 255), (32, 32)))  # high resolution
        jar.writestr("assets/minecraft/textures/item/stone.png", _png((255, 0, 0, 255)))
    return path


def test_atlas_from_a_fake_jar(tmp_path):
    pytest.importorskip("PIL")
    jar = _fake_jar(tmp_path / "client.jar")
    vocab = ["air", "<other>", "wood_planks", "wood_log", "wood_leaves", "water", "stone", "zombie_head"]
    atlas = build_texture_atlas(vocab, jar)
    assert atlas.layers.shape[1:] == (16, 16, 4)
    assert (atlas.layers[0] == 0).all()
    assert atlas.face_layers.shape == (len(vocab), 3)
    assert (atlas.face_layers[0] == 0).all()  # air is never drawn
    # Unmatched kinds get the magenta and black missing texture instead of a flat colour.
    assert (atlas.face_layers[[1, 7]] == MISSING_LAYER).all()
    missing = atlas.layers[MISSING_LAYER]
    assert tuple(missing[0, 0]) == (248, 0, 248, 255) and tuple(missing[0, 8]) == (0, 0, 0, 255)
    log = atlas.face_layers[vocab.index("wood_log")]
    assert log[0] == log[2] != log[1]
    planks = atlas.layers[atlas.face_layers[vocab.index("wood_planks"), 1]]
    assert tuple(planks[0, 0]) == (200, 150, 80, 255)
    leaves = atlas.layers[atlas.face_layers[vocab.index("wood_leaves"), 1]]
    assert leaves[0, 0, 1] > leaves[0, 0, 0] and leaves[0, 0, 1] > leaves[0, 0, 2]
    water = atlas.layers[atlas.face_layers[vocab.index("water"), 1]]
    assert water[0, 0, 2] > water[0, 0, 0]
    assert atlas.missing(vocab) == ["<other>", "zombie_head"]
    assert atlas.coverage == pytest.approx(5 / 7)


def test_atlas_cache_round_trip(tmp_path):
    pytest.importorskip("PIL")
    jar = _fake_jar(tmp_path / "client.jar")
    vocab = ["air", "wood_planks", "stone"]
    first = load_texture_atlas(vocab, jar, tmp_path / "cache")
    assert len(list((tmp_path / "cache").glob("atlas_*.npz"))) == 1
    second = load_texture_atlas(vocab, jar, tmp_path / "cache")
    assert np.array_equal(first.layers, second.layers)
    assert np.array_equal(first.face_layers, second.face_layers)
    assert first.sources == second.sources
    assert load_texture_atlas(vocab, tmp_path / "missing.jar", tmp_path / "cache") is None


def test_minecraft_font_from_a_fake_jar(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    from mcwiz_data.detection.voxel_textures import FONT_PATH, load_minecraft_font

    sheet = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    for x in range(5):  # "A" (65): row 4, column 1, five pixels of ink
        sheet.putpixel((8 + x, 32 + 3), (255, 255, 255, 255))
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG")
    jar = tmp_path / "client.jar"
    with zipfile.ZipFile(jar, "w") as archive:
        archive.writestr(FONT_PATH, buffer.getvalue())
    font = load_minecraft_font(jar)
    assert font.sheet.shape == (128, 128, 4)
    assert font.widths[ord("A")] == 5 and font.widths[ord(" ")] == 3 and font.widths[ord("B")] == 0
    assert load_minecraft_font(tmp_path / "none.jar") is None
