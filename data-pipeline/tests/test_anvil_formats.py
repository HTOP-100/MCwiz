"""A world must read the same whatever Minecraft version saved it.

26.1 moved the Overworld's region files, and 26.3 changed how a chunk writes its
block palette. A reader that knows only the old palette takes every block of a
26.3 chunk for air without an error, so these tests pin both loaders to the
forms found in a world generated on Paper 26.3.
"""

from __future__ import annotations

import struct
import zlib
from io import BytesIO

import nbtlib
import numpy as np
import pytest
from nbtlib import Byte, Compound, Int, List, LongArray, String

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_scanner import (
    FAST_ANVIL_PALETTE_FORMS,
    _load_region_sections_fast,
    _load_region_sections_python,
    load_region_sections,
)
from mcwiz_data.detection.voxel_tiles import vocabulary_kind
from mcwiz_data.io.anvil import default_states, overworld_region_dir, palette_entry_state
from mcwiz_data.io.unified import BlockState


DEFAULTS = {
    "minecraft:oak_log": {"axis": "y"},
    "minecraft:oak_leaves": {"distance": "7", "persistent": "false", "waterlogged": "false"},
}


def test_old_palette_entry_is_taken_as_it_is():
    entry = Compound({"Name": String("minecraft:oak_log"), "Properties": Compound({"axis": String("x")})})

    assert palette_entry_state(entry, DEFAULTS) == BlockState("minecraft:oak_log", {"axis": "x"})


def test_old_palette_entry_is_not_filled_from_the_table():
    # A version that did not know a property must not get it from a newer table.
    entry = Compound({"Name": String("minecraft:oak_leaves"), "Properties": Compound({"persistent": String("true")})})

    assert palette_entry_state(entry, DEFAULTS).properties == {"persistent": "true"}


def test_new_palette_entry_with_properties():
    entry = Compound({"id": String("minecraft:oak_log"), "properties": Compound({"axis": String("z")})})

    assert palette_entry_state(entry, DEFAULTS) == BlockState("minecraft:oak_log", {"axis": "z"})


def test_new_palette_entry_lacking_properties_gets_the_default_state():
    assert palette_entry_state(Compound({"id": String("minecraft:oak_log")}), DEFAULTS).properties == {"axis": "y"}
    partial = Compound({"id": String("minecraft:oak_leaves"), "properties": Compound({"persistent": String("true")})})
    assert palette_entry_state(partial, DEFAULTS).properties == {
        "distance": "7", "persistent": "true", "waterlogged": "false",
    }


def test_string_palette_entry_is_the_default_state():
    assert palette_entry_state(String("minecraft:oak_log"), DEFAULTS) == BlockState("minecraft:oak_log", {"axis": "y"})
    assert palette_entry_state(String("minecraft:stone"), DEFAULTS) == BlockState("minecraft:stone")


def test_string_wrapped_for_a_mixed_palette_is_the_default_state():
    wrapped = Compound({"": String("minecraft:oak_log")})

    assert palette_entry_state(wrapped, DEFAULTS) == BlockState("minecraft:oak_log", {"axis": "y"})


def test_entry_without_a_name_is_air():
    assert palette_entry_state(Compound({"unknown": Int(1)}), DEFAULTS) == BlockState("minecraft:air")


def test_shipped_default_states_cover_the_rules_that_read_properties():
    table = default_states()

    assert table["minecraft:oak_log"] == {"axis": "y"}
    assert table["minecraft:oak_leaves"]["persistent"] == "false"
    assert table["minecraft:mushroom_stem"]["up"] == "true"
    # A block of 26.3, so the table is at least that new.
    assert table["minecraft:poplar_log"] == {"axis": "y"}
    assert "minecraft:stone" not in table


def test_region_dir_of_the_old_layout(tmp_path):
    (tmp_path / "region").mkdir()

    assert overworld_region_dir(tmp_path) == tmp_path / "region"


def test_region_dir_of_the_26_1_layout(tmp_path):
    current = tmp_path / "dimensions" / "minecraft" / "overworld" / "region"
    current.mkdir(parents=True)

    assert overworld_region_dir(tmp_path) == current


def test_region_dir_of_a_world_without_regions_is_the_old_path(tmp_path):
    assert overworld_region_dir(tmp_path) == tmp_path / "region"


def _pack(indices: np.ndarray, palette_size: int) -> LongArray:
    """Pack section indices in the game's order `(y * 16 + z) * 16 + x`, entries never spanning two longs."""
    bits = max(4, (palette_size - 1).bit_length())
    per_long = 64 // bits
    flat = indices.transpose(1, 2, 0).reshape(-1)  # (X, Y, Z) -> (Y, Z, X)
    longs = []
    for start in range(0, flat.size, per_long):
        value = 0
        for offset, index in enumerate(flat[start:start + per_long].tolist()):
            value |= int(index) << (offset * bits)
        longs.append(value - (1 << 64) if value >= (1 << 63) else value)
    return LongArray(longs)


def _write_region(path, chunks: dict[int, Compound]) -> None:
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


def _old(name: str, **properties: str) -> Compound:
    entry = Compound({"Name": String(name)})
    if properties:
        entry["Properties"] = Compound({key: String(value) for key, value in properties.items()})
    return entry


def _two_format_region(path) -> np.ndarray:
    """A region whose chunk 0 is written the old way and chunk 1 the 26.3 way, holding the same blocks.

    Returns the section indices `(X, Y, Z)` both chunks use in section 0. The
    palette is: stone, a lying log, a mushroom stem with all faces (the default
    state, which is what a player's stem looks like), leaves set by hand, and
    untouched leaves.
    """
    rng = np.random.default_rng(7)
    indices = rng.integers(0, 5, size=(16, 16, 16))
    stem_faces = {face: "true" for face in ("down", "east", "north", "south", "up", "west")}
    old_palette = List[Compound]([
        _old("minecraft:stone"),
        _old("minecraft:oak_log", axis="x"),
        _old("minecraft:mushroom_stem", **stem_faces),
        _old("minecraft:oak_leaves", distance="7", persistent="true", waterlogged="false"),
        _old("minecraft:oak_leaves", distance="7", persistent="false", waterlogged="false"),
    ])
    # 26.3: default states are bare strings, wrapped because the palette also holds compounds.
    new_palette = List[Compound]([
        Compound({"": String("minecraft:stone")}),
        Compound({"id": String("minecraft:oak_log"), "properties": Compound({"axis": String("x")})}),
        Compound({"": String("minecraft:mushroom_stem")}),
        Compound({"id": String("minecraft:oak_leaves"), "properties": Compound({
            "distance": String("7"), "persistent": String("true"), "waterlogged": String("false"),
        })}),
        Compound({"": String("minecraft:oak_leaves")}),
    ])
    data = _pack(indices, 5)
    old_chunk = Compound({"DataVersion": Int(4082), "Status": String("minecraft:full"), "sections": List[Compound]([
        Compound({"Y": Byte(0), "block_states": Compound({"palette": old_palette, "data": data})}),
        Compound({"Y": Byte(1), "block_states": Compound({"palette": List[Compound]([_old("minecraft:deepslate", axis="y")])})}),
    ])})
    new_chunk = Compound({"DataVersion": Int(5023), "Status": String("minecraft:full"), "sections": List[Compound]([
        Compound({"Y": Byte(0), "block_states": Compound({"palette": new_palette, "data": data})}),
        # A palette of default states only is a plain list of strings.
        Compound({"Y": Byte(1), "block_states": Compound({"palette": List[String]([String("minecraft:deepslate")])})}),
    ])})
    _write_region(path, {0: old_chunk, 1: new_chunk})
    return indices


def _names(chunks: dict, palette: BlockPalette, chunk: tuple[int, int], section: int) -> np.ndarray:
    names = np.array([palette.id_to_block[index] for index in range(len(palette))], dtype=object)
    return names[chunks[chunk][section]]


EXPECTED_KEYS = [
    "stone",
    "wood_log[axis=x]",
    "mushroom_stem[down=true,east=true,north=true,south=true,up=true,west=true]",
    # The palette groups logs by wood but not leaves; `waterlogged` is one of the properties it drops.
    "oak_leaves[distance=7,persistent=true]",
    "oak_leaves[distance=7,persistent=false]",
]


def test_python_loader_reads_both_formats_as_the_same_blocks(tmp_path):
    path = tmp_path / "r.0.0.mca"
    indices = _two_format_region(path)
    palette = BlockPalette()

    chunks = _load_region_sections_python(path, palette)

    expected = np.array(EXPECTED_KEYS, dtype=object)[indices]
    for chunk in ((0, 0), (1, 0)):
        assert np.array_equal(_names(chunks, palette, chunk, 0), expected)
        assert set(_names(chunks, palette, chunk, 1).ravel()) == {"deepslate[axis=y]"}
    # Nothing was read as air, which is what a reader of the old form alone makes of a 26.3 chunk.
    assert "air" not in palette.block_to_id


def test_rules_reading_properties_see_them_in_a_26_3_chunk(tmp_path):
    path = tmp_path / "r.0.0.mca"
    _two_format_region(path)
    palette = BlockPalette()

    chunks = _load_region_sections_python(path, palette)

    kinds = {vocabulary_kind(name) for name in set(_names(chunks, palette, (1, 0), 0).ravel())}
    # The stem's default state has every face; without the table it would pass for a wild one.
    assert kinds == {"stone", "wood_log_horizontal", "mushroom_stem_placed", "wood_leaves_placed", "wood_leaves"}


def test_rust_loader_matches_the_python_loader_on_both_formats(tmp_path):
    mcwiz_anvil = pytest.importorskip("mcwiz_anvil")
    assert mcwiz_anvil.PALETTE_FORMS >= FAST_ANVIL_PALETTE_FORMS, "rebuild mcwiz_anvil with maturin develop --release"
    path = tmp_path / "r.0.0.mca"
    _two_format_region(path)
    slow_palette, fast_palette = BlockPalette(), BlockPalette()

    slow = _load_region_sections_python(path, slow_palette)
    fast = _load_region_sections_fast(path, fast_palette)

    assert fast is not None
    assert set(fast) == set(slow) == {(0, 0), (1, 0)}
    for chunk in slow:
        for section in slow[chunk]:
            assert np.array_equal(
                _names(fast, fast_palette, chunk, section), _names(slow, slow_palette, chunk, section)
            )
    assert set(fast_palette.block_to_id) == set(slow_palette.block_to_id)


def test_stale_rust_build_is_not_trusted(tmp_path, monkeypatch):
    mcwiz_anvil = pytest.importorskip("mcwiz_anvil")
    path = tmp_path / "r.0.0.mca"
    indices = _two_format_region(path)
    monkeypatch.setattr(mcwiz_anvil, "PALETTE_FORMS", 1, raising=False)
    monkeypatch.setattr("mcwiz_data.detection.bev_scanner._FAST_ANVIL_WARNED", False)
    palette = BlockPalette()

    with pytest.warns(RuntimeWarning, match="26.3"):
        chunks = load_region_sections(path, palette)

    assert np.array_equal(_names(chunks, palette, (1, 0), 0), np.array(EXPECTED_KEYS, dtype=object)[indices])
