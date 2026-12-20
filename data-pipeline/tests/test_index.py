"""The index: its mask codec, the grouping rules, and the object ids that survive a regroup."""

from __future__ import annotations

import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from mcwiz_data.index.build import stage1_marks, write_tile
from mcwiz_data.index.grouping import TileVoxels, group_tiles, regroup
from mcwiz_data.index.store import (
    TILE,
    decode_bits,
    decode_kinds,
    encode_bits,
    encode_kinds,
    material_ids,
    open_index,
    world_id,
)

FIXTURE = Path(__file__).parent / "fixtures" / "index_masks.json"


def test_bit_order_of_a_tile_mask_is_x_then_y_then_z():
    mask = np.zeros((TILE, TILE, TILE), dtype=bool)
    mask[1, 2, 3] = True
    raw = zlib.decompress(encode_bits(mask))

    bit = (1 * 64 + 2) * 64 + 3
    assert len(raw) == TILE ** 3 // 8
    assert raw[bit // 8] == 1 << (bit % 8) and sum(raw) == 1 << (bit % 8)
    assert np.array_equal(decode_bits(encode_bits(mask), mask.shape), mask)


def test_missing_blob_is_an_empty_mask():
    assert not decode_bits(None, (TILE, TILE)).any()
    assert decode_kinds(None).size == 0


def test_masks_match_the_fixture_the_plugin_reads():
    """The Java codec is tested against the same file; if this fails, regenerate nothing: one side changed its order."""
    fixture = json.loads(FIXTURE.read_text())

    tile = np.zeros((TILE, TILE, TILE), dtype=bool)
    for x, y, z in fixture["tile"]["voxels"]:
        tile[x, y, z] = True
    raw = zlib.decompress(encode_bits(tile))
    assert hashlib.sha256(raw).hexdigest() == fixture["tile"]["raw_sha256"]
    decoded = decode_bits(base64.b64decode(fixture["tile"]["blob_base64"]), tile.shape)
    assert np.array_equal(decoded, tile)

    columns = np.zeros((TILE, TILE), dtype=bool)
    for x, z in fixture["columns"]["marked"]:
        columns[x, z] = True
    assert hashlib.sha256(zlib.decompress(encode_bits(columns))).hexdigest() == fixture["columns"]["raw_sha256"]
    assert np.array_equal(decode_bits(base64.b64decode(fixture["columns"]["blob_base64"]), columns.shape), columns)

    kinds = np.array(fixture["kinds"]["values"], dtype=np.uint16)
    assert zlib.decompress(encode_kinds(kinds)).hex() == fixture["kinds"]["raw_hex"]
    assert decode_kinds(base64.b64decode(fixture["kinds"]["blob_base64"])).tolist() == fixture["kinds"]["values"]


def _tile(voxels, kinds=None, rare=None):
    idx = np.array(sorted((x * 64 + y) * 64 + z for x, y, z in voxels), dtype=np.int32)
    return TileVoxels(idx=idx, kinds=None if kinds is None else np.array(kinds, dtype=np.uint16),
                      rare=None if rare is None else np.array(rare, dtype=bool))


def _marks(planes):
    return lambda key: planes.get(key)


def _plane(columns):
    plane = np.zeros((TILE, TILE), dtype=bool)
    for x, z in columns:
        plane[x, z] = True
    return plane


def test_voxels_touching_across_a_tile_face_are_one_component():
    tiles = {(0, 1, 0): _tile([(63, 5, 5), (62, 5, 5)]), (1, 1, 0): _tile([(0, 6, 4)])}

    components = group_tiles(tiles, _marks({}))

    assert len(components) == 1
    assert components[0].voxels == 3
    assert components[0].lo == (62, 69, 4) and components[0].hi == (64, 70, 5)
    assert set(components[0].parts) == {(0, 1, 0), (1, 1, 0)}


def test_voxels_touching_by_a_corner_across_three_axes_are_one_component():
    tiles = {(0, 0, 0): _tile([(63, 63, 63)]), (1, 1, 1): _tile([(0, 0, 0)])}

    assert [c.voxels for c in group_tiles(tiles, _marks({}))] == [2]


def test_voxels_two_apart_across_a_border_stay_apart():
    tiles = {(0, 0, 0): _tile([(63, 10, 10)]), (1, 0, 0): _tile([(1, 10, 10)])}

    assert [c.voxels for c in group_tiles(tiles, _marks({}))] == [1, 1]


def test_components_come_in_the_order_of_their_first_voxel():
    tiles = {(2, 0, 0): _tile([(0, 0, 0)]), (0, 0, 0): _tile([(5, 5, 5), (1, 1, 1)])}

    components = group_tiles(tiles, _marks({}))

    assert [c.lo for c in components] == [(1, 1, 1), (5, 5, 5), (128, 0, 0)]


def test_anchor_is_a_marked_column_or_one_beside_it():
    tiles = {(0, 1, 0): _tile([(10, 3, 10), (20, 3, 20), (30, 3, 30)])}
    planes = {(0, 1, 0): _plane([(10, 10), (21, 19)])}

    anchored = [c.anchored for c in group_tiles(tiles, _marks(planes))]

    assert anchored == [True, True, False]


def test_anchor_reaches_across_the_tile_border_and_into_the_window_above():
    tiles = {(0, 1, 0): _tile([(63, 5, 7), (40, 63, 40), (40, 62, 50)])}
    planes = {(1, 1, 0): _plane([(0, 8)]), (0, 2, 0): _plane([(40, 40), (40, 50)])}

    anchored = [c.anchored for c in group_tiles(tiles, _marks(planes))]

    # The voxel in the top layer sees the window above; the one a layer lower does not.
    assert anchored == [True, False, True] or sorted(anchored) == [False, True, True]
    by_lo = {c.lo: c.anchored for c in group_tiles(tiles, _marks(planes))}
    assert by_lo[(63, 69, 7)] and by_lo[(40, 127, 40)] and not by_lo[(40, 126, 50)]


def test_a_rare_block_anchors_its_component():
    tiles = {(0, 0, 0): _tile([(1, 1, 1), (1, 2, 1)], rare=[False, True])}

    assert group_tiles(tiles, _marks({}))[0].anchored


def test_materials_are_counted_per_component():
    tiles = {(0, 0, 0): _tile([(1, 1, 1), (1, 2, 1), (9, 9, 9)], kinds=[7, 7, 3])}

    components = group_tiles(tiles, _marks({}))

    assert dict(components[0].materials) == {7: 2} and dict(components[1].materials) == {3: 1}


def _box(lo, hi):
    return [(x, y, z) for x in range(lo[0], hi[0]) for y in range(lo[1], hi[1]) for z in range(lo[2], hi[2])]


def _put(conn, world, key, voxels, marked=(), kinds=None):
    player = np.zeros((TILE, TILE, TILE), dtype=bool)
    for x, y, z in voxels:
        player[x, y, z] = True
    write_tile(conn, world, key, player=player, marked=_plane(marked),
               kinds=None if kinds is None else np.full(int(player.sum()), kinds, dtype=np.uint16))


def _objects(conn):
    return {int(r["id"]): r for r in conn.execute("SELECT * FROM object")}


def test_regroup_writes_objects_parts_and_materials(tmp_path):
    conn = open_index(tmp_path / "index.db")
    world = world_id(conn, "world")
    stone = material_ids(conn, ["stone"])["stone"]
    _put(conn, world, (0, 1, 0), _box((60, 0, 0), (64, 2, 2)), marked=[(60, 0)], kinds=stone)
    _put(conn, world, (1, 1, 0), _box((0, 0, 0), (2, 2, 2)), kinds=stone)
    _put(conn, world, (5, 1, 5), [(1, 1, 1), (1, 1, 2)], marked=[(1, 1)])  # too small
    _put(conn, world, (7, 1, 7), _box((0, 0, 0), (3, 3, 3)))  # not anchored

    stats = regroup(conn, world, now=1000)

    objects = _objects(conn)
    assert stats["objects"] == 1 and len(objects) == 1
    row = next(iter(objects.values()))
    assert row["voxels"] == 24 and row["tiles"] == 2
    assert (row["min_x"], row["max_x"], row["min_y"], row["max_y"]) == (60, 65, 0, 1)  # tile 1 of a world from -64
    assert row["first_seen"] == row["updated_at"] == 1000
    parts = conn.execute("SELECT tx, voxels, mask FROM object_part ORDER BY tx").fetchall()
    assert [(p["tx"], p["voxels"]) for p in parts] == [(0, 16), (1, 8)]
    assert decode_bits(parts[1]["mask"], (TILE, TILE, TILE))[:2, :2, :2].all()
    assert conn.execute("SELECT material_id, voxels FROM object_material").fetchall()[0][:] == (stone, 24)


def test_an_object_keeps_its_id_when_it_grows_and_its_first_seen(tmp_path):
    conn = open_index(tmp_path / "index.db")
    world = world_id(conn, "world")
    _put(conn, world, (0, 1, 0), _box((0, 0, 0), (2, 2, 2)), marked=[(0, 0)])
    _put(conn, world, (3, 1, 0), _box((0, 0, 0), (2, 2, 2)), marked=[(0, 0)])
    regroup(conn, world, now=1000)
    before = {(r["min_x"]): r["id"] for r in _objects(conn).values()}
    for object_id in before.values():
        conn.execute("INSERT INTO object_author (object_id, user, blocks) VALUES (?, 'steve', 8)", (object_id,))

    _put(conn, world, (3, 1, 0), _box((0, 0, 0), (2, 2, 3)), marked=[(0, 0)])
    stats = regroup(conn, world, tiles=[(3, 1, 0)], now=2000)

    after = _objects(conn)
    assert stats["kept"] == 1 and stats["created"] == 0 and stats["tiles"] < 40
    assert {r["min_x"]: r["id"] for r in after.values()} == before
    grown, untouched = after[before[192]], after[before[0]]
    assert grown["voxels"] == 12 and grown["first_seen"] == 1000 and grown["updated_at"] == 2000
    assert untouched["updated_at"] == 1000
    # Who built an object is worked out from its voxels: the one that grew is to be asked about again.
    assert [r[0] for r in conn.execute("SELECT object_id FROM object_author")] == [before[0]]


def test_an_object_that_is_gone_takes_its_authors_with_it(tmp_path):
    conn = open_index(tmp_path / "index.db")
    world = world_id(conn, "world")
    _put(conn, world, (0, 1, 0), _box((0, 0, 0), (2, 2, 2)), marked=[(0, 0)])
    regroup(conn, world, now=1000)
    object_id = next(iter(_objects(conn)))
    conn.execute("INSERT INTO object_author (object_id, user, blocks) VALUES (?, 'steve', 8)", (object_id,))

    conn.execute("DELETE FROM tile")
    stats = regroup(conn, world, tiles=[(0, 1, 0)], now=2000)

    assert stats["removed"] == 1 and not _objects(conn)
    assert conn.execute("SELECT COUNT(*) FROM object_author").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM object_part").fetchone()[0] == 0


def test_two_objects_joined_by_a_bridge_become_the_larger_ones_id(tmp_path):
    conn = open_index(tmp_path / "index.db")
    world = world_id(conn, "world")
    _put(conn, world, (0, 1, 0), _box((0, 0, 0), (3, 3, 3)), marked=[(0, 0)])
    _put(conn, world, (2, 1, 0), _box((0, 0, 0), (2, 2, 2)), marked=[(0, 0)])
    regroup(conn, world, now=1000)
    ids = {r["voxels"]: r["id"] for r in _objects(conn).values()}

    bridge = [(x, 0, 0) for x in range(64)]
    _put(conn, world, (0, 1, 0), _box((0, 0, 0), (3, 3, 3)) + bridge, marked=[(0, 0)])
    _put(conn, world, (1, 1, 0), bridge)
    regroup(conn, world, tiles=[(0, 1, 0), (1, 1, 0)], now=2000)

    after = _objects(conn)
    assert list(after) == [ids[27]]
    # The bridge shares three voxels with the cube it starts in.
    assert after[ids[27]]["voxels"] == 27 + 61 + 64 + 8 and after[ids[27]]["tiles"] == 3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_regrouping_the_changed_tiles_gives_what_regrouping_everything_gives(tmp_path, seed):
    """Random blobs over a few tiles; change some tiles; the partial regroup must equal a full one."""
    rng = np.random.default_rng(seed)
    keys = [(tx, ty, tz) for tx in range(3) for ty in range(1, 3) for tz in range(3)]

    def random_tile():
        voxels = []
        for _ in range(int(rng.integers(1, 5))):
            lo = rng.integers(0, 60, size=3)
            hi = np.minimum(lo + rng.integers(1, 30, size=3), 64)
            voxels += _box(lo, hi)
        # Blobs that hug a face make components cross tiles.
        if rng.random() < 0.7:
            voxels += _box((60, 20, 20), (64, 26, 26)) + _box((0, 20, 20), (3, 26, 26))
        marked = [tuple(int(v) for v in rng.integers(0, 64, size=2)) for _ in range(int(rng.integers(0, 3)))]
        return voxels, marked

    partial = open_index(tmp_path / "partial.db")
    world = world_id(partial, "world")
    content = {key: random_tile() for key in keys if rng.random() < 0.8}
    for key, (voxels, marked) in content.items():
        _put(partial, world, key, voxels, marked=marked)
    regroup(partial, world, now=1000)

    changed = [key for key in keys if rng.random() < 0.3]
    for key in changed:
        content[key] = random_tile()
        _put(partial, world, key, *content[key][:1], marked=content[key][1])
    regroup(partial, world, tiles=changed, now=2000)

    full = open_index(tmp_path / "full.db")
    full_world = world_id(full, "world")
    for key, (voxels, marked) in content.items():
        _put(full, full_world, key, voxels, marked=marked)
    regroup(full, full_world, now=2000)

    def shapes(conn):
        found = set()
        for row in conn.execute("SELECT id, voxels, min_x, min_y, min_z, max_x, max_y, max_z FROM object"):
            parts = conn.execute("SELECT tx, ty, tz, mask FROM object_part WHERE object_id = ? ORDER BY tx, ty, tz",
                                 (row["id"],)).fetchall()
            digest = hashlib.sha256()
            for part in parts:
                digest.update(bytes((part["tx"], part["ty"], part["tz"])))
                digest.update(zlib.decompress(part["mask"]))
            found.add((tuple(row)[1:], digest.hexdigest()))
        return found

    assert shapes(partial) == shapes(full)
    assert len(shapes(full)) >= 1


def test_stage1_marks_drop_small_blobs_and_columns_without_blocks():
    scores = np.zeros((2, 512, 512), dtype=np.float32)
    scores[0, 10:13, 10] = 0.9  # three columns in a row: under the area limit
    scores[0, 100:102, 100:102] = 0.9  # four columns
    scores[1, 100, 100] = 0.3  # the same blob seen in another window
    scores[1, 300:302, 300:302] = 0.9  # four columns, but one of them holds no block
    non_air = np.ones((2, 512, 512), dtype=bool)
    non_air[1, 300, 300] = False

    marks = stage1_marks(scores, non_air, threshold=0.2, min_area=4)

    assert not marks[0, 10:13, 10].any()
    assert marks[0, 100:102, 100:102].all() and marks[1, 100, 100] and marks[1].sum() == 1 + 3
    assert not marks[1, 300, 300] and marks[1, 301, 301]
