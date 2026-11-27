"""Tests of the voxel tile viewer: meshing, overlays, picking, tile selection, the prefetcher, and OpenGL smoke tests."""

from __future__ import annotations

import json
import struct
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from mcwiz_data.detection.voxel_viewer import (
    FACE_NORMALS,
    FLAG_CHANGED,
    FLAG_MARGIN,
    LABEL_LAYERS,
    OVERLAY_LAYERS,
    BuildError,
    FlyCamera,
    MeshState,
    OrbitCamera,
    Prefetcher,
    TileMeshBuilder,
    ViewerApp,
    _turn_array,
    detection_pillars,
    load_tile_set,
    material_palette,
    mesh_faces,
    pack_overlay,
    pack_vertices,
    quad_indices,
    raycast,
    select_tiles,
    shell_faces,
    turned_to_original,
    window_order,
    write_png,
)

REAL_TILES = Path(r"D:\Projects\MCwiz-data\voxel\tiles_v1")
VOCAB = ["air", "<other>", "<outside>", "stone", "andesite", "tuff", "gravel", "diorite", "dirt",
         "grass_block", "wood_planks", "glass", "water"]
MARGIN = 2
CORE = 12


# --------------------------------------------------------------------------- meshing


def test_single_voxel_has_six_open_faces():
    shown = np.zeros((3, 3, 3), dtype=bool)
    shown[1, 1, 1] = True
    mesh = mesh_faces(shown)
    assert len(mesh) == 6
    assert sorted(mesh.direction.tolist()) == [0, 1, 2, 3, 4, 5]
    assert (mesh.ao == 3).all()
    assert (mesh.voxels == [1, 1, 1]).all()


def test_shared_faces_are_culled_and_border_faces_kept():
    assert len(mesh_faces(np.ones((2, 1, 1), dtype=bool))) == 10
    assert len(mesh_faces(np.ones((4, 4, 4), dtype=bool))) == 6 * 16


def test_corner_occlusion_on_a_floor_next_to_a_wall():
    shown = np.zeros((3, 2, 3), dtype=bool)
    shown[:, 0, :] = True  # floor
    shown[2, 1, 1] = True  # one block on the floor, at +X of the middle
    mesh = mesh_faces(shown)
    top = (mesh.direction == 2) & (mesh.voxels == [1, 0, 1]).all(axis=1)
    assert top.sum() == 1
    # Tangents of a top face are X then Z; corners (0,0) (1,0) (1,1) (0,1). The +X corners touch the block.
    assert mesh.ao[top][0].tolist() == [3, 2, 2, 3]
    shown[1, 1, 2] = True
    mesh = mesh_faces(shown)
    top = (mesh.direction == 2) & (mesh.voxels == [1, 0, 1]).all(axis=1)
    assert mesh.ao[top][0].tolist()[2] == 0  # between two walls


def test_empty_mesh():
    mesh = mesh_faces(np.zeros((4, 4, 4), dtype=bool))
    assert len(mesh) == 0
    vertices, indices = pack_vertices(mesh, np.zeros((4, 4, 4), np.uint16), np.zeros((4, 4, 4), np.uint8))
    assert len(vertices) == 0 and len(indices) == 0


def test_every_triangle_faces_outward():
    """The winding must make each face's front point out of its voxel, or back-face culling eats the tile."""
    rng = np.random.default_rng(0)
    shown = rng.random((5, 6, 7)) < 0.4
    mesh = mesh_faces(shown)
    kinds = np.ones(shown.shape, np.uint16)
    vertices, indices = pack_vertices(mesh, kinds, np.zeros(shown.shape, np.uint8))
    pos = vertices["pos"].astype(float)
    tris = indices.reshape(-1, 3)
    normal = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    expected = FACE_NORMALS[np.repeat(mesh.direction, 2)]
    assert (np.einsum("ij,ij->i", normal, expected) > 0).all()


def test_pack_vertices_carries_kind_label_flags_and_valid_indices():
    shape = (3, 5, 7)  # not a cube, so axis mix-ups show
    shown = np.zeros(shape, dtype=bool)
    shown[2, 4, 6] = True
    shown[0, 1, 3] = True
    kinds = np.zeros(shape, dtype=np.uint16)
    labels = np.zeros(shape, dtype=np.uint8)
    kinds[2, 4, 6], labels[2, 4, 6] = 7, 255
    kinds[0, 1, 3], labels[0, 1, 3] = 300, 2
    margin = np.zeros(shape, dtype=bool)
    margin[2, 4, 6] = True
    changed = np.zeros(shape, dtype=bool)
    changed[0, 1, 3] = True
    mesh = mesh_faces(shown)
    vertices, indices = pack_vertices(mesh, kinds, labels, margin, changed)
    assert len(vertices) == 4 * len(mesh) == 48
    assert len(indices) == 6 * len(mesh)
    assert indices.max() < len(vertices)
    corner = vertices[vertices["kind"] == 7]
    assert set(corner["label"].tolist()) == {255}
    assert (corner["pos"] >= [2, 4, 6]).all() and (corner["pos"] <= [3, 5, 7]).all()
    assert (corner["flags"] & FLAG_MARGIN).all() and not (corner["flags"] & FLAG_CHANGED).any()
    other = vertices[vertices["kind"] == 300]
    assert set(other["label"].tolist()) == {2}
    assert (other["pos"] >= [0, 1, 3]).all() and (other["pos"] <= [1, 2, 4]).all()
    assert (other["flags"] & FLAG_CHANGED).all() and not (other["flags"] & FLAG_MARGIN).any()
    assert sorted(set((vertices["flags"] & 7).tolist())) == [0, 1, 2, 3, 4, 5]
    for face in range(len(mesh)):
        pos = vertices["pos"][4 * face: 4 * face + 4].astype(int)
        axis = [0, 0, 1, 1, 2, 2][int(vertices["flags"][4 * face] & 7)]
        assert len(set(pos[:, axis].tolist())) == 1


# --------------------------------------------------------------------------- overlay shells


def test_shell_of_a_box_has_outline_only_on_its_rim():
    mask = np.zeros((6, 6, 6), dtype=bool)
    mask[1:4, 1:3, 1:5] = True  # 3 x 2 x 4
    mesh, edges = shell_faces(mask)
    assert len(mesh) == 2 * (3 * 2 + 3 * 4 + 2 * 4)
    # A face in the middle of the 3 x 4 top has no outline; a corner face of it has two.
    top = mesh.direction == 2
    middle = top & (mesh.voxels == [2, 2, 2]).all(axis=1)
    corner = top & (mesh.voxels == [1, 2, 1]).all(axis=1)
    assert edges[middle].tolist() == [0]
    assert bin(int(edges[corner][0])).count("1") == 2
    # Each of the 12 box edges is outlined from both faces that meet there.
    outline_edges = sum(bin(int(e)).count("1") for e in edges)
    assert outline_edges == 2 * 4 * (3 + 2 + 4)


def test_shell_of_an_empty_mask_and_a_concave_step():
    mesh, edges = shell_faces(np.zeros((4, 4, 4), dtype=bool))
    assert len(mesh) == 0 and len(edges) == 0
    mask = np.zeros((4, 3, 1), dtype=bool)
    mask[0:2, 0, 0] = True
    mask[1, 1, 0] = True  # an L: the top of (0, 0) meets the wall of (1, 1) in a concave edge
    mesh, edges = shell_faces(mask)
    top = (mesh.direction == 2) & (mesh.voxels == [0, 0, 0]).all(axis=1)
    assert int(edges[top][0]) & 2  # +u (+X) edge is an outline at the concave corner


def test_shell_cropping_keeps_world_coordinates():
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[15, 3, 9] = True
    mesh, _ = shell_faces(mask)
    assert (mesh.voxels == [15, 3, 9]).all()


def test_pack_overlay_pushes_faces_out():
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[1, 1, 1] = True
    mesh, edges = shell_faces(mask)
    vertices, indices = pack_overlay(mesh, edges, inflate=0.1)
    assert len(vertices) == 24 and len(indices) == 36
    top = vertices[vertices["dir"] == 2]
    assert np.allclose(top["pos"][:, 1], 2.1)
    assert set(top["edges"].tolist()) == {15}


def test_detection_pillars_fill_the_core_height():
    marked = np.zeros((4, 4), dtype=np.uint8)
    marked[1, 2] = 1
    pillars = detection_pillars(marked, (8, 8, 8), 2)
    assert pillars.sum() == 4
    assert pillars[3, 2:6, 4].all() and not pillars[3, 1, 4] and not pillars[3, 6, 4]
    assert not detection_pillars(np.zeros((5, 5)), (8, 8, 8), 2).any()


# --------------------------------------------------------------------------- picking


def test_raycast_hits_the_first_voxel_on_the_ray():
    shown = np.zeros((10, 10, 10), dtype=bool)
    shown[5, 5, 5] = True
    shown[7, 5, 5] = True
    assert raycast(shown, (-3.0, 5.5, 5.5), (1.0, 0.0, 0.0)) == (5, 5, 5)
    assert raycast(shown, (20.0, 5.5, 5.5), (-1.0, 0.0, 0.0)) == (7, 5, 5)
    assert raycast(shown, (-3.0, 2.5, 5.5), (1.0, 0.0, 0.0)) is None
    assert raycast(shown, (5.5, 20.0, 5.5), (0.0, -1.0, 0.0)) == (5, 5, 5)
    assert raycast(shown, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)) is None
    # A diagonal ray from inside the box.
    assert raycast(shown, (2.5, 2.5, 2.5), (1.0, 1.0, 1.0)) == (5, 5, 5)


def test_turned_coordinates_map_back_to_the_original_tile():
    size = 6
    ids = np.arange(size * 2 * size).reshape(size, 2, size)
    for turn in range(8):
        turned = _turn_array(ids, turn, (0, 2))
        for x in range(size):
            for z in range(size):
                ox, oz = turned_to_original(x, z, size, turn)
                assert turned[x, 1, z] == ids[ox, 1, oz], turn


# --------------------------------------------------------------------------- misc


def test_palette_has_a_colour_per_kind():
    palette = material_palette(VOCAB)
    assert palette.shape == (len(VOCAB), 3)
    assert ((palette >= 0) & (palette <= 1)).all()


def test_quad_indices_without_occlusion():
    indices = quad_indices(np.array([0, 2], dtype=np.uint8))
    assert indices.reshape(2, 6)[0].tolist() == [0, 1, 2, 0, 2, 3]
    assert indices.reshape(2, 6)[1].tolist() == [4, 6, 5, 4, 7, 6]


def test_write_png_is_a_valid_png(tmp_path):
    image = np.zeros((3, 4, 3), dtype=np.uint8)
    image[0, 0] = (255, 0, 0)
    path = tmp_path / "x.png"
    write_png(path, image)
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", data[16:24]) == (4, 3)
    idat = data.index(b"IDAT")
    length = struct.unpack(">I", data[idat - 4: idat])[0]
    raw = zlib.decompress(data[idat + 4: idat + 4 + length])
    assert len(raw) == 3 * (1 + 4 * 3) and raw[1:4] == b"\xff\x00\x00"


# --------------------------------------------------------------------------- selection


MANIFEST = [
    {"file": "a.npz", "region": "r.0.0.mca", "player_voxels": 5, "generated_voxels": 0},
    {"file": "b.npz", "region": "r.0.0.mca", "player_voxels": 0, "generated_voxels": 40},
    {"file": "c.npz", "region": "r.1.0.mca", "player_voxels": 90, "generated_voxels": 3, "ignored_voxels": 7},
    {"file": "d.npz", "region": "r.1.0.mca", "player_voxels": 90, "generated_voxels": 0},
    {"file": "e.npz", "region": "r.2.0.mca", "player_voxels": 0, "generated_voxels": 0},
]


def files(indices):
    return [MANIFEST[i]["file"] for i in indices]


def test_select_positive_sorted_by_player_voxels_ties_in_file_order():
    assert files(select_tiles(MANIFEST, "positive", "desc")) == ["c.npz", "d.npz", "a.npz"]
    assert files(select_tiles(MANIFEST, "positive", "file")) == ["a.npz", "c.npz", "d.npz"]


def test_select_other_filters():
    assert files(select_tiles(MANIFEST, "all", "file")) == ["a.npz", "b.npz", "c.npz", "d.npz", "e.npz"]
    assert files(select_tiles(MANIFEST, "generated", "desc")) == ["b.npz", "c.npz"]
    assert files(select_tiles(MANIFEST, "ignored", "desc")) == ["c.npz"]
    assert files(select_tiles(MANIFEST, "negative", "file")) == ["b.npz", "e.npz"]
    assert files(select_tiles(MANIFEST, "all", "file", region="r.1.0")) == ["c.npz", "d.npz"]
    assert files(select_tiles(MANIFEST, "all", "file", region="r.1.0.mca")) == ["c.npz", "d.npz"]


def test_shuffle_is_a_seeded_permutation():
    first = select_tiles(MANIFEST, "all", "shuffle", seed=3)
    assert sorted(first) == list(range(5))
    assert select_tiles(MANIFEST, "all", "shuffle", seed=3) == first
    with pytest.raises(ValueError):
        select_tiles(MANIFEST, "bogus")


def test_window_order_is_nearest_first_and_clipped():
    assert window_order(5, 100, 2) == [5, 6, 4, 7, 3]
    assert window_order(5, 100, 2, direction=-1) == [5, 4, 6, 3, 7]
    assert window_order(0, 3, 4) == [0, 1, 2]
    assert window_order(0, 0, 4) == []


# --------------------------------------------------------------------------- prefetcher


def wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def test_prefetcher_builds_the_window_in_priority_order():
    built = []
    lock = threading.Lock()

    def build(key):
        with lock:
            built.append(key)
        return f"item-{key}"

    prefetcher = Prefetcher(build, capacity=5, workers=1)
    try:
        prefetcher.request([10, 11, 9, 12, 8])
        assert wait_until(lambda: len(prefetcher) == 5)
        assert built == [10, 11, 9, 12, 8]
        assert prefetcher.get(11) == "item-11"
        assert prefetcher.get(99) is None
        assert prefetcher.pending() == 0
    finally:
        prefetcher.close()


def test_prefetcher_evicts_least_recently_used_keys_outside_the_window():
    prefetcher = Prefetcher(lambda key: key * 10, capacity=4, workers=2)
    try:
        prefetcher.request([0, 1, 2])
        assert wait_until(lambda: set(prefetcher.keys()) == {0, 1, 2})
        prefetcher.get(0)  # 0 is now the most recently used of the old keys
        prefetcher.request([5, 6, 7])
        assert wait_until(lambda: {5, 6, 7} <= set(prefetcher.keys()))
        assert set(prefetcher.keys()) == {0, 5, 6, 7}
        assert prefetcher.evictions == 2
        prefetcher.request([20, 21, 22, 23])
        assert wait_until(lambda: set(prefetcher.keys()) == {20, 21, 22, 23})
        assert len(prefetcher) == 4
    finally:
        prefetcher.close()


def test_prefetcher_wait_builds_an_unrequested_key_and_keeps_errors():
    def build(key):
        if key == "bad":
            raise ValueError("broken tile")
        return key.upper()

    prefetcher = Prefetcher(build, capacity=3, workers=1)
    try:
        assert prefetcher.wait("abc", timeout=5.0) == "ABC"
        error = prefetcher.wait("bad", timeout=5.0)
        assert isinstance(error, BuildError) and "broken tile" in str(error.error)
        prefetcher.invalidate()
        assert len(prefetcher) == 0
    finally:
        prefetcher.close()


def test_prefetcher_drops_results_that_left_the_window_while_building():
    release = threading.Event()

    def build(key):
        if key == "slow":
            release.wait(5.0)
        return key

    prefetcher = Prefetcher(build, capacity=2, workers=1)
    try:
        prefetcher.request(["slow"])
        time.sleep(0.05)
        prefetcher.request(["fast"])
        release.set()
        assert wait_until(lambda: prefetcher.get("fast") == "fast")
        assert prefetcher.get("slow") is None
    finally:
        prefetcher.close()


# --------------------------------------------------------------------------- tile meshes


def make_tile_set(tmp_path: Path) -> Path:
    """A tiny dataset in the tile format: a solid 10-cube build of player planks on a natural floor."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    side = CORE + 2 * MARGIN
    kinds = np.zeros((side, side, side), dtype=np.uint16)
    labels = np.zeros((side, side, side), dtype=np.uint8)
    kinds[:, :3, :] = VOCAB.index("stone")
    build = (slice(MARGIN + 1, MARGIN + 11), slice(3, 13), slice(MARGIN + 1, MARGIN + 11))
    kinds[build] = VOCAB.index("wood_planks")
    labels[build] = 2
    kinds[MARGIN, 3, MARGIN] = VOCAB.index("glass")
    labels[MARGIN, 3, MARGIN] = 255
    small_kinds = np.zeros_like(kinds)
    small_labels = np.zeros_like(labels)
    small_kinds[:, :3, :] = VOCAB.index("stone")
    small_kinds[5, 3, 5] = VOCAB.index("wood_planks")
    small_labels[5, 3, 5] = 2
    marked = np.zeros((CORE, CORE), dtype=np.uint8)
    marked[2:5, 1:3] = 1
    np.savez_compressed(tmp_path / "big.npz", kinds=kinds, labels=labels, marked=marked)
    np.savez_compressed(tmp_path / "small.npz", kinds=small_kinds, labels=small_labels, marked=marked)
    (tmp_path / "config.json").write_text(json.dumps({
        "format": "mcwiz_voxel_tiles_v1", "core_shape": [CORE] * 3, "margin": MARGIN,
        "classes": ["natural", "generated", "player"], "vocab": VOCAB, "air_index": 0, "other_index": 1,
    }))
    (tmp_path / "manifest.json").write_text(json.dumps([
        {"file": "big.npz", "region": "r.0.0.mca", "world_x": 64, "world_y": 0, "world_z": -128, "player_voxels": 1000},
        {"file": "small.npz", "region": "r.0.0.mca", "world_x": 0, "world_y": 64, "world_z": 0, "player_voxels": 1},
    ]))
    return tmp_path


def test_builder_counts_core_labels_and_gates(tmp_path):
    tile_set = load_tile_set(make_tile_set(tmp_path))
    builder = TileMeshBuilder(tile_set)
    big = builder.build("big.npz", MeshState())
    assert big.stats["player"] == 1000 and big.stats["ignored"] == 1 and big.stats["gate"] is True
    assert big.stats["changed"] == 0 and big.stats["marked"] == 6
    small = builder.build("small.npz", MeshState())
    assert small.stats["player"] == 1 and small.stats["gate"] is False
    assert big.indices.max() < len(big.vertices)


def test_builder_overlay_layers(tmp_path):
    tile_set = load_tile_set(make_tile_set(tmp_path))
    builder = TileMeshBuilder(tile_set)
    item = builder.build("big.npz", MeshState())
    assert set(item.overlay_ranges) == set(OVERLAY_LAYERS)
    assert item.overlay_ranges["player"][1] == 6 * (6 * 100)  # the 10-cube's shell, its bottom included
    assert item.overlay_ranges["ignore"][1] == 6 * 6
    assert item.overlay_ranges["generated"][1] == 0
    assert item.overlay_ranges["changed"][1] == 0
    assert item.overlay_ranges["detect"][1] > 0
    first, count = item.overlay_ranges["detect"]
    assert first + count <= len(item.overlay_indices)
    assert item.overlay_indices.max() < len(item.overlay_vertices)
    augmented = builder.build("big.npz", MeshState(naturalize="monolith"))
    assert augmented.overlay_ranges["changed"][1] == augmented.overlay_ranges["player"][1]


def test_builder_hiding_layers_changes_geometry(tmp_path):
    tile_set = load_tile_set(make_tile_set(tmp_path))
    builder = TileMeshBuilder(tile_set)
    no_natural = builder.build("big.npz", MeshState(hide_natural=True))
    assert set(np.unique(no_natural.vertices["label"]).tolist()) == {2, 255}
    assert no_natural.stats["faces"] == 6 * 100 + 6
    no_margin = builder.build("big.npz", MeshState(show_margin=False))
    assert not (no_margin.vertices["flags"] & FLAG_MARGIN).any()
    assert (no_margin.vertices["pos"] >= MARGIN).all() and (no_margin.vertices["pos"] <= MARGIN + CORE).all()
    cut = builder.build("big.npz", MeshState(y_cut=5))
    assert cut.vertices["pos"][:, 1].max() <= 5
    assert cut.overlay_vertices["pos"][:, 1].max() <= 5.1


def test_builder_naturalization_preview_uses_the_trainer_rule(tmp_path):
    tile_set = load_tile_set(make_tile_set(tmp_path))
    builder = TileMeshBuilder(tile_set)
    planks = VOCAB.index("wood_planks")
    for mode in ("monolith", "capped", "patches", "hybrid"):
        item = builder.build("big.npz", MeshState(naturalize=mode, aug_seed=1))
        assert item.stats["changed"] == 1000, mode
        player = item.vertices[item.vertices["label"] == 2]
        assert planks not in set(player["kind"].tolist()), mode
        natural = item.vertices[item.vertices["label"] == 0]
        assert set(natural["kind"].tolist()) == {VOCAB.index("stone")}, mode
        again = builder.build("big.npz", MeshState(naturalize=mode, aug_seed=1))
        assert np.array_equal(again.vertices, item.vertices), mode
        assert (item.vertices["flags"][item.vertices["label"] == 2] & FLAG_CHANGED).all()
        assert (item.original_kinds[item.labels == 2] == planks).all()
    small = builder.build("small.npz", MeshState(naturalize="monolith"))
    assert small.stats["changed"] == 0


def test_builder_turn_rotates_kinds_and_marked_columns(tmp_path):
    tile_set = load_tile_set(make_tile_set(tmp_path))
    builder = TileMeshBuilder(tile_set)
    plain = builder.build("small.npz", MeshState())
    for turn in range(1, 8):
        turned = builder.build("small.npz", MeshState(turn=turn))
        assert turned.stats["faces"] == plain.stats["faces"]
        assert turned.marked.sum() == plain.marked.sum()
    turned = builder.build("small.npz", MeshState(turn=1))
    assert not np.array_equal(turned.marked, plain.marked)


# --------------------------------------------------------------------------- app logic (no OpenGL)


def test_peek_shows_detection_in_the_original_and_changes_when_augmented(tmp_path):
    app = ViewerApp(load_tile_set(make_tile_set(tmp_path)), radius=1, workers=1)
    try:
        assert app.overlay_layers() == list(LABEL_LAYERS)
        app.buttons = {0, 1}
        assert app.peeking and app.overlay_layers() == ["detect"]
        app.set_state(naturalize="capped")
        assert app.overlay_layers() == ["changed"]
        app.buttons = {0}
        assert not app.peeking
        app.toggle_layer("generated")
        app.show_detect = True
        assert app.overlay_layers() == ["player", "ignore", "detect"]
        app.toggle_all_layers()
        assert app.overlay_layers() == ["detect"]
        app.toggle_all_layers()
        assert app.overlay_layers() == ["player", "ignore", "detect"]
    finally:
        app.prefetcher.close()


def test_hover_describes_kind_label_world_position_and_original_kind(tmp_path):
    tile_set = load_tile_set(make_tile_set(tmp_path))
    app = ViewerApp(tile_set, radius=0, workers=1, state=MeshState(naturalize="monolith"))
    try:
        app.prefetcher.request([app._key_at(0)])
        item = app.prefetcher.wait(app._key_at(0), timeout=10)
        app.displayed_item = item
        info = app.describe_voxel(item, (MARGIN + 1, 3, MARGIN + 1))
        assert info["label"] == "player" and info["changed"] and info["original"] == "wood_planks"
        assert info["world"] == (64 + 1, 0 + 3 - MARGIN, -128 + 1) and info["core"]
        edge = app.describe_voxel(item, (0, 0, 0))
        assert edge["label"] == "natural" and edge["kind"] == "stone" and not edge["core"]
        assert edge["world"] == (64 - MARGIN, -MARGIN, -128 - MARGIN)
        status = app.status()
        assert "AUGMENTED monolith" in status and "player 1000" in status and "gate PASS" in status
    finally:
        app.prefetcher.close()


def test_fly_camera_takes_over_the_orbit_view_and_gives_it_back():
    orbit = OrbitCamera(target=np.array([10.0, 20.0, 30.0]), yaw=0.7, pitch=0.4, distance=50.0)
    fly = FlyCamera.from_orbit(orbit)
    assert np.allclose(fly.eye(), orbit.eye())
    origin, direction = fly.ray(0.0, 0.0, 1.5)
    toward = orbit.target - orbit.eye()
    assert np.allclose(direction / np.linalg.norm(direction), toward / np.linalg.norm(toward), atol=1e-6)
    back = fly.to_orbit(target=orbit.target)
    assert np.allclose(back.eye(), orbit.eye()) and np.isclose(back.distance, 50.0)
    assert np.allclose(back.matrix(1.5), orbit.matrix(1.5))


def test_fly_camera_moves_like_minecraft_spectator():
    fly = FlyCamera(position=np.zeros(3), yaw=0.0, pitch=1.0, speed=10.0)
    assert np.allclose(fly.forward()[[0, 2]] / np.linalg.norm(fly.forward()[[0, 2]]), [0.0, -1.0])
    assert fly.move(0.1, forward=1, right=0, up=0)
    assert np.allclose(fly.position, [0.0, 0.0, -1.0])  # horizontal although looking down
    fly.position = np.zeros(3)
    fly.move(0.1, forward=0, right=1, up=0, sprint=True)
    assert np.allclose(fly.position, [2.5, 0.0, 0.0])
    fly.position = np.zeros(3)
    fly.move(0.1, forward=0, right=0, up=-1)
    assert np.allclose(fly.position, [0.0, -1.0, 0.0])
    assert not fly.move(0.1, 0, 0, 0)
    fly.look(dx=100, dy=0)  # mouse right turns right: forward swings toward +X
    assert fly.forward()[0] > 0
    fly.change_speed(100)
    assert fly.speed == 120.0


def test_spectator_toggle_keeps_the_view_and_aims_with_the_crosshair(tmp_path):
    app = ViewerApp(load_tile_set(make_tile_set(tmp_path)), radius=0, workers=1)
    try:
        app.prefetcher.request([app._key_at(0)])
        app.displayed_item = app.prefetcher.wait(app._key_at(0), timeout=10)
        from mcwiz_data.detection.voxel_viewer import default_camera

        app.camera = default_camera(app.displayed_item.kinds.shape)
        app.toggle_spectator()
        assert app.spectator and np.allclose(app.view_camera.eye(), app.camera.eye())
        app.window_size = (200, 200)
        app.update_hover((200, 200))  # no cursor: the crosshair picks
        assert app.hover is not None
        target = np.array(app.hover["voxel"]) + 0.5
        app.toggle_spectator()
        assert not app.spectator and np.linalg.norm(app.camera.target - target) < 1.0  # on the line of sight
        app.toggle_spectator()
        app.reset_camera()  # R in spectator flies to the default view
        assert np.allclose(app.view_camera.eye(), app.camera.eye())
        assert "SPECTATOR" in app.status()
    finally:
        app.prefetcher.close()


# --------------------------------------------------------------------------- OpenGL smoke


def _gl_available():
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no OpenGL 3.3 context: {error}")
    ctx.release()


def test_headless_render_of_a_synthetic_tile(tmp_path):
    _gl_available()
    from mcwiz_data.detection.voxel_viewer import render_tile_png

    data_dir = make_tile_set(tmp_path / "tiles")
    stats = render_tile_png(data_dir, tmp_path / "out.png", "big.npz", (320, 240), hover=(160, 120))
    assert (tmp_path / "out.png").read_bytes()[:4] == b"\x89PNG"
    assert stats["non_background_pixels"] > 2000
    assert stats["hover"] is not None
    # Without a Minecraft jar blocks fall back to flat colours and there is no HUD.
    flat = render_tile_png(data_dir, tmp_path / "flat.png", "big.npz", (320, 240), textures=False)
    assert flat["textured"] is False and flat["hud"] is False and flat["non_background_pixels"] > 2000


def test_back_face_culling_does_not_change_the_image(tmp_path):
    _gl_available()
    import moderngl

    from mcwiz_data.detection.voxel_viewer import TileRenderer, default_camera, read_framebuffer

    tile_set = load_tile_set(make_tile_set(tmp_path))
    item = TileMeshBuilder(tile_set).build("big.npz", MeshState())
    ctx = moderngl.create_standalone_context(require=330)
    try:
        size = (200, 160)
        fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer(size)], depth_attachment=ctx.depth_renderbuffer(size))
        fbo.use()
        images = []
        for cull in (False, True):
            renderer = TileRenderer(ctx, tile_set.vocab, tile_set.margin, tile_set.core_shape, None, cull=cull)
            gpu = renderer.upload(item)
            camera = default_camera(renderer.tile_shape)
            renderer.draw_scene(gpu, camera.matrix(size[0] / size[1]), layers=(), show_box=False)
            images.append(read_framebuffer(fbo, *size).astype(int))
            gpu.release()
        assert np.abs(images[0] - images[1]).max() <= 2
    finally:
        ctx.release()


@pytest.mark.skipif(not (REAL_TILES / "manifest.json").exists(), reason="real voxel tiles not on this machine")
def test_headless_render_of_a_real_tile(tmp_path):
    _gl_available()
    from mcwiz_data.detection.voxel_viewer import render_tile_png

    for name, kwargs in (
        ("labels", {}),
        ("peek", {"peek": True}),
        ("augmented_peek", {"state": MeshState(naturalize="capped"), "peek": True}),
        ("hidden", {"state": MeshState(hide_natural=True), "xray": False}),
    ):
        stats = render_tile_png(REAL_TILES, tmp_path / f"{name}.png", None, (480, 360), **kwargs)
        assert stats["player"] > 0, name
        assert stats["faces"] > 1000, name
        assert stats["overlay_faces"] > 0, name
        assert stats["non_background_pixels"] > 10000, name


def test_window_smoke_with_prefetch(tmp_path):
    _gl_available()
    glfw = pytest.importorskip("glfw")
    if not glfw.init():
        pytest.skip("glfw cannot initialise")
    glfw.terminate()
    data_dir = REAL_TILES if (REAL_TILES / "manifest.json").exists() else make_tile_set(tmp_path)
    app = ViewerApp(load_tile_set(data_dir), radius=2, workers=2, size=(320, 240))
    app.run(max_frames=30, visible=False)
    assert app.displayed is not None
    assert app.prefetcher.builds >= 1
    assert app.gpu == {}  # released on exit
    assert "[1/" in app.status()
