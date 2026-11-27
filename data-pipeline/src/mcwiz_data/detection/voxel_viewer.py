"""A fast native OpenGL viewer for voxel tile datasets (`mcwiz_voxel_tiles_v1`).

Run it with::

    python -m mcwiz_data.detection.voxel_viewer D:\\Projects\\MCwiz-data\\voxel\\tiles_v1

What it shows is exactly what the voxel model is trained on: the whole tile of
80 x 80 x 80 voxels, a core of 64^3 (the yellow box, which is one tile of the
first stage in one 64-block Y window) and a margin of 8 on every side (shown
desaturated: the model sees it as context, the loss never counts it).

Blocks are always drawn with their Minecraft textures, read from the local
client jar (`voxel_textures`); a kind without a texture gets the game's missing
texture. Labels are not colours of the blocks but an ESP overlay on top of
them: a translucent shell around every class (player, generated, ignore) with
its outline, bright where it is visible and faint where it is behind other
blocks (x-ray). Holding both mouse buttons (or Space) peeks at what depends on
the view: in the original tile the columns the first stage marked, as pillars
through the core; in an augmented tile, which already shows the new block
kinds, the blocks the augmentation changed.

The module splits into a part without OpenGL (tile selection, meshing,
picking, the prefetcher), which the tests cover, and the window, which needs
`moderngl` and `glfw` and imports them only when it starts.

Meshing: only the visible faces of a tile are drawn, each with ambient
occlusion at its corners, a shade by direction, and outward winding so the GPU
can cull back faces. A vertex is 8 bytes (position, direction, occlusion,
flags, kind, label); textures and overlay colours are looked up in shaders.

Prefetching: background threads load the tiles around the current one in the
filtered list (8 either side by default) and build their meshes and overlays
into an LRU cache a little larger than that window; the window uploads ready
meshes to the GPU and releases those the cache has dropped. Mesh keys include
the display state that changes geometry (hidden natural, margin, fluids, Y cut,
augmentation, quarter turn), so returning to an earlier state is a cache hit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
import sys
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Hashable, Iterable, Sequence

import numpy as np

from mcwiz_data.detection.voxel_model import CLASS_GENERATED, CLASS_NATURAL, CLASS_PLAYER

LABEL_IGNORE = 255
LABEL_NAMES = {CLASS_NATURAL: "natural", CLASS_GENERATED: "generated", CLASS_PLAYER: "player", LABEL_IGNORE: "ignore"}
AIR_KIND, OTHER_KIND, OUTSIDE_KIND = "air", "<other>", "<outside>"
FLUID_KINDS = ("water", "lava", "bubble_column")

FILTERS = ("positive", "all", "generated", "ignored", "negative")
ORDERS = ("desc", "file", "shuffle")
NATURAL_MODES = ("show", "dim", "hide")
NATURALIZE_CYCLE = ("off", "monolith", "capped", "patches", "hybrid")
Y_CUT_STEP = 4

# Overlay layers, in drawing order. The first three are label classes the user toggles,
# `changed` and `detect` are what a peek shows in the augmented and the original view.
LABEL_LAYERS = ("player", "generated", "ignore")
OVERLAY_LAYERS = (*LABEL_LAYERS, "changed", "detect")
LAYER_COLORS = {
    "player": (0.20, 1.00, 0.55),
    "generated": (1.00, 0.58, 0.10),
    "ignore": (1.00, 0.22, 0.80),
    "changed": (0.25, 0.85, 1.00),
    "detect": (1.00, 0.92, 0.20),
}
LAYER_KEYS = {"player": "1", "generated": "2", "ignore": "3", "detect": "K"}
OVERLAY_INFLATE = 0.02

# Faces by (axis, sign); the index is the direction id stored in a vertex.
FACE_DIRECTIONS = ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))
FACE_NORMALS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float32)
# Brightness by direction: +X, -X, top, bottom, +Z, -Z.
DIRECTION_SHADE = (0.80, 0.72, 1.00, 0.48, 0.64, 0.86)
# Corners of a face in its two tangent axes, in order around the quad.
FACE_CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))
# The corners above run counter-clockwise around e_u x e_v, which is +X, -Y, +Z for the
# three axes; faces whose outward normal points the other way are wound in reverse.
FACE_FLIPPED = np.array([False, True, True, False, False, True])
# Triangles of a quad: split along 0-2 or 1-3, each in both windings.
_QUAD_SPLITS = np.array(
    [[0, 1, 2, 0, 2, 3], [1, 2, 3, 1, 3, 0], [0, 2, 1, 0, 3, 2], [1, 3, 2, 1, 0, 3]], dtype=np.uint32,
)

VERTEX_DTYPE = np.dtype(
    [("pos", "u1", (3,)), ("flags", "u1"), ("kind", "<u2"), ("label", "u1"), ("pad", "u1")]
)
FLAG_MARGIN = 1 << 5
FLAG_CHANGED = 1 << 6
OVERLAY_DTYPE = np.dtype([("pos", "<f4", (3,)), ("dir", "u1"), ("edges", "u1"), ("pad", "u1", (2,))])

BACKGROUND = (0.105, 0.115, 0.135)


# --------------------------------------------------------------------------- dataset


@dataclass
class TileSet:
    """The config and manifest of one tile directory."""

    data_dir: Path
    config: dict
    manifest: list[dict]

    @property
    def vocab(self) -> list[str]:
        return [str(name) for name in self.config["vocab"]]

    @property
    def margin(self) -> int:
        return int(self.config.get("margin", 0))

    @property
    def core_shape(self) -> tuple[int, int, int]:
        return tuple(int(side) for side in self.config.get("core_shape", (64, 64, 64)))  # type: ignore[return-value]


def load_tile_set(data_dir: str | Path) -> TileSet:
    data_dir = Path(data_dir)
    config = json.loads((data_dir / "config.json").read_text())
    if "vocab" not in config and config.get("vocab_path"):
        vocab = json.loads(Path(config["vocab_path"]).read_text())
        config["vocab"] = vocab["vocab"] if isinstance(vocab, dict) else vocab
    manifest = json.loads((data_dir / "manifest.json").read_text())
    if isinstance(manifest, dict):
        manifest = manifest.get("tiles", [])
    return TileSet(data_dir, config, list(manifest))


def _count(entry: dict, key: str) -> int:
    return int(entry.get(key) or 0)


def select_tiles(
    manifest: Sequence[dict],
    filter_mode: str = "positive",
    order: str = "desc",
    seed: int = 0,
    region: str | None = None,
) -> list[int]:
    """Indices into `manifest` of the tiles a filter keeps, in the requested order.

    `positive`: player voxels > 0; `generated`: generated voxels > 0; `ignored`:
    ignored voxels > 0 (needs `ignored_voxels` in the manifest); `negative`: no
    player voxel; `all`: every tile. `desc` sorts by the count the filter is
    about (player voxels for `positive` and `all`), ties in file order; `file`
    keeps the manifest order; `shuffle` is a seeded permutation.
    """
    if filter_mode not in FILTERS:
        raise ValueError(f"unknown filter {filter_mode!r}, expected one of {FILTERS}")
    if order not in ORDERS:
        raise ValueError(f"unknown order {order!r}, expected one of {ORDERS}")
    wanted_region = None if region is None else region.removesuffix(".mca")
    keep = {
        "positive": lambda e: _count(e, "player_voxels") > 0,
        "all": lambda e: True,
        "generated": lambda e: _count(e, "generated_voxels") > 0,
        "ignored": lambda e: _count(e, "ignored_voxels") > 0,
        "negative": lambda e: _count(e, "player_voxels") == 0,
    }[filter_mode]
    indices = [
        i for i, entry in enumerate(manifest)
        if keep(entry) and (wanted_region is None or str(entry.get("region", "")).removesuffix(".mca") == wanted_region)
    ]
    if order == "desc":
        sort_key = {
            "positive": "player_voxels",
            "all": "player_voxels",
            "generated": "generated_voxels",
            "ignored": "ignored_voxels",
            "negative": "generated_voxels",
        }[filter_mode]
        indices.sort(key=lambda i: -_count(manifest[i], sort_key))
    elif order == "shuffle":
        random.Random(seed).shuffle(indices)
    return indices


class TileStore:
    """Thread-safe LRU of raw tile arrays, so a change of display state does not re-read the disk."""

    def __init__(self, data_dir: str | Path, capacity: int = 48):
        self.data_dir = Path(data_dir)
        self.capacity = int(capacity)
        self._cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._lock = threading.Lock()

    def load(self, file: str) -> dict[str, np.ndarray]:
        with self._lock:
            if file in self._cache:
                self._cache.move_to_end(file)
                return self._cache[file]
        with np.load(self.data_dir / file) as data:
            arrays = {name: data[name] for name in data.files}
        with self._lock:
            self._cache[file] = arrays
            while len(self._cache) > self.capacity:
                self._cache.popitem(last=False)
        return arrays


# --------------------------------------------------------------------------- meshing


@dataclass
class FaceMesh:
    """Visible faces: the voxel each belongs to, its direction id, and occlusion (0 dark .. 3 open) per corner."""

    voxels: np.ndarray  # (F, 3) int32
    direction: np.ndarray  # (F,) uint8
    ao: np.ndarray  # (F, 4) uint8

    def __len__(self) -> int:
        return int(len(self.direction))


def _corner_offsets() -> np.ndarray:
    """(6, 4, 3) vertex offsets from a voxel's minimum corner for every direction and face corner."""
    table = np.zeros((6, 4, 3), dtype=np.int32)
    for d, (axis, sign) in enumerate(FACE_DIRECTIONS):
        u, v = [a for a in range(3) if a != axis]
        for c, (du, dv) in enumerate(FACE_CORNERS):
            table[d, c, axis] = 1 if sign > 0 else 0
            table[d, c, u] = du
            table[d, c, v] = dv
    return table


CORNER_OFFSETS = _corner_offsets()
CORNER_OFFSETS_U8 = CORNER_OFFSETS.astype(np.uint8)
# Overlay corners pushed out of the block face along the normal.
OVERLAY_CORNERS = (CORNER_OFFSETS + OVERLAY_INFLATE * FACE_NORMALS[:, None, :]).astype(np.float32)


def _open_faces(mask: np.ndarray):
    """For every direction, the voxels of `mask` whose neighbour that way is not in `mask`.

    Yields `(direction, axis, sign, u, v, coords, centre, flat, strides)`, where
    `flat` is the mask padded by one empty voxel and raveled, `centre` the flat
    index of each voxel in it, and `strides` the flat strides of the padded array.
    """
    mask = np.ascontiguousarray(mask, dtype=bool)
    sx, sy, sz = mask.shape
    pad = np.pad(mask, 1)
    flat = pad.ravel()
    strides = np.array([(sy + 2) * (sz + 2), sz + 2, 1], dtype=np.int64)
    for d, (axis, sign) in enumerate(FACE_DIRECTIONS):
        lo = [1, 1, 1]
        lo[axis] += sign
        neighbour = pad[lo[0]:lo[0] + sx, lo[1]:lo[1] + sy, lo[2]:lo[2] + sz]
        xs, ys, zs = np.nonzero(mask & ~neighbour)
        if len(xs) == 0:
            continue
        coords = np.stack([xs, ys, zs], axis=1).astype(np.int32)
        centre = (coords.astype(np.int64) + 1) @ strides
        u, v = [a for a in range(3) if a != axis]
        yield d, axis, sign, u, v, coords, centre, flat, strides


def _bounding_box(mask: np.ndarray) -> list[tuple[int, int]] | None:
    """Per axis the half-open range holding every True voxel, or None for an empty mask."""
    box = []
    for axis in range(3):
        present = np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))[0]
        if len(present) == 0:
            return None
        box.append((int(present[0]), int(present[-1]) + 1))
    return box


def _empty_mesh() -> FaceMesh:
    return FaceMesh(np.zeros((0, 3), np.int32), np.zeros(0, np.uint8), np.zeros((0, 4), np.uint8))


def mesh_faces(shown: np.ndarray) -> FaceMesh:
    """The faces of `shown` voxels whose neighbour in that direction is not shown, with corner occlusion.

    Outside the array counts as empty, so the faces on the border of the array
    are drawn. Occlusion follows the usual rule for a face corner: with both
    side neighbours in the layer in front of the face solid it is 0, otherwise
    3 minus the number of solid side and diagonal neighbours.
    """
    voxels, directions, aos = [], [], []
    for d, axis, sign, u, v, coords, centre, flat, strides in _open_faces(shown):
        front = centre + sign * strides[axis]
        ao = np.empty((len(coords), 4), dtype=np.uint8)
        for c, (du, dv) in enumerate(FACE_CORNERS):
            su, sv = (2 * du - 1) * strides[u], (2 * dv - 1) * strides[v]
            side_u = flat[front + su]
            side_v = flat[front + sv]
            diagonal = flat[front + su + sv]
            value = 3 - (side_u.astype(np.uint8) + side_v + diagonal)
            value[side_u & side_v] = 0
            ao[:, c] = value
        voxels.append(coords)
        directions.append(np.full(len(coords), d, dtype=np.uint8))
        aos.append(ao)
    if not voxels:
        return _empty_mesh()
    return FaceMesh(np.concatenate(voxels), np.concatenate(directions), np.concatenate(aos))


def shell_faces(mask: np.ndarray) -> tuple[FaceMesh, np.ndarray]:
    """The outer faces of a region and, per face, which of its 4 edges are outline edges.

    Edge bits: 1 at the corner edge 0-1 (side -v), 2 at 1-2 (+u), 4 at 2-3 (+v),
    8 at 3-0 (-u). An edge is an outline unless the shell goes on flat past it,
    that is unless the voxel beside it is in the region and has no region voxel
    in front of it. Occlusion is not computed (all 3).
    """
    mask = np.asarray(mask, dtype=bool)
    box = _bounding_box(mask)
    if box is None:
        return _empty_mesh(), np.zeros(0, dtype=np.uint8)
    lo = np.array([lo for lo, _ in box], dtype=np.int32)
    mask = mask[tuple(slice(a, b) for a, b in box)]
    voxels, directions, edges = [], [], []
    for d, axis, sign, u, v, coords, centre, flat, strides in _open_faces(mask):
        normal = sign * strides[axis]
        bits = np.zeros(len(coords), dtype=np.uint8)
        for bit, step in enumerate((-strides[v], strides[u], strides[v], -strides[u])):
            continues = flat[centre + step] & ~flat[centre + step + normal]
            bits |= np.where(continues, 0, 1 << bit).astype(np.uint8)
        voxels.append(coords + lo)
        directions.append(np.full(len(coords), d, dtype=np.uint8))
        edges.append(bits)
    if not voxels:
        return _empty_mesh(), np.zeros(0, dtype=np.uint8)
    direction = np.concatenate(directions)
    mesh = FaceMesh(np.concatenate(voxels), direction, np.full((len(direction), 4), 3, dtype=np.uint8))
    return mesh, np.concatenate(edges)


def quad_indices(direction: np.ndarray, ao: np.ndarray | None = None) -> np.ndarray:
    """uint32 triangle indices, 6 per face of 4 vertices, wound so that the front of every face points outward.

    With occlusion given, the quad is split along the diagonal with more light,
    which keeps the occlusion gradient from turning into a crease.
    """
    count = len(direction)
    if count == 0:
        return np.zeros(0, dtype=np.uint32)
    split = np.zeros(count, dtype=np.int64)
    if ao is not None:
        a = ao.astype(np.int16)
        split = np.where(a[:, 0] + a[:, 2] >= a[:, 1] + a[:, 3], 0, 1)
    choice = split + 2 * FACE_FLIPPED[direction].astype(np.int64)
    base = (np.arange(count, dtype=np.uint32) * 4)[:, None]
    return (base + _QUAD_SPLITS[choice]).reshape(-1).astype(np.uint32)


def pack_vertices(
    mesh: FaceMesh,
    kinds: np.ndarray,
    labels: np.ndarray,
    margin_mask: np.ndarray | None = None,
    changed_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (`VERTEX_DTYPE`, 4 per face) and uint32 triangle indices (6 per face)."""
    count = len(mesh)
    if count == 0:
        return np.zeros(0, dtype=VERTEX_DTYPE), np.zeros(0, dtype=np.uint32)
    x, y, z = mesh.voxels[:, 0], mesh.voxels[:, 1], mesh.voxels[:, 2]
    face_flags = mesh.direction.astype(np.uint8)
    if margin_mask is not None:
        face_flags |= margin_mask[x, y, z].astype(np.uint8) << 5
    if changed_mask is not None:
        face_flags |= changed_mask[x, y, z].astype(np.uint8) << 6
    kind = kinds[x, y, z].astype(np.uint16)
    out = np.empty((count, 4, VERTEX_DTYPE.itemsize), dtype=np.uint8)
    out[:, :, 0:3] = (mesh.voxels.astype(np.uint8)[:, None, :] + CORNER_OFFSETS_U8[mesh.direction])
    out[:, :, 3] = face_flags[:, None] | (mesh.ao << 3)
    out[:, :, 4] = (kind & 0xFF).astype(np.uint8)[:, None]
    out[:, :, 5] = (kind >> 8).astype(np.uint8)[:, None]
    out[:, :, 6] = labels[x, y, z].astype(np.uint8)[:, None]
    out[:, :, 7] = 0
    return out.reshape(-1).view(VERTEX_DTYPE), quad_indices(mesh.direction, mesh.ao)


def pack_overlay(mesh: FaceMesh, edges: np.ndarray, inflate: float = OVERLAY_INFLATE) -> tuple[np.ndarray, np.ndarray]:
    """Overlay vertices (`OVERLAY_DTYPE`, 4 per face, pushed `inflate` out of the block face) and indices."""
    count = len(mesh)
    if count == 0:
        return np.zeros(0, dtype=OVERLAY_DTYPE), np.zeros(0, dtype=np.uint32)
    corners = OVERLAY_CORNERS if inflate == OVERLAY_INFLATE else (
        CORNER_OFFSETS + inflate * FACE_NORMALS[:, None, :]).astype(np.float32)
    out = np.empty((count, 4, 4), dtype=np.float32)
    out[:, :, :3] = mesh.voxels.astype(np.float32)[:, None, :] + corners[mesh.direction]
    tail = out.view(np.uint8)[:, :, 12:16]
    tail[:, :, 0] = mesh.direction[:, None]
    tail[:, :, 1] = edges.astype(np.uint8)[:, None]
    tail[:, :, 2:] = 0
    return out.reshape(-1).view(OVERLAY_DTYPE), quad_indices(mesh.direction)


# --------------------------------------------------------------------------- picking


def raycast(shown: np.ndarray, origin: Sequence[float], direction: Sequence[float]) -> tuple[int, int, int] | None:
    """The first voxel of `shown` that a ray hits, voxel (i, j, k) filling [i, i + 1) x [j, j + 1) x [k, k + 1)."""
    origin = np.asarray(origin, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm == 0.0:
        return None
    direction = direction / norm
    size = np.array(shown.shape, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(direction != 0.0, 1.0 / direction, np.inf)
        t1 = (0.0 - origin) * inv
        t2 = (size - origin) * inv
    t_near = float(np.max(np.nan_to_num(np.minimum(t1, t2), nan=-np.inf)))
    t_far = float(np.min(np.nan_to_num(np.maximum(t1, t2), nan=np.inf)))
    if t_far < max(t_near, 0.0):
        return None
    t = max(t_near, 0.0) + 1e-6
    point = origin + direction * t
    cell = [min(int(math.floor(point[a])), int(size[a]) - 1) for a in range(3)]
    step = [1 if direction[a] > 0 else -1 for a in range(3)]
    t_max, t_delta = [], []
    for a in range(3):
        if direction[a] == 0.0:
            t_max.append(math.inf)
            t_delta.append(math.inf)
        else:
            boundary = cell[a] + (1 if step[a] > 0 else 0)
            t_max.append(t + (boundary - point[a]) / direction[a])
            t_delta.append(abs(1.0 / direction[a]))
    limit = int(size.sum()) + 3
    for _ in range(limit):
        if not all(0 <= cell[a] < size[a] for a in range(3)):
            return None
        if shown[cell[0], cell[1], cell[2]]:
            return cell[0], cell[1], cell[2]
        a = int(np.argmin(t_max))
        cell[a] += step[a]
        t_max[a] += t_delta[a]
    return None


def turned_to_original(x: int, z: int, size: int, turn: int) -> tuple[int, int]:
    """X and Z in the untouched tile of a voxel at (x, z) of the tile as `_turn_array` turned it."""
    if turn >= 4:
        x = size - 1 - x
    for _ in range(turn % 4):
        x, z = z, size - 1 - x
    return x, z


# --------------------------------------------------------------------------- colours


_DYES = {
    "white": (0.92, 0.92, 0.92), "orange": (0.95, 0.50, 0.10), "magenta": (0.75, 0.30, 0.75),
    "light_blue": (0.40, 0.70, 0.90), "yellow": (0.98, 0.85, 0.20), "lime": (0.50, 0.80, 0.15),
    "pink": (0.95, 0.60, 0.70), "light_gray": (0.62, 0.62, 0.60), "gray": (0.30, 0.32, 0.35),
    "cyan": (0.10, 0.55, 0.60), "purple": (0.45, 0.20, 0.65), "blue": (0.20, 0.25, 0.65),
    "brown": (0.45, 0.30, 0.18), "green": (0.30, 0.42, 0.12), "red": (0.65, 0.15, 0.13),
    "black": (0.08, 0.08, 0.10),
}
# First match wins, so the more specific tokens come first.
_MATERIAL_TOKENS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("bubble_column", (0.25, 0.45, 0.90)),
    ("water", (0.18, 0.38, 0.88)),
    ("lava", (1.00, 0.42, 0.05)),
    ("magma", (0.75, 0.30, 0.10)),
    ("diamond", (0.35, 0.90, 0.88)),
    ("emerald", (0.20, 0.80, 0.35)),
    ("lapis", (0.15, 0.30, 0.75)),
    ("redstone", (0.80, 0.08, 0.05)),
    ("coal", (0.18, 0.18, 0.18)),
    ("gold", (0.95, 0.80, 0.22)),
    ("copper", (0.78, 0.47, 0.32)),
    ("iron", (0.80, 0.78, 0.75)),
    ("amethyst", (0.62, 0.42, 0.85)),
    ("sculk", (0.06, 0.22, 0.28)),
    ("packed_ice", (0.55, 0.72, 0.95)),
    ("blue_ice", (0.45, 0.65, 0.98)),
    ("ice", (0.62, 0.80, 0.98)),
    ("snow", (0.95, 0.97, 1.00)),
    ("glass", (0.72, 0.90, 0.95)),
    ("torch", (1.00, 0.88, 0.40)),
    ("lantern", (1.00, 0.80, 0.40)),
    ("glowstone", (1.00, 0.85, 0.45)),
    ("froglight", (0.98, 0.92, 0.60)),
    ("shroomlight", (1.00, 0.65, 0.30)),
    ("lamp", (1.00, 0.75, 0.35)),
    ("obsidian", (0.12, 0.06, 0.20)),
    ("bedrock", (0.18, 0.18, 0.18)),
    ("blackstone", (0.16, 0.13, 0.16)),
    ("deepslate", (0.30, 0.30, 0.33)),
    ("mossy_cobblestone", (0.40, 0.48, 0.35)),
    ("cobble", (0.44, 0.44, 0.44)),
    ("stone_brick", (0.52, 0.52, 0.52)),
    ("mud_brick", (0.55, 0.42, 0.33)),
    ("brick", (0.62, 0.30, 0.24)),
    ("basalt", (0.30, 0.30, 0.32)),
    ("tuff", (0.42, 0.43, 0.38)),
    ("calcite", (0.88, 0.88, 0.86)),
    ("dripstone", (0.55, 0.43, 0.36)),
    ("andesite", (0.55, 0.55, 0.55)),
    ("diorite", (0.76, 0.76, 0.76)),
    ("granite", (0.60, 0.42, 0.35)),
    ("prismarine", (0.35, 0.65, 0.58)),
    ("quartz", (0.92, 0.90, 0.86)),
    ("purpur", (0.65, 0.48, 0.65)),
    ("end_stone", (0.86, 0.86, 0.62)),
    ("netherrack", (0.45, 0.15, 0.15)),
    ("nether", (0.35, 0.10, 0.12)),
    ("red_sand", (0.75, 0.40, 0.18)),
    ("sand", (0.86, 0.80, 0.56)),
    ("gravel", (0.52, 0.49, 0.47)),
    ("clay", (0.60, 0.62, 0.68)),
    ("terracotta", (0.62, 0.40, 0.30)),
    ("concrete", (0.60, 0.60, 0.60)),
    ("grass_block", (0.36, 0.62, 0.25)),
    ("mycelium", (0.45, 0.38, 0.45)),
    ("podzol", (0.40, 0.28, 0.15)),
    ("farmland", (0.38, 0.25, 0.14)),
    ("dirt_path", (0.55, 0.45, 0.25)),
    ("mud", (0.25, 0.22, 0.22)),
    ("dirt", (0.45, 0.32, 0.20)),
    ("moss", (0.35, 0.50, 0.20)),
    ("leaves", (0.20, 0.50, 0.16)),
    ("coral", (0.90, 0.40, 0.60)),
    ("mushroom", (0.72, 0.60, 0.52)),
    ("stripped", (0.72, 0.55, 0.35)),
    ("_log", (0.40, 0.28, 0.15)),
    ("_stem", (0.40, 0.28, 0.15)),
    ("_wood", (0.40, 0.28, 0.15)),
    ("hyphae", (0.40, 0.20, 0.30)),
    ("planks", (0.70, 0.55, 0.30)),
    ("chest", (0.62, 0.42, 0.18)),
    ("barrel", (0.55, 0.38, 0.20)),
    ("rail", (0.62, 0.52, 0.42)),
    ("wood", (0.66, 0.50, 0.28)),
    ("wool", (0.85, 0.85, 0.85)),
    ("stone", (0.50, 0.50, 0.50)),
    ("grass", (0.30, 0.62, 0.20)),
    ("fern", (0.28, 0.55, 0.20)),
    ("vine", (0.22, 0.48, 0.15)),
    ("kelp", (0.20, 0.45, 0.25)),
    ("seagrass", (0.20, 0.50, 0.25)),
)


def _name_hash(name: str) -> float:
    return int.from_bytes(hashlib.md5(name.encode()).digest()[:4], "little") / 2**32


def kind_color(name: str) -> tuple[float, float, float]:
    """A plausible colour for a block kind of the vocabulary, slightly varied per kind."""
    if name in (AIR_KIND, OUTSIDE_KIND):
        return (0.0, 0.0, 0.0)
    if name == OTHER_KIND:
        return (0.85, 0.20, 0.85)
    base: tuple[float, float, float] | None = None
    for dye in sorted(_DYES, key=len, reverse=True):
        if name.startswith(dye + "_"):
            base = _DYES[dye]
            break
    if base is None:
        for token, color in _MATERIAL_TOKENS:
            if token in name:
                base = color
                break
    h = _name_hash(name)
    if base is None:
        # Unknown kinds: a muted colour from the name, so neighbours still read apart.
        hue = h * 6.0
        sector, frac = int(hue) % 6, hue - int(hue)
        a, b, c = 0.35, 0.35 + 0.35 * frac, 0.70 - 0.35 * frac
        base = [(0.70, b, a), (c, 0.70, a), (a, 0.70, b), (a, c, 0.70), (b, a, 0.70), (0.70, a, c)][sector]
    jitter = (h - 0.5) * 0.08
    return tuple(float(min(1.0, max(0.0, channel + jitter))) for channel in base)  # type: ignore[return-value]




def material_palette(vocab: Sequence[str]) -> np.ndarray:
    """(len(vocab), 3) float32 colours by kind: the tint under translucent texels, and the fallback without textures."""
    return np.array([kind_color(str(name)) for name in vocab], dtype=np.float32).reshape(-1, 3)


# --------------------------------------------------------------------------- tile meshes


@dataclass(frozen=True)
class MeshState:
    """The parts of the display state that change geometry or kinds, so they belong to a mesh key."""

    hide_natural: bool = False
    show_margin: bool = True
    hide_fluids: bool = False
    y_cut: int | None = None  # draw voxels with array y < y_cut
    naturalize: str = "off"
    aug_seed: int = 0
    turn: int = 0  # 0..7: quarter turns about Y (turn % 4), mirrored in X when turn >= 4

    @property
    def augmented(self) -> bool:
        return self.naturalize != "off"


@dataclass
class TileMesh:
    file: str
    vertices: np.ndarray
    indices: np.ndarray
    overlay_vertices: np.ndarray
    overlay_indices: np.ndarray
    overlay_ranges: dict[str, tuple[int, int]]  # layer -> (first index, index count)
    marked: np.ndarray | None
    shown: np.ndarray  # for picking, in the turned frame
    kinds: np.ndarray  # as drawn (augmented)
    original_kinds: np.ndarray
    labels: np.ndarray
    stats: dict = field(default_factory=dict)
    build_seconds: float = 0.0


def _turn_array(array: np.ndarray, turn: int, axes: tuple[int, int]) -> np.ndarray:
    array = np.rot90(array, turn % 4, axes=axes)
    if turn >= 4:
        array = array[::-1]
    return np.ascontiguousarray(array)


def detection_pillars(marked: np.ndarray | None, shape: Sequence[int], margin: int) -> np.ndarray:
    """The columns the first stage marked, as pillars through the whole core height (its 64-block Y window)."""
    pillars = np.zeros(tuple(shape), dtype=bool)
    if marked is None or margin < 0:
        return pillars
    sx, sy, sz = (side - 2 * margin for side in shape)
    if marked.shape != (sx, sz):
        return pillars
    pillars[margin:margin + sx, margin:margin + sy, margin:margin + sz] = (marked > 0)[:, None, :]
    return pillars


class TileMeshBuilder:
    """Builds `TileMesh` objects from a tile set; safe to call from several threads."""

    def __init__(self, tile_set: TileSet, store: TileStore | None = None):
        from mcwiz_data.detection.train_voxel import _build_capped_palettes, _build_natural_palettes

        self.tile_set = tile_set
        self.store = store or TileStore(tile_set.data_dir)
        self.vocab = tile_set.vocab
        self.margin = tile_set.margin
        self.natural_palettes = _build_natural_palettes(self.vocab)
        self.capped_palettes = _build_capped_palettes(self.vocab)
        index = {name: i for i, name in enumerate(self.vocab)}
        table_size = max(len(self.vocab), 1) + 1
        self.empty_lut = np.zeros(table_size, dtype=bool)
        self.fluid_lut = np.zeros(table_size, dtype=bool)
        for name in (AIR_KIND, OUTSIDE_KIND):
            if name in index:
                self.empty_lut[index[name]] = True
        for name in FLUID_KINDS:
            if name in index:
                self.fluid_lut[index[name]] = True
        self._torch_lock = threading.Lock()
        self._gate_cache: dict[str, bool] = {}

    def gate(self, file: str, kinds: np.ndarray, labels: np.ndarray) -> bool:
        from mcwiz_data.detection.train_voxel import _is_geometrically_strong_build

        if file not in self._gate_cache:
            self._gate_cache[file] = bool(_is_geometrically_strong_build(kinds, labels, self.margin))
        return self._gate_cache[file]

    def naturalize(self, file: str, kinds: np.ndarray, labels: np.ndarray, mode: str, seed: int) -> np.ndarray:
        """The trainer's naturalization with a fixed mode and a seed per tile, leaving the global torch RNG alone."""
        import torch

        from mcwiz_data.detection.train_voxel import _naturalize_player_materials

        if mode == "off" or not self.natural_palettes:
            return kinds
        tile_seed = int.from_bytes(hashlib.md5(f"{file}:{mode}:{seed}".encode()).digest()[:4], "little")
        with self._torch_lock, torch.random.fork_rng(devices=[]):
            torch.manual_seed(tile_seed)
            return _naturalize_player_materials(
                kinds, labels, self.margin, self.natural_palettes, self.capped_palettes, mode=mode,
            )

    def build(self, file: str, state: MeshState) -> TileMesh:
        started = time.perf_counter()
        arrays = self.store.load(file)
        original, labels = arrays["kinds"], arrays["labels"]
        margin = self.margin
        gate = self.gate(file, original, labels)
        new_kinds = self.naturalize(file, original, labels, state.naturalize, state.aug_seed)
        changed = new_kinds != original

        kinds = _turn_array(new_kinds, state.turn, (0, 2))
        original = _turn_array(original, state.turn, (0, 2))
        labels = _turn_array(labels, state.turn, (0, 2))
        changed = _turn_array(changed, state.turn, (0, 2))
        marked = arrays.get("marked")
        if marked is not None:
            marked = _turn_array(marked, state.turn, (0, 1))

        lookup = np.minimum(kinds, len(self.empty_lut) - 1)
        solid = ~self.empty_lut[lookup]
        shown = solid.copy()
        if state.hide_fluids:
            shown &= ~self.fluid_lut[lookup]
        if state.hide_natural:
            shown &= labels != CLASS_NATURAL
        margin_mask = np.ones(kinds.shape, dtype=bool)
        if margin > 0:
            margin_mask[margin:-margin, margin:-margin, margin:-margin] = False
        if not state.show_margin:
            shown &= ~margin_mask
        if state.y_cut is not None:
            shown[:, max(0, int(state.y_cut)):, :] = False

        mesh = mesh_faces(shown)
        vertices, indices = pack_vertices(mesh, kinds, labels, margin_mask, changed)

        pillars = detection_pillars(marked, kinds.shape, margin)
        if state.y_cut is not None:
            pillars[:, max(0, int(state.y_cut)):, :] = False
        layer_masks = {
            "player": shown & (labels == CLASS_PLAYER),
            "generated": shown & (labels == CLASS_GENERATED),
            "ignore": shown & (labels == LABEL_IGNORE),
            "changed": shown & changed,
            "detect": pillars,
        }
        overlay_vertices, overlay_indices, ranges = [], [], {}
        vertex_count = index_count = 0
        for layer in OVERLAY_LAYERS:
            shell, edges = shell_faces(layer_masks[layer])
            layer_vertices, layer_indices = pack_overlay(shell, edges)
            overlay_vertices.append(layer_vertices)
            overlay_indices.append(layer_indices + np.uint32(vertex_count))
            ranges[layer] = (index_count, len(layer_indices))
            vertex_count += len(layer_vertices)
            index_count += len(layer_indices)

        core = labels[~margin_mask] if margin > 0 else labels.ravel()
        core_solid = solid[~margin_mask] if margin > 0 else solid.ravel()
        stats = {
            "player": int((core == CLASS_PLAYER).sum()),
            "generated": int((core == CLASS_GENERATED).sum()),
            "ignored": int((core == LABEL_IGNORE).sum()),
            "solid": int(core_solid.sum()),
            "faces": len(mesh),
            "overlay_faces": index_count // 6,
            "shown": int(shown.sum()),
            "changed": int(changed.sum()),
            "marked": int((marked > 0).sum()) if marked is not None else 0,
            "gate": gate,
        }
        return TileMesh(
            file, vertices, indices,
            np.concatenate(overlay_vertices), np.concatenate(overlay_indices).astype(np.uint32), ranges,
            marked, shown, kinds, original, labels, stats, time.perf_counter() - started,
        )


# --------------------------------------------------------------------------- prefetch


class BuildError:
    def __init__(self, error: BaseException):
        self.error = error

    def __repr__(self) -> str:
        return f"BuildError({self.error!r})"


class Prefetcher:
    """Builds items for a window of keys on background threads and keeps them in an LRU cache.

    `request(keys)` sets the window, most important key first. Workers build
    the keys of the window that are not cached yet, in that order. The cache
    holds at most `capacity` items; when it is over, it drops the least
    recently used items outside the window first. A build error is kept as a
    `BuildError` item so the key is not retried in a loop.
    """

    def __init__(self, build: Callable[[Hashable], object], capacity: int = 21, workers: int = 2):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._build = build
        self.capacity = int(capacity)
        self._cache: OrderedDict[Hashable, object] = OrderedDict()
        self._wanted: list[Hashable] = []
        self._wanted_set: set[Hashable] = set()
        self._inflight: set[Hashable] = set()
        self._cond = threading.Condition()
        self._closed = False
        self._generation = 0
        self.builds = 0
        self.evictions = 0
        self._threads = [threading.Thread(target=self._run, name=f"voxel-prefetch-{i}", daemon=True) for i in range(workers)]
        for thread in self._threads:
            thread.start()

    def request(self, keys: Iterable[Hashable]) -> None:
        with self._cond:
            self._wanted = list(dict.fromkeys(keys))[: self.capacity]
            self._wanted_set = set(self._wanted)
            self._evict_locked()
            self._cond.notify_all()

    def get(self, key: Hashable) -> object | None:
        """The cached item of `key`, or None when it is not built yet; never blocks."""
        with self._cond:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        return None

    def wait(self, key: Hashable, timeout: float | None = None) -> object | None:
        """Block until `key` is built (adding it to the front of the window if needed)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            if key not in self._wanted_set:
                self._wanted = [key, *self._wanted][: self.capacity]
                self._wanted_set = set(self._wanted)
                self._cond.notify_all()
            while key not in self._cache:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)
            self._cache.move_to_end(key)
            return self._cache[key]

    def keys(self) -> list[Hashable]:
        with self._cond:
            return list(self._cache)

    def pending(self) -> int:
        with self._cond:
            return sum(1 for key in self._wanted if key not in self._cache)

    def invalidate(self) -> None:
        with self._cond:
            self._cache.clear()
            self._generation += 1
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        for thread in self._threads:
            thread.join(timeout=2.0)

    def __len__(self) -> int:
        with self._cond:
            return len(self._cache)

    def _next_key_locked(self) -> Hashable | None:
        for key in self._wanted:
            if key not in self._cache and key not in self._inflight:
                return key
        return None

    def _evict_locked(self) -> None:
        while len(self._cache) > self.capacity:
            victim = next((key for key in self._cache if key not in self._wanted_set), None)
            if victim is None:
                victim = next(iter(self._cache))
            del self._cache[victim]
            self.evictions += 1

    def _run(self) -> None:
        while True:
            with self._cond:
                key = self._next_key_locked()
                while key is None and not self._closed:
                    self._cond.wait()
                    key = self._next_key_locked()
                if self._closed:
                    return
                self._inflight.add(key)
                generation = self._generation
            try:
                item: object = self._build(key)
            except Exception as error:  # noqa: BLE001 - shown in the status line
                item = BuildError(error)
            with self._cond:
                self._inflight.discard(key)
                self.builds += 1
                if generation == self._generation and key in self._wanted_set:
                    self._cache[key] = item
                    self._evict_locked()
                self._cond.notify_all()


def window_order(position: int, total: int, radius: int, direction: int = 1) -> list[int]:
    """Positions `position - radius .. position + radius` clipped to the list, nearest first, leaning to `direction`."""
    order = [position] if 0 <= position < total else []
    first = 1 if direction >= 0 else -1
    for step in range(1, radius + 1):
        for sign in (first, -first):
            candidate = position + sign * step
            if 0 <= candidate < total:
                order.append(candidate)
    return order


# --------------------------------------------------------------------------- rendering (OpenGL)


BLOCK_VERTEX_SHADER = """
#version 330
uniform mat4 u_mvp;
uniform sampler2D u_palette;
uniform usampler2D u_face_layers;
uniform float u_shade[6];
in uvec3 in_pos;
in uint in_flags;
in uint in_kind;
in uint in_label;
out float v_light;
out vec2 v_uv;
flat out vec3 v_material;
flat out uint v_layer;
flat out uint v_label;
flat out uint v_flags;
void main() {
    gl_Position = u_mvp * vec4(vec3(in_pos), 1.0);
    uint dir = in_flags & 7u;
    float ao = float((in_flags >> 3u) & 3u);
    // Four vertices per face, corners (0,0) (1,0) (1,1) (0,1) in the face's tangent axes.
    uint corner = uint(gl_VertexID) & 3u;
    float du = (corner == 1u || corner == 2u) ? 1.0 : 0.0;
    float dv = (corner >= 2u) ? 1.0 : 0.0;
    uint axis = dir / 2u;
    if (axis == 0u) v_uv = vec2(dv, 1.0 - du);       // X faces: tangents Y, Z
    else if (axis == 1u) v_uv = vec2(du, dv);        // top and bottom: X, Z
    else v_uv = vec2(du, 1.0 - dv);                  // Z faces: X, Y
    v_material = texelFetch(u_palette, ivec2(int(in_kind), 0), 0).rgb;
    uvec4 faces = texelFetch(u_face_layers, ivec2(int(in_kind), 0), 0);
    v_layer = dir == 2u ? faces.r : (dir == 3u ? faces.b : faces.g);
    v_label = in_label;
    v_flags = in_flags;
    v_light = u_shade[dir] * (0.45 + 0.55 * ao / 3.0);
}
"""

BLOCK_FRAGMENT_SHADER = """
#version 330
uniform sampler2DArray u_textures;
uniform int u_textured;
uniform int u_natural_mode;
uniform vec3 u_background;
uniform float u_dim;
in float v_light;
in vec2 v_uv;
flat in vec3 v_material;
flat in uint v_layer;
flat in uint v_label;
flat in uint v_flags;
out vec4 f_color;
void main() {
    vec3 color = v_material;
    if (u_textured == 1 && v_layer != 0u) {
        vec4 t = texture(u_textures, vec3(v_uv, float(v_layer)));
        color = mix(v_material * 0.6, t.rgb, t.a);
    }
    if ((v_flags & 32u) != 0u) {  // margin: context the loss never counts
        float grey = dot(color, vec3(0.3, 0.5, 0.2));
        color = mix(color, vec3(grey), 0.65) * 0.62;
    }
    if (v_label == 0u && u_natural_mode == 1) {
        color = mix(color, u_background, 0.7);
    }
    color *= v_light;
    f_color = vec4(mix(color, u_background, u_dim), 1.0);
}
"""

OVERLAY_VERTEX_SHADER = """
#version 330
uniform mat4 u_mvp;
in vec3 in_pos;
in uint in_edges;
out vec2 v_uv;
flat out uint v_edges;
void main() {
    gl_Position = u_mvp * vec4(in_pos, 1.0);
    uint corner = uint(gl_VertexID) & 3u;
    v_uv = vec2((corner == 1u || corner == 2u) ? 1.0 : 0.0, (corner >= 2u) ? 1.0 : 0.0);
    v_edges = in_edges;
}
"""

OVERLAY_FRAGMENT_SHADER = """
#version 330
uniform vec3 u_color;
uniform float u_fill;
uniform float u_line;
uniform float u_whiten;
in vec2 v_uv;
flat in uint v_edges;
out vec4 f_color;
void main() {
    float d = 1.0;
    if ((v_edges & 1u) != 0u) d = min(d, v_uv.y);
    if ((v_edges & 2u) != 0u) d = min(d, 1.0 - v_uv.x);
    if ((v_edges & 4u) != 0u) d = min(d, 1.0 - v_uv.y);
    if ((v_edges & 8u) != 0u) d = min(d, v_uv.x);
    float w = max(fwidth(v_uv.x), fwidth(v_uv.y));
    float line = v_edges == 0u ? 0.0 : 1.0 - smoothstep(w * 0.9, w * 2.3, d);
    line *= clamp(1.6 - w * 3.0, 0.0, 1.0);  // faces of a few pixels: fill only, no solid smear
    float alpha = mix(u_fill, u_line, line);
    f_color = vec4(mix(u_color, vec3(1.0), line * 0.3 * u_whiten), alpha);
}
"""

FLAT_VERTEX_SHADER = """
#version 330
uniform mat4 u_mvp;
in vec3 in_pos;
in vec4 in_color;
out vec4 v_color;
void main() { gl_Position = u_mvp * vec4(in_pos, 1.0); v_color = in_color; }
"""

FLAT_FRAGMENT_SHADER = """
#version 330
in vec4 v_color;
out vec4 f_color;
void main() { f_color = v_color; }
"""

HUD_VERTEX_SHADER = """
#version 330
uniform vec2 u_screen;
in vec2 in_pos;
in vec2 in_uv;
in vec4 in_color;
out vec2 v_uv;
out vec4 v_color;
void main() {
    gl_Position = vec4(in_pos.x / u_screen.x * 2.0 - 1.0, 1.0 - in_pos.y / u_screen.y * 2.0, 0.0, 1.0);
    v_uv = in_uv;
    v_color = in_color;
}
"""

HUD_FRAGMENT_SHADER = """
#version 330
uniform sampler2D u_font;
in vec2 v_uv;
in vec4 v_color;
out vec4 f_color;
void main() {
    if (v_uv.x < 0.0) { f_color = v_color; return; }
    if (texture(u_font, v_uv).a < 0.5) discard;
    f_color = v_color;
}
"""

# Fill and outline opacity of each overlay layer; the pillars are large, so they are fainter.
LAYER_ALPHA = {
    "player": (0.20, 0.95), "generated": (0.22, 0.95), "ignore": (0.28, 1.0),
    "changed": (0.32, 1.0), "detect": (0.10, 0.75),
}
# What remains of the fill and of the outline where a shell is behind other blocks.
XRAY_FILL, XRAY_LINE = 0.3, 0.45
# Without outlines a shell is only its fill, at the same opacity as with them.
NO_OUTLINE_FILL = 1.0


def perspective(fov_y_degrees: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_y_degrees) / 2.0)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0] = f / max(aspect, 1e-6)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right = right / max(np.linalg.norm(right), 1e-9)
    true_up = np.cross(right, forward)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = right, true_up, -forward
    m[:3, 3] = -m[:3, :3] @ eye
    return m


@dataclass
class OrbitCamera:
    target: np.ndarray = field(default_factory=lambda: np.array([40.0, 40.0, 40.0]))
    yaw: float = math.radians(35.0)
    pitch: float = math.radians(30.0)
    distance: float = 152.0

    def eye(self) -> np.ndarray:
        cp = math.cos(self.pitch)
        offset = np.array([cp * math.sin(self.yaw), math.sin(self.pitch), cp * math.cos(self.yaw)])
        return self.target + self.distance * offset

    def basis(self) -> tuple[np.ndarray, np.ndarray]:
        view = look_at(self.eye(), self.target)
        return view[0, :3], view[1, :3]

    def matrix(self, aspect: float) -> np.ndarray:
        far = max(1000.0, self.distance * 4.0)
        return perspective(50.0, aspect, 0.3, far) @ look_at(self.eye(), self.target)

    def ray(self, ndc_x: float, ndc_y: float, aspect: float) -> tuple[np.ndarray, np.ndarray]:
        """Origin and direction of the ray through a point of the screen in normalized device coordinates."""
        return _screen_ray(self.matrix(aspect), ndc_x, ndc_y)

    def orbit(self, dx: float, dy: float) -> None:
        self.yaw -= dx * 0.008
        self.pitch = float(np.clip(self.pitch + dy * 0.008, -1.55, 1.55))

    def pan(self, dx: float, dy: float) -> None:
        right, up = self.basis()
        scale = self.distance * 0.0016
        self.target = self.target - right * dx * scale + up * dy * scale

    def zoom(self, steps: float) -> None:
        self.distance = float(np.clip(self.distance * (0.88 ** steps), 3.0, 2000.0))


def _screen_ray(matrix: np.ndarray, ndc_x: float, ndc_y: float) -> tuple[np.ndarray, np.ndarray]:
    inverse = np.linalg.inv(matrix)
    near = inverse @ np.array([ndc_x, ndc_y, -1.0, 1.0])
    far = inverse @ np.array([ndc_x, ndc_y, 1.0, 1.0])
    near, far = near[:3] / near[3], far[:3] / far[3]
    return near, far - near


# Spectator flight, in blocks per second and as Minecraft has it: Ctrl sprints, the wheel sets the speed.
FLY_SPEED, FLY_SPRINT, FLY_SPEED_RANGE = 10.0, 2.5, (0.5, 120.0)
FLY_LOOK = 0.0025  # radians per pixel of mouse motion


@dataclass
class FlyCamera:
    """A free first-person camera that passes through blocks, like Minecraft's spectator mode.

    Yaw and pitch mean what they mean for `OrbitCamera`: an orbit camera and a
    fly camera with the same angles look the same way, so switching between
    the two keeps the view.
    """

    position: np.ndarray = field(default_factory=lambda: np.array([40.0, 60.0, 120.0]))
    yaw: float = 0.0
    pitch: float = 0.0
    speed: float = FLY_SPEED
    fov: float = 70.0

    @classmethod
    def from_orbit(cls, orbit: OrbitCamera, speed: float = FLY_SPEED) -> FlyCamera:
        return cls(orbit.eye().astype(float), orbit.yaw, orbit.pitch, speed)

    def to_orbit(self, target: np.ndarray | None = None, distance: float = 16.0) -> OrbitCamera:
        """An orbit camera with this eye and view direction, around `target` if given (else `distance` ahead)."""
        if target is not None:
            distance = float(np.linalg.norm(np.asarray(target, dtype=float) - self.position))
        distance = max(distance, 1.0)
        return OrbitCamera(self.position + self.forward() * distance, self.yaw, self.pitch, distance)

    def eye(self) -> np.ndarray:
        return self.position

    def forward(self) -> np.ndarray:
        cp = math.cos(self.pitch)
        return -np.array([cp * math.sin(self.yaw), math.sin(self.pitch), cp * math.cos(self.yaw)])

    def matrix(self, aspect: float) -> np.ndarray:
        return perspective(self.fov, aspect, 0.05, 1000.0) @ look_at(self.position, self.position + self.forward())

    def ray(self, ndc_x: float, ndc_y: float, aspect: float) -> tuple[np.ndarray, np.ndarray]:
        return _screen_ray(self.matrix(aspect), ndc_x, ndc_y)

    def look(self, dx: float, dy: float) -> None:
        """Turn by a mouse motion: right turns right, down looks down."""
        self.yaw -= dx * FLY_LOOK
        self.pitch = float(np.clip(self.pitch + dy * FLY_LOOK, -1.55, 1.55))

    def move(self, dt: float, forward: float, right: float, up: float, sprint: bool = False) -> bool:
        """Fly for `dt` seconds; forward and right stay horizontal whatever the pitch, up is world up."""
        if not (forward or right or up):
            return False
        heading = np.array([-math.sin(self.yaw), 0.0, -math.cos(self.yaw)])
        side = np.array([math.cos(self.yaw), 0.0, -math.sin(self.yaw)])
        direction = forward * heading + right * side + np.array([0.0, up, 0.0])
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        step = self.speed * (FLY_SPRINT if sprint else 1.0) * min(max(dt, 0.0), 0.1)
        self.position = self.position + direction * step
        return True

    def change_speed(self, steps: float) -> None:
        self.speed = float(np.clip(self.speed * (1.25 ** steps), *FLY_SPEED_RANGE))


def default_camera(tile_shape: Sequence[int]) -> OrbitCamera:
    """A camera on the centre of the tile that sees all of it."""
    tile = np.array(tile_shape, dtype=float)
    return OrbitCamera(target=tile / 2.0, distance=1.9 * float(tile.max()))


@dataclass
class GpuMesh:
    vao: object | None
    vbo: object | None
    ibo: object | None
    count: int
    overlay_vao: object | None
    overlay_vbo: object | None
    overlay_ibo: object | None
    ranges: dict[str, tuple[int, int]]

    def release(self) -> None:
        for obj in (self.vao, self.vbo, self.ibo, self.overlay_vao, self.overlay_vbo, self.overlay_ibo):
            if obj is not None:
                obj.release()


def _set_uniform(program, name: str, value) -> None:
    """Set a uniform that the GLSL compiler may have optimized away."""
    try:
        uniform = program[name]
    except KeyError:
        return
    if isinstance(value, (bytes, bytearray)):
        uniform.write(value)
    else:
        uniform.value = value


class TileRenderer:
    """Shaders, textures, and draw calls; works on any moderngl context (window or standalone)."""

    def __init__(self, ctx, vocab: Sequence[str], margin: int, core_shape: Sequence[int], atlas=None, cull: bool = True):
        import moderngl

        self.ctx = ctx
        self.cull = cull
        self.margin = int(margin)
        self.core_shape = tuple(int(s) for s in core_shape)
        self.tile_shape = tuple(s + 2 * self.margin for s in self.core_shape)
        self.blocks = ctx.program(vertex_shader=BLOCK_VERTEX_SHADER, fragment_shader=BLOCK_FRAGMENT_SHADER)
        self.overlay = ctx.program(vertex_shader=OVERLAY_VERTEX_SHADER, fragment_shader=OVERLAY_FRAGMENT_SHADER)
        self.flat = ctx.program(vertex_shader=FLAT_VERTEX_SHADER, fragment_shader=FLAT_FRAGMENT_SHADER)

        palette = material_palette(vocab)
        self.palette = ctx.texture((len(palette), 1), 3, palette.astype("f4").tobytes(), dtype="f4")
        self.palette.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.textured = atlas is not None
        face_layers = np.zeros((len(vocab), 4), dtype=np.uint16)
        if atlas is not None:
            layers = np.ascontiguousarray(atlas.layers, dtype=np.uint8)
            face_layers[: len(atlas.face_layers), :3] = atlas.face_layers[: len(vocab)]
        else:
            layers = np.zeros((1, 16, 16, 4), dtype=np.uint8)
        count, height, width = layers.shape[:3]
        self.textures = ctx.texture_array((width, height, count), 4, layers.tobytes())
        self.textures.build_mipmaps()
        self.textures.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.NEAREST)
        try:
            self.textures.anisotropy = 8.0
        except Exception:  # noqa: BLE001 - optional
            pass
        self.face_layers = ctx.texture((len(vocab), 1), 4, face_layers.tobytes(), dtype="u2")
        self.face_layers.filter = (moderngl.NEAREST, moderngl.NEAREST)

        _set_uniform(self.blocks, "u_palette", 0)
        _set_uniform(self.blocks, "u_textures", 1)
        _set_uniform(self.blocks, "u_face_layers", 2)
        _set_uniform(self.blocks, "u_textured", 1 if self.textured else 0)
        _set_uniform(self.blocks, "u_background", BACKGROUND)
        _set_uniform(self.blocks, "u_shade", np.array(DIRECTION_SHADE, dtype="f4").tobytes())
        self.box_vbo, self.box_vao, self.box_count = self._build_boxes()
        self.hover_vbo = ctx.buffer(reserve=24 * 7 * 4)
        self.hover_vao = ctx.vertex_array(self.flat, [(self.hover_vbo, "3f 4f", "in_pos", "in_color")])

    @staticmethod
    def _box_lines(lo, hi, color) -> list[tuple]:
        corners = [(hi[0] if i & 1 else lo[0], hi[1] if i & 2 else lo[1], hi[2] if i & 4 else lo[2]) for i in range(8)]
        lines = []
        for a in range(8):
            for bit in (1, 2, 4):
                b = a | bit
                if b != a:
                    lines += [(*corners[a], *color), (*corners[b], *color)]
        return lines

    def _build_boxes(self):
        m = self.margin
        core_hi = [m + s for s in self.core_shape]
        lines = self._box_lines([m] * 3, core_hi, (1.0, 1.0, 0.3, 1.0)) + self._box_lines(
            [0, 0, 0], self.tile_shape, (0.45, 0.5, 0.6, 1.0)
        )
        data = np.array(lines, dtype="f4")
        vbo = self.ctx.buffer(data.tobytes())
        vao = self.ctx.vertex_array(self.flat, [(vbo, "3f 4f", "in_pos", "in_color")])
        return vbo, vao, len(data)

    def upload(self, item: TileMesh) -> GpuMesh:
        vao = vbo = ibo = None
        if len(item.indices):
            vbo = self.ctx.buffer(item.vertices.tobytes())
            ibo = self.ctx.buffer(item.indices.astype("u4").tobytes())
            vao = self.ctx.vertex_array(
                self.blocks, [(vbo, "3u1 u1 u2 u1 x1", "in_pos", "in_flags", "in_kind", "in_label")], ibo,
                index_element_size=4,
            )
        ovao = ovbo = oibo = None
        if len(item.overlay_indices):
            ovbo = self.ctx.buffer(item.overlay_vertices.tobytes())
            oibo = self.ctx.buffer(item.overlay_indices.astype("u4").tobytes())
            ovao = self.ctx.vertex_array(
                self.overlay, [(ovbo, "3f x1 u1 x2", "in_pos", "in_edges")], oibo, index_element_size=4,
            )
        return GpuMesh(vao, vbo, ibo, len(item.indices), ovao, ovbo, oibo, dict(item.overlay_ranges))

    def draw_scene(
        self,
        mesh: GpuMesh | None,
        mvp: np.ndarray,
        layers: Sequence[str] = LABEL_LAYERS,
        natural_mode: str = "show",
        xray: bool = True,
        dim: float = 0.0,
        show_box: bool = True,
        hover: tuple[int, int, int] | None = None,
        outline: bool = False,
    ) -> None:
        import moderngl

        ctx = self.ctx
        ctx.clear(*BACKGROUND, 1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.depth_func = "<"
        if self.cull:
            ctx.enable(moderngl.CULL_FACE)
        else:
            ctx.disable(moderngl.CULL_FACE)
        matrix = np.ascontiguousarray(mvp.T, dtype="f4").tobytes()
        if mesh is not None and mesh.vao is not None:
            _set_uniform(self.blocks, "u_mvp", matrix)
            _set_uniform(self.blocks, "u_natural_mode", NATURAL_MODES.index(natural_mode))
            _set_uniform(self.blocks, "u_dim", float(dim))
            self.palette.use(0)
            self.textures.use(1)
            self.face_layers.use(2)
            mesh.vao.render(moderngl.TRIANGLES, vertices=mesh.count)
        _set_uniform(self.flat, "u_mvp", matrix)
        if show_box:
            self.box_vao.render(moderngl.LINES, vertices=self.box_count)

        if mesh is not None and mesh.overlay_vao is not None and layers:
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            ctx.depth_mask = False
            _set_uniform(self.overlay, "u_mvp", matrix)
            passes = ((">", XRAY_FILL, XRAY_LINE), ("<=", 1.0, 1.0)) if xray else (("<=", 1.0, 1.0),)
            for depth_func, fill_scale, line_scale in passes:
                ctx.depth_func = depth_func
                for layer in layers:
                    first, count = mesh.ranges.get(layer, (0, 0))
                    if not count:
                        continue
                    fill, line = LAYER_ALPHA[layer]
                    if not outline:
                        fill = line = min(fill * NO_OUTLINE_FILL, 1.0)
                    _set_uniform(self.overlay, "u_color", LAYER_COLORS[layer])
                    _set_uniform(self.overlay, "u_fill", fill * fill_scale)
                    _set_uniform(self.overlay, "u_line", line * line_scale)
                    _set_uniform(self.overlay, "u_whiten", 1.0 if outline else 0.0)
                    mesh.overlay_vao.render(moderngl.TRIANGLES, vertices=count, first=first)
            ctx.depth_func = "<"
            ctx.depth_mask = True
            ctx.disable(moderngl.BLEND)

        if hover is not None:
            x, y, z = hover
            lines = self._box_lines((x - 0.01, y - 0.01, z - 0.01), (x + 1.01, y + 1.01, z + 1.01), (1.0, 1.0, 1.0, 1.0))
            self.hover_vbo.write(np.array(lines, dtype="f4").tobytes())
            ctx.disable(moderngl.DEPTH_TEST)
            self.hover_vao.render(moderngl.LINES, vertices=len(lines))
            ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)


Segment = tuple[str, tuple[float, float, float, float]]

WHITE = (1.0, 1.0, 1.0, 1.0)
GREY = (0.66, 0.69, 0.74, 1.0)
DIM = (0.42, 0.44, 0.48, 1.0)
GOOD = (0.45, 1.0, 0.45, 1.0)
BAD = (1.0, 0.42, 0.38, 1.0)


def _rgba(color: Sequence[float], alpha: float = 1.0) -> tuple[float, float, float, float]:
    return (float(color[0]), float(color[1]), float(color[2]), alpha)


class Hud:
    """Text and panels in screen pixels, drawn with the game's own ASCII font."""

    def __init__(self, ctx, font):
        import moderngl

        self.ctx = ctx
        self.font = font
        self.program = ctx.program(vertex_shader=HUD_VERTEX_SHADER, fragment_shader=HUD_FRAGMENT_SHADER)
        sheet = np.ascontiguousarray(font.sheet, dtype=np.uint8)
        self.sheet_size = sheet.shape[0]
        self.cell = self.sheet_size // 16
        self.texture = ctx.texture((sheet.shape[1], sheet.shape[0]), 4, sheet.tobytes())
        self.texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
        _set_uniform(self.program, "u_font", 3)
        self.widths = np.asarray(font.widths, dtype=np.float32)
        self._quads: list[np.ndarray] = []
        self.vbo = None
        self.vao = None
        self.capacity = 0

    def width(self, text: str, scale: float) -> float:
        codes = np.frombuffer(text.encode("latin-1", "replace"), dtype=np.uint8)
        return float(((self.widths[codes] + 1) * scale).sum())

    def segments_width(self, segments: Sequence[Segment], scale: float) -> float:
        return sum(self.width(text, scale) for text, _ in segments)

    def panel(self, x: float, y: float, w: float, h: float, color=(0.0, 0.0, 0.0, 0.5)) -> None:
        corners = np.array([(x, y), (x + w, y), (x + w, y + h), (x, y), (x + w, y + h), (x, y + h)], dtype=np.float32)
        quad = np.zeros((6, 8), dtype=np.float32)
        quad[:, :2] = corners
        quad[:, 2:4] = -1.0
        quad[:, 4:] = color
        self._quads.append(quad)

    def text(self, x: float, y: float, segments: Sequence[Segment], scale: float, shadow: bool = True) -> float:
        """Draw coloured segments from (x, y), the top left; returns the x after the last one."""
        for text, color in segments:
            if not text:
                continue
            codes = np.frombuffer(text.encode("latin-1", "replace"), dtype=np.uint8)
            advance = (self.widths[codes] + 1) * scale
            starts = x + np.concatenate([[0.0], np.cumsum(advance)[:-1]])
            cell = self.cell * scale
            col, row = codes % 16, codes // 16
            u0, v0 = col * self.cell / self.sheet_size, row * self.cell / self.sheet_size
            du = self.cell / self.sheet_size
            for offset, tint in (((scale, scale), tuple(c * 0.25 for c in color[:3]) + (color[3],)), ((0, 0), color)):
                if offset != (0, 0) and not shadow:
                    continue
                px, py = starts + offset[0], np.full(len(codes), y + offset[1])
                corners = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]
                quad = np.zeros((len(codes), 6, 8), dtype=np.float32)
                for i, (cx, cy) in enumerate(corners):
                    quad[:, i, 0] = px + cx * cell
                    quad[:, i, 1] = py + cy * cell
                    quad[:, i, 2] = u0 + cx * du
                    quad[:, i, 3] = v0 + cy * du
                quad[:, :, 4:] = tint
                self._quads.append(quad.reshape(-1, 8))
            x += float(advance.sum())
        return x

    def flush(self, width: int, height: int) -> None:
        import moderngl

        if not self._quads:
            return
        data = np.concatenate(self._quads).astype(np.float32)
        self._quads = []
        nbytes = data.nbytes
        if self.vbo is None or nbytes > self.capacity:
            if self.vao is not None:
                self.vao.release()
                self.vbo.release()
            self.capacity = max(nbytes, 64 * 1024)
            self.vbo = self.ctx.buffer(reserve=self.capacity)
            self.vao = self.ctx.vertex_array(self.program, [(self.vbo, "2f 2f 4f", "in_pos", "in_uv", "in_color")])
        self.vbo.write(data.tobytes())
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        _set_uniform(self.program, "u_screen", (float(width), float(height)))
        self.texture.use(3)
        self.vao.render(moderngl.TRIANGLES, vertices=len(data))
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)


def _load_atlas(vocab: Sequence[str], minecraft_jar: str | Path | None = None):
    """Block textures from the local Minecraft jar, or None (flat colours) when there is none."""
    from mcwiz_data.detection.voxel_textures import load_texture_atlas

    try:
        atlas = load_texture_atlas(vocab, minecraft_jar)
    except Exception as error:  # noqa: BLE001 - textures are optional
        print(f"textures unavailable: {error}", file=sys.stderr)
        return None
    if atlas is None:
        print("no Minecraft client jar found, blocks fall back to flat colours "
              "(set MCWIZ_MINECRAFT_JAR or pass --minecraft-jar)", file=sys.stderr)
    return atlas


def _load_font(minecraft_jar: str | Path | None = None):
    from mcwiz_data.detection.voxel_textures import load_minecraft_font

    try:
        return load_minecraft_font(minecraft_jar)
    except Exception as error:  # noqa: BLE001 - the HUD is optional, the title bar keeps the status
        print(f"HUD font unavailable: {error}", file=sys.stderr)
        return None


def write_png(path: str | Path, rgb: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 image as PNG, top row first, without any imaging library."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def read_framebuffer(fbo, width: int, height: int) -> np.ndarray:
    data = np.frombuffer(fbo.read(viewport=(0, 0, width, height), components=3), dtype=np.uint8)
    return data.reshape(height, width, 3)[::-1]


def non_background_pixels(image: np.ndarray) -> int:
    return int((np.abs(image.astype(int) - np.array(BACKGROUND) * 255).sum(axis=2) > 12).sum())


# --------------------------------------------------------------------------- window


HELP_LINES = [
    "MOUSE",
    "  LMB drag          orbit             RMB / MMB drag   pan",
    "  wheel             zoom              Ctrl + wheel     previous / next tile",
    "  LMB + RMB, Space  peek: detected columns (original) or changed blocks (augmented)",
    "  hover             block, label, world position   double click: orbit around it",
    "TILES",
    "  A D / arrows      previous / next   (Shift: 10)  PgUp PgDn: 25   Home End",
    "  G                 filter: positive, all, generated, ignored, negative",
    "  O                 order: by size, file order, shuffled",
    "OVERLAY (ESP)",
    "  1 2 3             player, generated, ignore     Tab   all on / off",
    "  K                 detected columns, kept on     E     x-ray through blocks",
    "  L                 outlines of the shells (off: fill only, less noise)",
    "VIEW",
    "  T / Shift+T       next / previous augmentation  0     original      Y   new seed",
    "  X                 quarter turn and mirror, as the trainer augments",
    "  N                 natural blocks: show, dim, hide",
    "  M margin   B boxes   F fluids   [ ] cut from the top (Shift: 1)   \\ uncut",
    "  R reset camera   C centre on the player blocks   P screenshot   H help   Esc quit",
    "SPECTATOR (F3 + N, as in Minecraft)",
    "  mouse look   W A S D fly   Space up   Shift down   Ctrl faster   wheel speed",
    "  crosshair shows the block   LMB + RMB peek   arrows tiles   F3 + N / Esc back to orbit",
]


class ViewerApp:
    def __init__(
        self,
        tile_set: TileSet,
        filter_mode: str = "positive",
        order: str = "desc",
        seed: int = 0,
        region: str | None = None,
        radius: int = 8,
        workers: int = 3,
        start: int = 0,
        start_file: str | None = None,
        size: tuple[int, int] = (1280, 860),
        state: MeshState | None = None,
        textures: bool = True,
        minecraft_jar: str | Path | None = None,
        layers: Iterable[str] = LABEL_LAYERS,
        xray: bool = True,
        outline: bool = False,
    ):
        self.tile_set = tile_set
        self.outline = outline
        self.filter_mode, self.order, self.seed, self.region = filter_mode, order, seed, region
        self.radius = int(radius)
        self.size = size
        self.state = state or MeshState()
        self.textures = textures
        self.minecraft_jar = minecraft_jar
        self.layers_on = {layer for layer in layers if layer in LABEL_LAYERS}
        self._layers_saved = set(self.layers_on) or set(LABEL_LAYERS)
        self.xray = xray
        self.show_detect = False
        self.natural_mode = "hide" if self.state.hide_natural else "show"
        self.show_box = True
        self.show_help = False
        self.camera = OrbitCamera()
        self.fly: FlyCamera | None = None  # spectator mode while set
        self._fly_speed = FLY_SPEED
        self.builder = TileMeshBuilder(tile_set, TileStore(tile_set.data_dir, capacity=4 * radius + 12))
        self.prefetcher = Prefetcher(self._build_key, capacity=2 * radius + 1 + 6, workers=workers)
        self.order_list = select_tiles(tile_set.manifest, filter_mode, order, seed, region)
        self.position = 0
        if start_file is not None:
            self._jump_to_file(start_file)
        else:
            self.position = min(max(int(start), 0), max(len(self.order_list) - 1, 0))
        self.direction = 1
        self.gpu: dict[Hashable, GpuMesh] = {}
        self.displayed: Hashable | None = None
        self.displayed_item: TileMesh | None = None
        self.renderer: TileRenderer | None = None
        self.hud: Hud | None = None
        self.buttons: set[int] = set()
        self.space_held = False
        self.force_peek = False
        self._suppress_drag = False
        self._last_cursor = (0.0, 0.0)
        self.cursor: tuple[float, float] | None = None
        self.window_size = size
        self.hover: dict | None = None
        self._last_click = (0.0, (0.0, 0.0))
        self._dirty = True
        self._title = ""

    # -- keys and builds
    def _build_key(self, key: tuple) -> TileMesh:
        file, state = key
        return self.builder.build(file, state)

    def _key_at(self, position: int) -> tuple:
        return (self.tile_set.manifest[self.order_list[position]]["file"], self.state)

    def current_entry(self) -> dict | None:
        if not self.order_list:
            return None
        return self.tile_set.manifest[self.order_list[self.position]]

    def current_item(self) -> TileMesh | BuildError | None:
        if not self.order_list:
            return None
        return self.prefetcher.get(self._key_at(self.position))

    def _request_window(self) -> None:
        if not self.order_list:
            self.prefetcher.request([])
            return
        positions = window_order(self.position, len(self.order_list), self.radius, self.direction)
        self.prefetcher.request([self._key_at(p) for p in positions])

    def _jump_to_file(self, file: str) -> bool:
        for position, index in enumerate(self.order_list):
            if self.tile_set.manifest[index]["file"] == file:
                self.position = position
                return True
        return False

    def step(self, delta: int) -> None:
        if not self.order_list:
            return
        self.direction = 1 if delta >= 0 else -1
        self.position = int(np.clip(self.position + delta, 0, len(self.order_list) - 1))
        self._request_window()
        self._dirty = True

    def set_state(self, **changes) -> None:
        self.state = replace(self.state, **changes)
        self._request_window()
        self._dirty = True

    def refilter(self, filter_mode: str | None = None, order: str | None = None) -> None:
        current = self.current_entry()
        self.filter_mode = filter_mode or self.filter_mode
        self.order = order or self.order
        self.order_list = select_tiles(self.tile_set.manifest, self.filter_mode, self.order, self.seed, self.region)
        self.position = 0
        if current is not None:
            self._jump_to_file(current["file"])
        self._request_window()
        self._dirty = True

    # -- overlay state
    @property
    def peeking(self) -> bool:
        both = {0, 1} <= self.buttons  # glfw: 0 left, 1 right
        return self.force_peek or self.space_held or both

    @property
    def peek_layer(self) -> str:
        return "changed" if self.state.augmented else "detect"

    def overlay_layers(self) -> list[str]:
        if self.peeking:
            return [self.peek_layer]
        layers = [layer for layer in LABEL_LAYERS if layer in self.layers_on]
        if self.show_detect:
            layers.append("detect")
        return layers

    def toggle_layer(self, layer: str) -> None:
        if layer in self.layers_on:
            self.layers_on.discard(layer)
        else:
            self.layers_on.add(layer)
        self._dirty = True

    def toggle_all_layers(self) -> None:
        if self.layers_on:
            self._layers_saved = set(self.layers_on)
            self.layers_on = set()
        else:
            self.layers_on = set(self._layers_saved) or set(LABEL_LAYERS)
        self._dirty = True

    # -- camera helpers
    @property
    def spectator(self) -> bool:
        return self.fly is not None

    @property
    def view_camera(self) -> OrbitCamera | FlyCamera:
        return self.fly if self.fly is not None else self.camera

    def toggle_spectator(self) -> None:
        """Into spectator from where the orbit camera is, or back to orbiting the block under the crosshair."""
        if self.fly is None:
            self.fly = FlyCamera.from_orbit(self.camera, self._fly_speed)
            self.space_held = False
        else:
            target = np.array(self.hover["voxel"], dtype=float) + 0.5 if self.hover is not None else None
            self._fly_speed = self.fly.speed
            self.camera = self.fly.to_orbit(target)
            self.fly = None
        self._dirty = True

    def _follow_orbit(self) -> None:
        if self.fly is not None:
            self.fly = FlyCamera.from_orbit(self.camera, self.fly.speed)

    def reset_camera(self) -> None:
        tile = self.renderer.tile_shape if self.renderer is not None else (80, 80, 80)
        self.camera = default_camera(tile)
        self._follow_orbit()
        self._dirty = True

    def centre_on_player(self) -> None:
        item = self.displayed_item
        if item is None:
            return
        coords = np.argwhere(item.labels == CLASS_PLAYER)
        if len(coords):
            self.camera.target = coords.mean(axis=0) + 0.5
            extent = float(np.ptp(coords, axis=0).max()) + 8.0
            self.camera.distance = float(np.clip(extent * 1.6, 12.0, 300.0))
        self._follow_orbit()
        self._dirty = True

    def focus_hover(self) -> None:
        if self.hover is not None:
            self.camera.target = np.array(self.hover["voxel"], dtype=float) + 0.5
            self._dirty = True

    # -- picking
    def update_hover(self, framebuffer: tuple[int, int]) -> None:
        item = self.displayed_item
        if self.spectator:
            cursor_free = item is not None  # the crosshair, in the middle of the screen
        else:
            cursor_free = item is not None and self.cursor is not None and not self.buttons
        width, height = self.window_size
        if not cursor_free or width <= 0 or height <= 0:
            self.hover = None
            return
        if self.spectator:
            ndc_x = ndc_y = 0.0
        else:
            ndc_x = 2.0 * self.cursor[0] / width - 1.0
            ndc_y = 1.0 - 2.0 * self.cursor[1] / height
        origin, direction = self.view_camera.ray(ndc_x, ndc_y, framebuffer[0] / max(framebuffer[1], 1))
        voxel = raycast(item.shown, origin, direction)
        self.hover = None if voxel is None else self.describe_voxel(item, voxel)

    def describe_voxel(self, item: TileMesh, voxel: tuple[int, int, int]) -> dict:
        x, y, z = voxel
        vocab = self.tile_set.vocab
        kind = int(item.kinds[x, y, z])
        original = int(item.original_kinds[x, y, z])
        margin = self.tile_set.margin
        size = item.kinds.shape[0]
        ox, oz = turned_to_original(x, z, size, self.state.turn)
        entry = self.current_entry() or {}
        world = (
            int(entry.get("world_x", 0)) + ox - margin,
            int(entry.get("world_y", 0)) + y - margin,
            int(entry.get("world_z", 0)) + oz - margin,
        )
        core = all(margin <= c < s - margin for c, s in zip((x, y, z), item.kinds.shape))
        return {
            "voxel": voxel,
            "kind": vocab[kind] if kind < len(vocab) else str(kind),
            "original": vocab[original] if original < len(vocab) else str(original),
            "changed": kind != original,
            "label": LABEL_NAMES.get(int(item.labels[x, y, z]), str(int(item.labels[x, y, z]))),
            "world": world,
            "core": core,
        }

    # -- status
    def title(self) -> str:
        entry = self.current_entry()
        if entry is None:
            return f"MCwiz voxel viewer - no tiles for filter {self.filter_mode}"
        return f"MCwiz voxel viewer - [{self.position + 1}/{len(self.order_list)}] {entry['file']}"

    def status(self) -> str:
        """One line of everything the HUD shows, for the title bar, logs, and tests."""
        return " | ".join("".join(text for text, _ in line) for line in self.hud_lines() if line)

    def hud_lines(self) -> list[list[Segment]]:
        entry = self.current_entry()
        cache = f"cache {len(self.prefetcher)}/{self.prefetcher.capacity}  gpu {len(self.gpu)}"
        if entry is None:
            return [[(f"0/0  no tiles for filter {self.filter_mode}", WHITE)], [(cache, DIM)]]
        item = self.current_item()
        region = str(entry.get("region", "")).removesuffix(".mca")
        world = f"({entry.get('world_x')}, {entry.get('world_y')}, {entry.get('world_z')})"
        first: list[Segment] = [
            (f"[{self.position + 1}/{len(self.order_list)}] ", WHITE), (entry["file"], WHITE),
            (f"  {region}  core at {world}", GREY),
        ]
        lines = [first]
        if isinstance(item, BuildError):
            first.append((f"  ERROR {item.error}", BAD))
        elif not isinstance(item, TileMesh):
            first.append(("  loading...", LAYER_COLORS["detect"] + (1.0,)))
        shown = item if isinstance(item, TileMesh) else self.displayed_item
        if isinstance(shown, TileMesh):
            s = shown.stats
            lines.append([
                ("player ", _rgba(LAYER_COLORS["player"])), (f"{s['player']}", WHITE),
                ("  generated ", _rgba(LAYER_COLORS["generated"])), (f"{s['generated']}", WHITE),
                ("  ignore ", _rgba(LAYER_COLORS["ignore"])), (f"{s['ignored']}", WHITE),
                ("  gate ", GREY), ("PASS" if s["gate"] else "FAIL", GOOD if s["gate"] else BAD),
            ])
            view: list[Segment]
            if self.state.augmented:
                view = [("AUGMENTED ", _rgba(LAYER_COLORS["changed"])), (f"{self.state.naturalize} #{self.state.aug_seed}", WHITE)]
                view.append((f"  {s['changed']} blocks changed" if s["changed"] else "  no change: gate FAIL", GREY))
            else:
                view = [("ORIGINAL", WHITE), (f"  {s['marked']} columns detected", GREY)]
            extras = []
            if self.fly is not None:
                view.append(("  SPECTATOR ", _rgba(LAYER_COLORS["detect"])))
                view.append((f"{self.fly.speed:.1f} b/s", WHITE))
            if self.state.turn:
                extras.append(f"turn {self.state.turn % 4}" + (" mirrored" if self.state.turn >= 4 else ""))
            if self.natural_mode != "show":
                extras.append(f"natural {self.natural_mode}")
            if not self.state.show_margin:
                extras.append("no margin")
            if self.state.hide_fluids:
                extras.append("no fluids")
            if self.state.y_cut is not None:
                extras.append(f"cut y < {self.state.y_cut}")
            if extras:
                view.append(("  " + ", ".join(extras), GREY))
            lines.append(view)
            lines.append([
                (f"{self.filter_mode} / {self.order}", GREY),
                (f"   {cache}   {s['faces']} faces in {shown.build_seconds * 1000:.0f} ms", DIM),
            ])
        if self.hover is not None:
            h = self.hover
            color = _rgba(LAYER_COLORS[h["label"]]) if h["label"] in LAYER_COLORS else GREY
            hover_line: list[Segment] = [
                (h["kind"], WHITE), (f"  {h['label']}", color), (f"  {h['world']}", GREY),
                ("" if h["core"] else "  margin", DIM),
            ]
            if h["changed"]:
                hover_line.append((f"  was {h['original']}", _rgba(LAYER_COLORS["changed"])))
            lines.append(hover_line)
        return lines

    def legend(self) -> list[Segment]:
        segments: list[Segment] = []
        for layer in LABEL_LAYERS:
            on = layer in self.layers_on
            segments.append((f"[{LAYER_KEYS[layer]}] {layer}  ", _rgba(LAYER_COLORS[layer]) if on else DIM))
        segments.append(("[K] detect  ", _rgba(LAYER_COLORS["detect"]) if self.show_detect else DIM))
        segments.append(("[E] x-ray  ", WHITE if self.xray else DIM))
        segments.append(("[L] outline  ", WHITE if self.outline else DIM))
        segments.append((f"[N] natural {self.natural_mode}", WHITE if self.natural_mode != "show" else DIM))
        return segments

    # -- drawing
    def init_gl(self, ctx) -> None:
        self.gl_renderer = str(ctx.info.get("GL_RENDERER", ""))
        atlas = _load_atlas(self.tile_set.vocab, self.minecraft_jar) if self.textures else None
        self.renderer = TileRenderer(ctx, self.tile_set.vocab, self.tile_set.margin, self.tile_set.core_shape, atlas)
        font = _load_font(self.minecraft_jar) if self.textures else None
        self.hud = Hud(ctx, font) if font is not None else None

    def sync_gpu(self) -> bool:
        """Upload ready meshes of the window (the current one first), release dropped ones; True while loading."""
        uploads = 0
        if self.order_list and self.renderer is not None:
            current = self._key_at(self.position)
            window = window_order(self.position, len(self.order_list), self.radius, self.direction)
            for key in [self._key_at(p) for p in window]:
                if key in self.gpu:
                    continue
                item = self.prefetcher.get(key)
                if isinstance(item, TileMesh) and (key == current or uploads < 2):
                    self.gpu[key] = self.renderer.upload(item)
                    uploads += 1
            if current in self.gpu and self.displayed != current:
                item = self.prefetcher.get(current)
                if isinstance(item, TileMesh):
                    self.displayed, self.displayed_item = current, item
                    self._dirty = True
            cached = set(self.prefetcher.keys())
            for key in [k for k in self.gpu if k not in cached and k != self.displayed]:
                self.gpu.pop(key).release()
        return self.prefetcher.pending() > 0 or uploads > 0

    def draw(self, width: int, height: int) -> None:
        renderer = self.renderer
        renderer.ctx.viewport = (0, 0, width, height)
        self.update_hover((width, height))
        renderer.draw_scene(
            self.gpu.get(self.displayed) if self.displayed is not None else None,
            self.view_camera.matrix(width / max(height, 1)),
            self.overlay_layers(), self.natural_mode, self.xray,
            dim=0.35 if self.peeking else 0.0, show_box=self.show_box,
            hover=self.hover["voxel"] if self.hover else None,
            outline=self.outline,
        )
        if self.hud is not None:
            self._draw_hud(width, height)

    def _draw_hud(self, width: int, height: int) -> None:
        hud = self.hud
        scale = float(max(1, min(3, height // 420)))
        line_height = 10 * scale
        pad = 4 * scale
        lines = self.hud_lines()
        box_width = max(hud.segments_width(line, scale) for line in lines) + 2 * pad
        hud.panel(0, 0, box_width, len(lines) * line_height + 2 * pad - 2 * scale)
        for i, line in enumerate(lines):
            hud.text(pad, pad + i * line_height, line, scale)
        legend = self.legend()
        if self.spectator:
            hint = [("WASD fly  Space/Shift up/down  Ctrl faster  wheel speed  LMB+RMB peek  arrows tiles  F3+N/Esc orbit", DIM)]
        else:
            hint = [("LMB orbit  RMB pan  wheel zoom  Ctrl+wheel/A D tiles  LMB+RMB/Space peek  F3+N fly  H help", DIM)]
        bottom = height - 2 * line_height - 2 * pad
        hud.panel(0, bottom, max(hud.segments_width(legend, scale), hud.segments_width(hint, scale)) + 2 * pad,
                  2 * line_height + 2 * pad)
        hud.text(pad, bottom + pad, legend, scale)
        hud.text(pad, bottom + pad + line_height, hint, scale)
        if self.peeking:
            what = "changed blocks" if self.peek_layer == "changed" else "columns the first stage detected"
            banner = [("PEEK  ", _rgba(LAYER_COLORS[self.peek_layer])), (what, WHITE)]
            w = hud.segments_width(banner, scale)
            top = len(lines) * line_height + 4 * pad
            hud.panel((width - w) / 2 - pad, top, w + 2 * pad, line_height + 2 * pad, (0, 0, 0, 0.6))
            hud.text((width - w) / 2, top + pad, banner, scale)
        if self.spectator:
            arm, thick = 5 * scale, max(1.0, scale)
            cx, cy = width / 2, height / 2
            cross = (0.95, 0.95, 0.95, 0.85)
            hud.panel(cx - arm, cy - thick / 2, 2 * arm, thick, cross)
            hud.panel(cx - thick / 2, cy - arm, thick, 2 * arm, cross)
        if self.show_help:
            help_width = max(hud.width(line, scale) for line in HELP_LINES) + 4 * pad
            help_height = len(HELP_LINES) * line_height + 4 * pad
            x0, y0 = (width - help_width) / 2, max((height - help_height) / 2, 0)
            hud.panel(x0, y0, help_width, help_height, (0.02, 0.03, 0.05, 0.88))
            for i, line in enumerate(HELP_LINES):
                color = _rgba(LAYER_COLORS["detect"]) if not line.startswith(" ") else WHITE
                hud.text(x0 + 2 * pad, y0 + 2 * pad + i * line_height, [(line, color)], scale)
        hud.flush(width, height)

    def render_offscreen(self, size: tuple[int, int], camera: OrbitCamera | None = None, timeout: float = 30.0) -> np.ndarray:
        """Draw the current tile with HUD and overlays into an image on a standalone (headless) context."""
        import moderngl

        width, height = size
        self.window_size = size
        ctx = moderngl.create_standalone_context(require=330)
        try:
            fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer(size)], depth_attachment=ctx.depth_renderbuffer(size))
            fbo.use()
            self.init_gl(ctx)
            self._request_window()
            if self.current_entry() is not None:
                self.prefetcher.wait(self._key_at(self.position), timeout=timeout)
            self.reset_camera()
            if camera is not None:
                self.camera = camera
            self.sync_gpu()
            self.draw(width, height)
            return read_framebuffer(fbo, width, height)
        finally:
            for mesh in self.gpu.values():
                mesh.release()
            self.gpu.clear()
            self.displayed = None
            ctx.release()

    # -- main loop
    def run(self, max_frames: int | None = None, visible: bool = True) -> None:
        import glfw
        import moderngl

        if not glfw.init():
            raise RuntimeError("glfw.init() failed")
        try:
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
            glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
            glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
            glfw.window_hint(glfw.SAMPLES, 4)
            glfw.window_hint(glfw.VISIBLE, bool(visible))
            window = glfw.create_window(self.size[0], self.size[1], "MCwiz voxel viewer", None, None)
            if not window:
                raise RuntimeError("could not create an OpenGL 3.3 window")
            glfw.make_context_current(window)
            glfw.swap_interval(1)
            self.init_gl(moderngl.create_context())
            self._install_callbacks(window)
            self._request_window()
            if self.current_entry() is not None:
                self.prefetcher.wait(self._key_at(self.position), timeout=10.0)
            self.reset_camera()
            frames = 0
            last = time.perf_counter()
            while not glfw.window_should_close(window):
                now = time.perf_counter()
                if self._fly_from_keys(window, now - last):
                    self._dirty = True
                last = now
                busy = self.sync_gpu()
                width, height = glfw.get_framebuffer_size(window)
                self.window_size = glfw.get_window_size(window)
                if width > 0 and height > 0:
                    self.draw(width, height)
                    glfw.swap_buffers(window)
                title = self.title()
                if title != self._title:
                    glfw.set_window_title(window, title)
                    self._title = title
                self._dirty = False
                frames += 1
                if max_frames is not None and frames >= max_frames:
                    break
                if busy or self._dirty:
                    glfw.poll_events()
                else:
                    glfw.wait_events_timeout(0.1)
        finally:
            for mesh in self.gpu.values():
                mesh.release()
            self.gpu.clear()
            self.prefetcher.close()
            glfw.terminate()

    def _fly_from_keys(self, window, dt: float) -> bool:
        """Move the spectator camera by the keys held now; True if it moved."""
        import glfw

        if self.fly is None or self.show_help:
            return False

        def held(*keys: int) -> bool:
            return any(glfw.get_key(window, key) == glfw.PRESS for key in keys)

        forward = float(held(glfw.KEY_W)) - float(held(glfw.KEY_S))
        right = float(held(glfw.KEY_D)) - float(held(glfw.KEY_A))
        up = float(held(glfw.KEY_SPACE)) - float(held(glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT))
        sprint = held(glfw.KEY_LEFT_CONTROL, glfw.KEY_RIGHT_CONTROL)
        return self.fly.move(dt, forward, right, up, sprint)

    def _set_spectator(self, window, on: bool) -> None:
        """Enter or leave spectator mode and capture or free the mouse with it."""
        import glfw

        if on != self.spectator:
            self.toggle_spectator()
        glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_DISABLED if on else glfw.CURSOR_NORMAL)
        if on and glfw.raw_mouse_motion_supported():
            glfw.set_input_mode(window, glfw.RAW_MOUSE_MOTION, glfw.TRUE)
        self._last_cursor = glfw.get_cursor_pos(window)
        self.buttons.clear()
        self._suppress_drag = False

    def _install_callbacks(self, window) -> None:
        import glfw

        fly_keys = {
            glfw.KEY_W, glfw.KEY_A, glfw.KEY_S, glfw.KEY_D, glfw.KEY_SPACE,
            glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT, glfw.KEY_LEFT_CONTROL, glfw.KEY_RIGHT_CONTROL,
        }

        def on_mouse_button(win, button, action, mods):
            if action == glfw.PRESS:
                self.buttons.add(button)
                self._last_cursor = glfw.get_cursor_pos(win)
                if {glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT} <= self.buttons:
                    self._suppress_drag = True  # a peek, not a drag: no camera jump
                elif button == glfw.MOUSE_BUTTON_LEFT and not self.spectator:
                    now = time.monotonic()
                    last_time, last_pos = self._last_click
                    near = abs(self._last_cursor[0] - last_pos[0]) + abs(self._last_cursor[1] - last_pos[1]) < 6
                    if now - last_time < 0.35 and near:
                        self.focus_hover()
                    self._last_click = (now, self._last_cursor)
            elif action == glfw.RELEASE:
                self.buttons.discard(button)
                if not self.buttons:
                    self._suppress_drag = False
            self._dirty = True

        def on_cursor(win, x, y):
            dx, dy = x - self._last_cursor[0], y - self._last_cursor[1]
            self._last_cursor = (x, y)
            self.cursor = (x, y)
            if self.fly is not None:
                self.fly.look(dx, dy)
            elif self.buttons and not self._suppress_drag and not self.peeking:
                if glfw.MOUSE_BUTTON_LEFT in self.buttons:
                    self.camera.orbit(dx, dy)
                else:
                    self.camera.pan(dx, dy)
            self._dirty = True

        def on_scroll(win, dx, dy):
            ctrl = glfw.get_key(win, glfw.KEY_LEFT_CONTROL) == glfw.PRESS or glfw.get_key(win, glfw.KEY_RIGHT_CONTROL) == glfw.PRESS
            if ctrl:
                steps = int(round(dy)) or (1 if dy > 0 else -1)
                self.step(-steps)
            elif self.fly is not None:
                self.fly.change_speed(dy)
            else:
                self.camera.zoom(dy)
            self._dirty = True

        def on_key(win, key, scancode, action, mods):
            if self.spectator and key in fly_keys:
                return  # held keys, read every frame by _fly_from_keys
            if key == glfw.KEY_N and action == glfw.PRESS and glfw.get_key(win, glfw.KEY_F3) == glfw.PRESS:
                self._set_spectator(win, not self.spectator)  # F3 + N, as in Minecraft
                self._dirty = True
                return
            if key == glfw.KEY_SPACE:
                if action in (glfw.PRESS, glfw.RELEASE):
                    self.space_held = action == glfw.PRESS
                    self._dirty = True
                return
            if action not in (glfw.PRESS, glfw.REPEAT):
                return
            shift = bool(mods & glfw.MOD_SHIFT)
            if key == glfw.KEY_ESCAPE:
                if self.show_help:
                    self.show_help = False
                elif self.spectator:
                    self._set_spectator(win, False)
                else:
                    glfw.set_window_should_close(win, True)
            elif key == glfw.KEY_Q:
                glfw.set_window_should_close(win, True)
            elif key in (glfw.KEY_RIGHT, glfw.KEY_D):
                self.step(10 if shift else 1)
            elif key in (glfw.KEY_LEFT, glfw.KEY_A):
                self.step(-10 if shift else -1)
            elif key == glfw.KEY_PAGE_DOWN:
                self.step(25)
            elif key == glfw.KEY_PAGE_UP:
                self.step(-25)
            elif key == glfw.KEY_HOME:
                self.step(-len(self.order_list))
            elif key == glfw.KEY_END:
                self.step(len(self.order_list))
            elif action != glfw.PRESS:
                return
            elif key == glfw.KEY_R:
                self.reset_camera()
            elif key == glfw.KEY_C:
                self.centre_on_player()
            elif key in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_3):
                self.toggle_layer(LABEL_LAYERS[key - glfw.KEY_1])
            elif key == glfw.KEY_TAB:
                self.toggle_all_layers()
            elif key == glfw.KEY_K:
                self.show_detect = not self.show_detect
            elif key == glfw.KEY_E:
                self.xray = not self.xray
            elif key == glfw.KEY_L:
                self.outline = not self.outline
            elif key == glfw.KEY_N:
                self.natural_mode = NATURAL_MODES[(NATURAL_MODES.index(self.natural_mode) + 1) % len(NATURAL_MODES)]
                if (self.natural_mode == "hide") != self.state.hide_natural:
                    self.set_state(hide_natural=self.natural_mode == "hide")
            elif key == glfw.KEY_M:
                self.set_state(show_margin=not self.state.show_margin)
            elif key == glfw.KEY_B:
                self.show_box = not self.show_box
            elif key == glfw.KEY_F:
                self.set_state(hide_fluids=not self.state.hide_fluids)
            elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
                height = self.renderer.tile_shape[1] if self.renderer is not None else 80
                cut = height if self.state.y_cut is None else self.state.y_cut
                step = 1 if shift else Y_CUT_STEP
                cut = cut - step if key == glfw.KEY_LEFT_BRACKET else cut + step
                cut = int(np.clip(cut, 1, height))
                self.set_state(y_cut=None if cut >= height else cut)
            elif key == glfw.KEY_BACKSLASH:
                self.set_state(y_cut=None)
            elif key == glfw.KEY_T:
                step = -1 if shift else 1
                index = (NATURALIZE_CYCLE.index(self.state.naturalize) + step) % len(NATURALIZE_CYCLE)
                self.set_state(naturalize=NATURALIZE_CYCLE[index])
            elif key == glfw.KEY_0:
                self.set_state(naturalize="off")
            elif key == glfw.KEY_Y:
                self.set_state(aug_seed=self.state.aug_seed + 1)
            elif key == glfw.KEY_X:
                self.set_state(turn=(self.state.turn + 1) % 8)
            elif key == glfw.KEY_G:
                self.refilter(filter_mode=FILTERS[(FILTERS.index(self.filter_mode) + 1) % len(FILTERS)])
            elif key == glfw.KEY_O:
                self.refilter(order=ORDERS[(ORDERS.index(self.order) + 1) % len(ORDERS)])
            elif key == glfw.KEY_P:
                self._screenshot(win)
            elif key == glfw.KEY_H:
                self.show_help = not self.show_help
            self._dirty = True

        glfw.set_mouse_button_callback(window, on_mouse_button)
        glfw.set_cursor_pos_callback(window, on_cursor)
        glfw.set_scroll_callback(window, on_scroll)
        glfw.set_key_callback(window, on_key)

    def _screenshot(self, window) -> None:
        import glfw

        width, height = glfw.get_framebuffer_size(window)
        entry = self.current_entry()
        name = Path(entry["file"]).stem if entry else "empty"
        path = Path.cwd() / f"{name}_{self.state.naturalize}_{time.strftime('%H%M%S')}.png"
        self.draw(width, height)
        write_png(path, read_framebuffer(self.renderer.ctx.screen, width, height))
        print(f"saved {path}")


def render_tile_png(
    data_dir: str | Path,
    out_path: str | Path,
    file: str | None = None,
    size: tuple[int, int] = (960, 720),
    state: MeshState | None = None,
    layers: Iterable[str] = LABEL_LAYERS,
    natural_mode: str = "show",
    peek: bool = False,
    xray: bool = True,
    textures: bool = True,
    outline: bool = False,
    minecraft_jar: str | Path | None = None,
    camera: OrbitCamera | None = None,
    hover: tuple[float, float] | None = None,
) -> dict:
    """Render one tile, as the window would show it, into a PNG on a headless context; returns the mesh stats."""
    tile_set = load_tile_set(data_dir)
    if file is None:
        order = select_tiles(tile_set.manifest, "positive", "desc") or list(range(len(tile_set.manifest)))
        file = tile_set.manifest[order[0]]["file"]
    state = state or MeshState()
    app = ViewerApp(
        tile_set, "all", "file", radius=0, workers=1, start_file=file, size=size, state=state,
        textures=textures, minecraft_jar=minecraft_jar, layers=layers, xray=xray, outline=outline,
    )
    app.natural_mode = natural_mode if not state.hide_natural else "hide"
    app.force_peek = peek
    app.cursor = hover
    try:
        image = app.render_offscreen(size, camera)
        write_png(out_path, image)
        item = app.displayed_item
        stats = dict(item.stats) if item is not None else {}
        stats["renderer"] = getattr(app, "gl_renderer", None)
        stats["textured"] = bool(app.renderer.textured) if app.renderer is not None else False
        stats["hud"] = app.hud is not None
        stats["non_background_pixels"] = non_background_pixels(image)
        stats["file"] = file
        stats["status"] = app.status()
        stats["hover"] = app.hover
        return stats
    finally:
        app.prefetcher.close()


def _parse_size(text: str) -> tuple[int, int]:
    width, height = text.lower().split("x")
    return int(width), int(height)


def _parse_layers(text: str) -> list[str]:
    if text.strip().lower() in ("", "none"):
        return []
    layers = [part.strip() for part in text.split(",") if part.strip()]
    unknown = [layer for layer in layers if layer not in LABEL_LAYERS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown layers {unknown}, expected some of {list(LABEL_LAYERS)}")
    return layers


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mcwiz_data.detection.voxel_viewer", description=__doc__.split("\n\n")[0])
    parser.add_argument("data_dir", help="directory of a mcwiz_voxel_tiles_v1 dataset (config.json, manifest.json, *.npz)")
    parser.add_argument("--filter", default="positive", choices=FILTERS)
    parser.add_argument("--order", default="desc", choices=ORDERS)
    parser.add_argument("--seed", type=int, default=0, help="seed of the shuffled order")
    parser.add_argument("--region", default=None, help="only tiles of this region, e.g. r.1.5")
    parser.add_argument("--start", type=int, default=0, help="position in the filtered list to open")
    parser.add_argument("--file", default=None, help="tile file to open, e.g. voxel_r.1.5_0012.npz")
    parser.add_argument("--radius", type=int, default=8, help="tiles prefetched on either side")
    parser.add_argument("--workers", type=int, default=3, help="prefetch threads")
    parser.add_argument("--size", type=_parse_size, default=(1280, 860), help="window size, e.g. 1600x1000")
    parser.add_argument("--layers", type=_parse_layers, default=list(LABEL_LAYERS),
                        help="ESP layers shown at start, comma separated (player,generated,ignore) or none")
    parser.add_argument("--no-xray", action="store_true", help="do not show the ESP through blocks")
    parser.add_argument("--outline", action="store_true", help="draw outlines around the ESP shells (L toggles)")
    parser.add_argument("--hide-natural", action="store_true")
    parser.add_argument("--no-margin", action="store_true")
    parser.add_argument("--naturalize", default="off", choices=NATURALIZE_CYCLE, help="open in an augmented view")
    parser.add_argument("--no-textures", action="store_true", help="flat colours, no Minecraft jar needed")
    parser.add_argument("--minecraft-jar", default=None, help="client jar to read textures from (default: Prism 1.21.10)")
    parser.add_argument("--screenshot", default=None, help="render the tile headless into this PNG and exit")
    parser.add_argument("--peek", action="store_true", help="with --screenshot: show what holding LMB+RMB shows")
    args = parser.parse_args(argv)

    tile_set = load_tile_set(args.data_dir)
    state = MeshState(hide_natural=args.hide_natural, show_margin=not args.no_margin, naturalize=args.naturalize)
    if args.screenshot:
        order = select_tiles(tile_set.manifest, args.filter, args.order, args.seed, args.region)
        if args.file is None and not order:
            print("no tiles match the filter", file=sys.stderr)
            return 1
        file = args.file or tile_set.manifest[order[min(args.start, len(order) - 1)]]["file"]
        stats = render_tile_png(
            args.data_dir, args.screenshot, file, args.size, state, args.layers,
            "hide" if args.hide_natural else "show", args.peek, not args.no_xray,
            not args.no_textures, args.minecraft_jar, outline=args.outline,
        )
        stats.pop("hover", None)
        print(json.dumps(stats))
        return 0
    app = ViewerApp(
        tile_set, args.filter, args.order, args.seed, args.region, args.radius, args.workers,
        args.start, args.file, args.size, state, not args.no_textures, args.minecraft_jar,
        args.layers, not args.no_xray, args.outline,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
