"""Objects from voxels: the grouping rules of the index.

The models say, tile by tile, which voxels a player placed (`tile.player`). An
object is a set of such voxels that hang together. The rules, which the plugin
implements a second time in Java (`Grouping`), are:

1. Two player voxels belong together when they touch by a face, an edge, or a
   corner (26-connectivity), also across the borders of tiles and of regions.
2. A component becomes an object when it has at least `MIN_OBJECT_VOXELS`
   voxels and is anchored: one of its voxels stands in a column the first
   stage marked in that tile's Y window, or beside one (the eight columns
   around it; for a voxel in the lowest or highest layer of its window also the
   window below or above), or is a rare block. The first stage is what keeps an
   untouched village out; the second stage alone would bring some of it back.
3. Voxels in no object stay in `tile.player` and are looked at again at the
   next regroup.
4. An object keeps its id while it lives: a component takes the id of the
   earlier object it shares most voxels with. New ids are given in the order of
   the components' first voxels (tile by `tx, ty, tz`, then bit index), so two
   implementations number a fresh index alike.

`regroup` with a set of tiles redoes only the objects those tiles can touch:
the tiles themselves, their neighbours, every tile of an object that reaches
into them, and whatever further tiles the new components run into.
"""

from __future__ import annotations

import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Iterable, Mapping

import numpy as np
from scipy import ndimage

from mcwiz_data.index.store import (
    MIN_OBJECT_VOXELS,
    TILE,
    TILE_VOXELS,
    decode_bits,
    decode_kinds,
    encode_bits,
)


TileKey = tuple[int, int, int]  # (tx, ty, tz)
_CONNECTIVITY = np.ones((3, 3, 3), dtype=np.int8)
_ALL_OFFSETS = [d for d in product((-1, 0, 1), repeat=3) if d != (0, 0, 0)]
# Each pair of neighbouring tiles is looked at once, from the tile that comes first.
_FORWARD_OFFSETS = [d for d in _ALL_OFFSETS if d > (0, 0, 0)]
MAX_MATERIALS_PER_OBJECT = 32


@dataclass
class TileVoxels:
    """The player voxels of one tile.

    `idx` are the bit indices `((x * 64) + y) * 64 + z` in ascending order,
    `kinds` the material id of each, `rare` whether each is a rare block.
    """

    idx: np.ndarray
    kinds: np.ndarray | None = None
    rare: np.ndarray | None = None


@dataclass
class Component:
    """A group of touching player voxels, before it is known whether it becomes an object."""

    voxels: int
    anchored: bool
    lo: tuple[int, int, int]
    hi: tuple[int, int, int]
    centre: tuple[float, float, float]
    order: int
    parts: dict[TileKey, np.ndarray] = field(default_factory=dict)  # tile -> ascending bit indices
    materials: Counter = field(default_factory=Counter)

    def is_object(self, min_voxels: int = MIN_OBJECT_VOXELS) -> bool:
        return self.anchored and self.voxels >= min_voxels


def _dilated_marks(key: TileKey, marks: Callable[[TileKey], np.ndarray | None]) -> np.ndarray:
    """`(64, 64)` bool: the columns of a tile that are marked or lie beside a marked column, in its own window."""
    tx, ty, tz = key
    halo = np.zeros((TILE + 2, TILE + 2), dtype=bool)
    for dx in (-1, 0, 1):
        for dz in (-1, 0, 1):
            plane = marks((tx + dx, ty, tz + dz))
            if plane is None:
                continue
            xs = slice(0, TILE) if dx == 0 else (slice(TILE - 1, TILE) if dx < 0 else slice(0, 1))
            zs = slice(0, TILE) if dz == 0 else (slice(TILE - 1, TILE) if dz < 0 else slice(0, 1))
            ox = 1 if dx == 0 else (0 if dx < 0 else TILE + 1)
            oz = 1 if dz == 0 else (0 if dz < 0 else TILE + 1)
            part = plane[xs, zs]
            halo[ox:ox + part.shape[0], oz:oz + part.shape[1]] = part
    return ndimage.maximum_filter(halo, size=3, mode="constant", cval=False)[1:-1, 1:-1]


def _adjacent_pairs(
    a_coords: np.ndarray, a_nodes: np.ndarray, b_coords: np.ndarray, b_nodes: np.ndarray, offset: tuple[int, int, int],
) -> set[tuple[int, int]]:
    """Node pairs of touching voxels of two tiles, tile b lying at `offset` of tile a.

    The coordinates are local, `(n, 3)` in X, Y, Z; only voxels on the faces
    between the two tiles can touch.
    """
    sel_a = np.ones(len(a_nodes), dtype=bool)
    sel_b = np.ones(len(b_nodes), dtype=bool)
    free = []
    for axis in range(3):
        if offset[axis] == 1:
            sel_a &= a_coords[:, axis] == TILE - 1
            sel_b &= b_coords[:, axis] == 0
        elif offset[axis] == -1:
            sel_a &= a_coords[:, axis] == 0
            sel_b &= b_coords[:, axis] == TILE - 1
        else:
            free.append(axis)
    if not sel_a.any() or not sel_b.any():
        return set()
    a_coords, a_nodes, b_coords, b_nodes = a_coords[sel_a], a_nodes[sel_a], b_coords[sel_b], b_nodes[sel_b]
    pairs: set[tuple[int, int]] = set()
    if not free:
        # Two tiles that meet in a corner have one voxel each there.
        pairs.add((int(a_nodes[0]), int(b_nodes[0])))
        return pairs
    # Node ids are stored plus one, 0 meaning no voxel. Along the axes the offset fixes, tile b has
    # one layer, so a position holds at most one voxel.
    grid = np.zeros((TILE + 2,) * len(free), dtype=np.int64)
    grid[tuple(b_coords[:, axis].astype(np.int64) + 1 for axis in free)] = b_nodes + 1
    for shift in product((-1, 0, 1), repeat=len(free)):
        other = grid[tuple(a_coords[:, axis].astype(np.int64) + 1 + step for axis, step in zip(free, shift))]
        hit = other > 0
        if hit.any():
            pairs.update(zip(a_nodes[hit].tolist(), (other[hit] - 1).tolist()))
    return pairs


def _find(parent: list[int], node: int) -> int:
    root = node
    while parent[root] != root:
        root = parent[root]
    while parent[node] != root:
        parent[node], node = root, parent[node]
    return root


def group_tiles(
    tiles: Mapping[TileKey, TileVoxels],
    marks: Callable[[TileKey], np.ndarray | None],
    y_min: int = 0,
) -> list[Component]:
    """Every component of the player voxels of `tiles`, in the order of their first voxels.

    `y_min` is the height of the world's lowest layer, where the tiles start
    counting: with it the boxes and centres of the components are block
    coordinates of the world.

    `marks(key)` gives the `(64, 64)` bool plane of the columns the first stage
    marked in a tile, or None; it is asked for the tiles around `tiles` too.
    Connections to tiles that are not in `tiles` are not followed: the caller
    passes a set of tiles that is closed (see `regroup`).
    """
    keys = sorted(key for key, tile in tiles.items() if len(tile.idx))
    rank = {key: i for i, key in enumerate(keys)}
    labels_of: dict[TileKey, np.ndarray] = {}
    base_of: dict[TileKey, int] = {}
    boundary: dict[TileKey, tuple[np.ndarray, np.ndarray]] = {}
    node_count = 0
    count_parts, anchored_parts, order_parts = [], [], []
    lo_parts, hi_parts, sum_parts = [], [], []
    material_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for key in keys:
        tile = tiles[key]
        idx = np.asarray(tile.idx, dtype=np.int64)
        dense = np.zeros(TILE_VOXELS, dtype=bool)
        dense[idx] = True
        labelled, count = ndimage.label(dense.reshape(TILE, TILE, TILE), structure=_CONNECTIVITY)
        lab = labelled.ravel()[idx].astype(np.int64) - 1  # 0-based local component of every voxel
        x, y, z = idx >> 12, (idx >> 6) & (TILE - 1), idx & (TILE - 1)

        near = _dilated_marks(key, marks)
        anchor = near[x, z]
        tx, ty, tz = key
        bottom, top = y == 0, y == TILE - 1
        if bottom.any():
            anchor = anchor | (bottom & _dilated_marks((tx, ty - 1, tz), marks)[x, z])
        if top.any():
            anchor = anchor | (top & _dilated_marks((tx, ty + 1, tz), marks)[x, z])
        if tile.rare is not None and len(tile.rare):
            anchor = anchor | np.asarray(tile.rare, dtype=bool)

        order = np.argsort(lab, kind="stable")
        starts = np.searchsorted(lab[order], np.arange(count))
        count_parts.append(np.bincount(lab, minlength=count))
        anchored_parts.append(np.maximum.reduceat(anchor[order].astype(np.int8), starts).astype(bool))
        # A stable sort keeps the ascending bit indices within a component, so the first is the lowest.
        order_parts.append(rank[key] * TILE_VOXELS + idx[order][starts])
        origin = np.array([tx * TILE, ty * TILE + y_min, tz * TILE], dtype=np.int64)
        local = np.stack([x, y, z], axis=1)
        lo_parts.append(np.minimum.reduceat(local[order], starts, axis=0) + origin)
        hi_parts.append(np.maximum.reduceat(local[order], starts, axis=0) + origin)
        sum_parts.append(np.add.reduceat(local[order].astype(np.float64), starts, axis=0)
                         + origin * np.bincount(lab, minlength=count)[:, None])
        if tile.kinds is not None and len(tile.kinds):
            pairs, pair_counts = np.unique(lab * 65536 + np.asarray(tile.kinds, dtype=np.int64), return_counts=True)
            material_rows.append((node_count + pairs // 65536, pairs % 65536, pair_counts))

        labels_of[key] = lab
        base_of[key] = node_count
        edge = (x == 0) | (x == TILE - 1) | (y == 0) | (y == TILE - 1) | (z == 0) | (z == TILE - 1)
        boundary[key] = (local[edge], node_count + lab[edge])
        node_count += count

    parent = list(range(node_count))
    for key in keys:
        a_coords, a_nodes = boundary[key]
        if not len(a_nodes):
            continue
        for offset in _FORWARD_OFFSETS:
            other = (key[0] + offset[0], key[1] + offset[1], key[2] + offset[2])
            if other not in boundary:
                continue
            b_coords, b_nodes = boundary[other]
            for a, b in _adjacent_pairs(a_coords, a_nodes, b_coords, b_nodes, offset):
                ra, rb = _find(parent, a), _find(parent, b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    if not node_count:
        return []

    roots = np.array([_find(parent, node) for node in range(node_count)], dtype=np.int64)
    unique_roots, component_of = np.unique(roots, return_inverse=True)
    total = len(unique_roots)
    counts = np.concatenate(count_parts)
    voxels = np.bincount(component_of, weights=counts, minlength=total).astype(np.int64)
    anchored = np.zeros(total, dtype=bool)
    np.logical_or.at(anchored, component_of, np.concatenate(anchored_parts))
    first = np.full(total, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first, component_of, np.concatenate(order_parts))
    lo = np.full((total, 3), np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.full((total, 3), np.iinfo(np.int64).min, dtype=np.int64)
    np.minimum.at(lo, component_of, np.concatenate(lo_parts))
    np.maximum.at(hi, component_of, np.concatenate(hi_parts))
    sums = np.zeros((total, 3), dtype=np.float64)
    np.add.at(sums, component_of, np.concatenate(sum_parts))

    components = [
        Component(
            voxels=int(voxels[i]),
            anchored=bool(anchored[i]),
            lo=tuple(int(v) for v in lo[i]),
            hi=tuple(int(v) for v in hi[i]),
            centre=tuple(float(v) for v in sums[i] / voxels[i]),
            order=int(first[i]),
        )
        for i in range(total)
    ]
    for nodes, kinds, kind_counts in material_rows:
        for node, kind, n in zip(component_of[nodes].tolist(), kinds.tolist(), kind_counts.tolist()):
            components[node].materials[kind] += n
    for key in keys:
        lab = labels_of[key]
        owner = component_of[base_of[key] + lab]
        idx = np.asarray(tiles[key].idx, dtype=np.int32)
        for component in np.unique(owner).tolist():
            components[component].parts[key] = idx[owner == component]
    components.sort(key=lambda c: c.order)
    return components


def _neighbours(key: TileKey) -> list[TileKey]:
    return [(key[0] + dx, key[1] + dy, key[2] + dz) for dx, dy, dz in _ALL_OFFSETS]


class _TileReader:
    """Tiles of one world from the index, each read once."""

    def __init__(self, conn: sqlite3.Connection, world_id: int):
        self.conn = conn
        self.world_id = world_id
        self._marks: dict[TileKey, np.ndarray | None] = {}
        self._voxels: dict[TileKey, TileVoxels | None] = {}

    def marks(self, key: TileKey) -> np.ndarray | None:
        if key not in self._marks:
            row = self.conn.execute(
                "SELECT marked FROM tile WHERE world_id = ? AND tx = ? AND ty = ? AND tz = ?", (self.world_id, *key)
            ).fetchone()
            self._marks[key] = None if row is None or row[0] is None else decode_bits(row[0], (TILE, TILE))
        return self._marks[key]

    def voxels(self, key: TileKey) -> TileVoxels | None:
        """The player voxels of a tile, or None when it has none."""
        if key not in self._voxels:
            row = self.conn.execute(
                "SELECT player, kinds, rare, marked FROM tile WHERE world_id = ? AND tx = ? AND ty = ? AND tz = ?",
                (self.world_id, *key),
            ).fetchone()
            tile = None
            if row is not None:
                self._marks.setdefault(key, None if row[3] is None else decode_bits(row[3], (TILE, TILE)))
                if row[0] is not None:
                    flat = decode_bits(row[0], (TILE_VOXELS,))
                    idx = np.flatnonzero(flat).astype(np.int32)
                    if len(idx):
                        kinds = decode_kinds(row[1])
                        rare = None if row[2] is None else decode_bits(row[2], (TILE_VOXELS,))[idx]
                        tile = TileVoxels(idx=idx, kinds=kinds if len(kinds) == len(idx) else None, rare=rare)
            self._voxels[key] = tile
        return self._voxels[key]

    def all_keys(self) -> list[TileKey]:
        return [
            (int(r[0]), int(r[1]), int(r[2]))
            for r in self.conn.execute(
                "SELECT tx, ty, tz FROM tile WHERE world_id = ? AND player_voxels > 0 ORDER BY tx, ty, tz", (self.world_id,)
            )
        ]


def _objects_in(conn: sqlite3.Connection, world_id: int, keys: Iterable[TileKey]) -> set[int]:
    found: set[int] = set()
    for key in keys:
        found.update(int(r[0]) for r in conn.execute(
            "SELECT object_id FROM object_part WHERE world_id = ? AND tx = ? AND ty = ? AND tz = ?", (world_id, *key)))
    return found


def _tiles_of(conn: sqlite3.Connection, object_ids: Iterable[int]) -> set[TileKey]:
    found: set[TileKey] = set()
    for object_id in object_ids:
        found.update((int(r[0]), int(r[1]), int(r[2])) for r in conn.execute(
            "SELECT tx, ty, tz FROM object_part WHERE object_id = ?", (object_id,)))
    return found


def regroup(
    conn: sqlite3.Connection,
    world_id: int,
    tiles: Iterable[TileKey] | None = None,
    now: int | None = None,
    min_voxels: int = MIN_OBJECT_VOXELS,
) -> dict:
    """Rebuild the objects of a world from its tiles, all of them or those `tiles` can touch.

    Returns counts: `objects` written, `kept` ids carried over, `created`,
    `removed`, and `tiles` looked at. The caller commits.
    """
    now = int(time.time()) if now is None else int(now)
    reader = _TileReader(conn, world_id)
    if tiles is None:
        scope = set(reader.all_keys())
        old_ids = {int(r[0]) for r in conn.execute("SELECT id FROM object WHERE world_id = ?", (world_id,))}
    else:
        scope = set()
        frontier = set()
        for key in tiles:
            key = (int(key[0]), int(key[1]), int(key[2]))
            frontier.add(key)
            frontier.update(_neighbours(key))
        old_ids = set()
        # Grow the scope until it is closed: every tile of every object that reaches into it, and
        # every tile holding voxels that touch a voxel inside it.
        while frontier:
            scope |= frontier
            new_ids = _objects_in(conn, world_id, frontier) - old_ids
            old_ids |= new_ids
            frontier = _tiles_of(conn, new_ids) - scope
            if frontier:
                continue
            for key in sorted(scope):
                inside = reader.voxels(key)
                if inside is None:
                    continue
                a_coords, a_nodes = _boundary(inside)
                if not len(a_nodes):
                    continue
                for offset in _ALL_OFFSETS:
                    other = (key[0] + offset[0], key[1] + offset[1], key[2] + offset[2])
                    if other in scope or other in frontier:
                        continue
                    outside = reader.voxels(other)
                    if outside is None:
                        continue
                    b_coords, b_nodes = _boundary(outside)
                    if _adjacent_pairs(a_coords, a_nodes, b_coords, b_nodes, offset):
                        frontier.add(other)

    present = {key: voxels for key in scope if (voxels := reader.voxels(key)) is not None}
    world = conn.execute("SELECT y_min FROM world WHERE id = ?", (world_id,)).fetchone()
    y_min = -64 if world is None else int(world[0])
    components = [c for c in group_tiles(present, reader.marks, y_min) if c.is_object(min_voxels)]

    # Which earlier object does each component continue? The one it shares most voxels with.
    old_rows: dict[int, sqlite3.Row] = {}
    ordered_ids = sorted(old_ids)
    for start in range(0, len(ordered_ids), 500):
        chunk = ordered_ids[start:start + 500]
        for row in conn.execute(
            f"SELECT id, voxels, first_seen, updated_at FROM object WHERE id IN ({','.join('?' * len(chunk))})", chunk
        ):
            old_rows[int(row["id"])] = row
    shared_total: Counter = Counter()  # (component, old id) -> voxels they share
    if old_rows:
        parts_in: dict[TileKey, list[tuple[int, np.ndarray]]] = {}
        for number, component in enumerate(components):
            for key, idx in component.parts.items():
                parts_in.setdefault(key, []).append((number, idx))
        # One tile at a time: a map of the whole scope at once would be a megabyte per tile.
        for key, parts in parts_in.items():
            owner = np.full(TILE_VOXELS, -1, dtype=np.int32)
            for number, idx in parts:
                owner[idx] = number
            for row in conn.execute(
                "SELECT object_id, mask FROM object_part WHERE world_id = ? AND tx = ? AND ty = ? AND tz = ?",
                (world_id, *key),
            ):
                shared = owner[decode_bits(row[1], (TILE_VOXELS,))]
                shared = shared[shared >= 0]
                for number, n in zip(*np.unique(shared, return_counts=True)):
                    shared_total[(int(number), int(row[0]))] += int(n)
    assigned: dict[int, int] = {}
    taken: set[int] = set()
    unchanged: set[int] = set()
    for (number, old_id), n in sorted(shared_total.items(), key=lambda item: (-item[1], item[0])):
        if number in assigned or old_id in taken or old_id not in old_rows:
            continue
        assigned[number] = old_id
        taken.add(old_id)
        if n == components[number].voxels == int(old_rows[old_id]["voxels"]):
            unchanged.add(old_id)

    next_id = int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM object").fetchone()[0]) + 1
    removed = old_ids - taken
    for old_id in old_ids:
        conn.execute("DELETE FROM object_part WHERE object_id = ?", (old_id,))
        conn.execute("DELETE FROM object_material WHERE object_id = ?", (old_id,))
    for old_id in removed:
        conn.execute("DELETE FROM object WHERE id = ?", (old_id,))
    # Who built an object is worked out from its voxels, so it is forgotten with them: for an object
    # that is gone, and for one that changed, whose authors are found again when asked for.
    for old_id in old_ids - unchanged:
        conn.execute("DELETE FROM object_author WHERE object_id = ?", (old_id,))

    created = 0
    for number, component in enumerate(components):
        object_id = assigned.get(number)
        if object_id is None:
            object_id, next_id, created = next_id, next_id + 1, created + 1
            first_seen = updated_at = now
        else:
            first_seen = int(old_rows[object_id]["first_seen"])
            updated_at = int(old_rows[object_id]["updated_at"]) if object_id in unchanged else now
        conn.execute(
            "INSERT INTO object (id, world_id, voxels, tiles, min_x, min_y, min_z, max_x, max_y, max_z, cx, cy, cz,"
            " first_seen, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(id) DO UPDATE SET voxels = excluded.voxels, tiles = excluded.tiles,"
            " min_x = excluded.min_x, min_y = excluded.min_y, min_z = excluded.min_z,"
            " max_x = excluded.max_x, max_y = excluded.max_y, max_z = excluded.max_z,"
            " cx = excluded.cx, cy = excluded.cy, cz = excluded.cz, updated_at = excluded.updated_at",
            (object_id, world_id, component.voxels, len(component.parts), *component.lo, *component.hi,
             *component.centre, first_seen, updated_at),
        )
        for key, idx in component.parts.items():
            mask = np.zeros(TILE_VOXELS, dtype=bool)
            mask[idx] = True
            conn.execute(
                "INSERT INTO object_part (object_id, world_id, tx, ty, tz, voxels, mask) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (object_id, world_id, *key, len(idx), encode_bits(mask)),
            )
        conn.executemany(
            "INSERT INTO object_material (object_id, material_id, voxels) VALUES (?, ?, ?)",
            [(object_id, int(kind), int(n)) for kind, n in component.materials.most_common(MAX_MATERIALS_PER_OBJECT)],
        )
    return {
        "objects": len(components), "kept": len(taken), "created": created, "removed": len(removed),
        "tiles": len(scope),
    }


def _boundary(tile: TileVoxels) -> tuple[np.ndarray, np.ndarray]:
    """The voxels of a tile that lie on one of its faces, as local coordinates and one node each."""
    idx = np.asarray(tile.idx, dtype=np.int64)
    x, y, z = idx >> 12, (idx >> 6) & (TILE - 1), idx & (TILE - 1)
    edge = (x == 0) | (x == TILE - 1) | (y == 0) | (y == TILE - 1) | (z == 0) | (z == TILE - 1)
    return np.stack([x[edge], y[edge], z[edge]], axis=1), np.arange(int(edge.sum()), dtype=np.int64)
