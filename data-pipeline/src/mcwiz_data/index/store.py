"""Opening the index file, and the codec of its masks.

The plugin implements the same codec in Java (`MaskCodec`). The two are held
together by `tests/fixtures/index_masks.json`, which both test suites read: a
mask order that differs between the two sides shows there, not in a world.
"""

from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


INDEX_FORMAT = "mcwiz_index_v1"
# Bump when the rules of `grouping` change, so that a reader knows the objects need rebuilding.
GROUPING_VERSION = 1
MIN_OBJECT_VOXELS = 4
TILE = 64
TILE_VOXELS = TILE ** 3
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "data" / "index_schema.sql"


def open_index(path: str | Path, create: bool = True) -> sqlite3.Connection:
    """Open an index file, creating its tables when it is new.

    Refuses a file of another format. WAL journalling lets the plugin read
    while the indexer or the scanner writes.
    """
    path = Path(path)
    if not create and not path.exists():
        raise FileNotFoundError(f"No index at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    # An index made before the dirty queue knew which tiles of a stack changed.
    if "windows" not in {str(row[1]) for row in conn.execute("PRAGMA table_info(dirty_column)")}:
        conn.execute("ALTER TABLE dirty_column ADD COLUMN windows INTEGER NOT NULL DEFAULT 0")
    stored = get_meta(conn, "format")
    if stored is None:
        set_meta(conn, "format", INDEX_FORMAT)
        set_meta(conn, "grouping_version", str(GROUPING_VERSION))
        set_meta(conn, "min_object_voxels", str(MIN_OBJECT_VOXELS))
        conn.commit()
    elif stored != INDEX_FORMAT:
        conn.close()
        raise ValueError(f"{path} is an index of format {stored!r}, this code reads {INDEX_FORMAT!r}")
    return conn


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return None if row is None else str(row[0])


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                 (key, value))


def world_id(conn: sqlite3.Connection, name: str, y_min: int = -64, y_max: int = 320, uid: str | None = None) -> int:
    """The id of a world by its name, adding the world when the index does not know it."""
    row = conn.execute("SELECT id FROM world WHERE name = ?", (name,)).fetchone()
    if row is not None:
        return int(row[0])
    cursor = conn.execute("INSERT INTO world (name, uid, y_min, y_max) VALUES (?, ?, ?, ?)", (name, uid, y_min, y_max))
    return int(cursor.lastrowid)


def bundle_id(conn: sqlite3.Connection, name: str, details: Mapping | None = None) -> int:
    row = conn.execute("SELECT id FROM bundle WHERE name = ?", (name,)).fetchone()
    if row is not None:
        return int(row[0])
    cursor = conn.execute("INSERT INTO bundle (name, details) VALUES (?, ?)",
                          (name, json.dumps(dict(details or {}), sort_keys=True)))
    return int(cursor.lastrowid)


def material_ids(conn: sqlite3.Connection, names: Iterable[str]) -> dict[str, int]:
    """Material id by name, adding the names the index lacks."""
    names = list(names)
    known = {str(row[1]): int(row[0]) for row in conn.execute("SELECT id, name FROM material")}
    for name in names:
        if name not in known:
            known[name] = int(conn.execute("INSERT INTO material (name) VALUES (?)", (name,)).lastrowid)
    return {name: known[name] for name in names}


def encode_bits(mask: np.ndarray) -> bytes:
    """Deflated bit mask of a boolean array in C order: `(x, y, z)` for a tile, `(x, z)` for its columns."""
    return zlib.compress(np.packbits(np.ascontiguousarray(mask, dtype=bool).ravel(), bitorder="little").tobytes())


def decode_bits(blob: bytes | None, shape: tuple[int, ...]) -> np.ndarray:
    """Boolean array of `shape` from `encode_bits`; all False for a missing blob."""
    size = int(np.prod(shape))
    if blob is None:
        return np.zeros(shape, dtype=bool)
    raw = np.frombuffer(zlib.decompress(blob), dtype=np.uint8)
    if raw.size * 8 < size:
        raise ValueError(f"mask holds {raw.size * 8} bits, {size} expected")
    return np.unpackbits(raw, bitorder="little", count=size).astype(bool).reshape(shape)


def encode_kinds(material: np.ndarray) -> bytes:
    """Deflated little-endian uint16 material ids, one per set bit of the tile's player mask in bit order."""
    return zlib.compress(np.ascontiguousarray(material, dtype="<u2").tobytes())


def decode_kinds(blob: bytes | None) -> np.ndarray:
    if blob is None:
        return np.zeros(0, dtype=np.uint16)
    return np.frombuffer(zlib.decompress(blob), dtype="<u2").astype(np.uint16)
