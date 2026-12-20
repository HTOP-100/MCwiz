-- The MCwiz index, format mcwiz_index_v1.
--
-- One SQLite file holds what the detector found in the worlds of a server. The offline indexer
-- (mcwiz-data build-index) and the plugin write the same file; the plugin copies this schema into
-- its jar at build time, so there is one definition.
--
-- A tile is a 64 x 64 x 64 block of the world on the detector's grid:
--   tx = floor(x / 64), tz = floor(z / 64), ty = floor((y - y_min) / 64)
-- A bit mask over a tile holds one bit per voxel in the order ((x * 64) + y) * 64 + z of the
-- local coordinates, bit i in byte i / 8 at position i % 8, the whole deflated with zlib. A mask
-- over the columns of a tile (`marked`) is 64 x 64 bits in the order x * 64 + z, packed and
-- deflated the same way.

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS world (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  uid TEXT,
  y_min INTEGER NOT NULL DEFAULT -64,
  y_max INTEGER NOT NULL DEFAULT 320
);

-- The models and settings a tile was read with. A tile of another bundle than the current one
-- is stale and due for a rescan.
CREATE TABLE IF NOT EXISTS bundle (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  details TEXT NOT NULL DEFAULT '{}'
);

-- Block kinds as the detector names them (wood and some colours merged: wood_planks, wool).
CREATE TABLE IF NOT EXISTS material (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE
);

-- A column stack (all tiles above one another) the detector has read, and when. Absent tiles
-- of a scanned stack hold nothing a player built.
CREATE TABLE IF NOT EXISTS scan_column (
  world_id INTEGER NOT NULL,
  tx INTEGER NOT NULL,
  tz INTEGER NOT NULL,
  scanned_at INTEGER NOT NULL,
  bundle_id INTEGER NOT NULL,
  PRIMARY KEY (world_id, tx, tz)
) WITHOUT ROWID;

-- Column stacks whose blocks changed after they were read. The scanner works this queue off.
--   windows: bit ty set when tile (tx, ty, tz) has to be read again, because a block changed in it
--            or within the margin the second stage reads around it; 0 for the whole stack
CREATE TABLE IF NOT EXISTS dirty_column (
  world_id INTEGER NOT NULL,
  tx INTEGER NOT NULL,
  tz INTEGER NOT NULL,
  first_at INTEGER NOT NULL,
  last_at INTEGER NOT NULL,
  changes INTEGER NOT NULL DEFAULT 1,
  windows INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (world_id, tx, tz)
) WITHOUT ROWID;

-- What the models said about a tile. Only tiles the first stage marked or the second stage
-- looked at have a row.
--   marked: columns the first stage marked in this tile
--   player: voxels the second stage calls placed by a player (the source of every object)
--   kinds:  one little-endian uint16 material id per set bit of `player`, in bit order, deflated
--   rare:   the voxels of `player` that are blocks no world generates (a beacon, a shulker box)
CREATE TABLE IF NOT EXISTS tile (
  world_id INTEGER NOT NULL,
  tx INTEGER NOT NULL,
  ty INTEGER NOT NULL,
  tz INTEGER NOT NULL,
  judged INTEGER NOT NULL DEFAULT 0,
  player_voxels INTEGER NOT NULL DEFAULT 0,
  marked BLOB,
  player BLOB,
  kinds BLOB,
  rare BLOB,
  PRIMARY KEY (world_id, tx, ty, tz)
) WITHOUT ROWID;

-- An object: player voxels that hang together (26-connected, across tiles and regions), at
-- least `min_object_voxels` of them, with a voxel on or beside a column the first stage marked
-- or a rare block. Derived from `tile.player`; `regroup` can rebuild every row. The box and the
-- centre are block coordinates of the world.
CREATE TABLE IF NOT EXISTS object (
  id INTEGER PRIMARY KEY,
  world_id INTEGER NOT NULL,
  voxels INTEGER NOT NULL,
  tiles INTEGER NOT NULL,
  min_x INTEGER NOT NULL,
  min_y INTEGER NOT NULL,
  min_z INTEGER NOT NULL,
  max_x INTEGER NOT NULL,
  max_y INTEGER NOT NULL,
  max_z INTEGER NOT NULL,
  cx REAL NOT NULL,
  cy REAL NOT NULL,
  cz REAL NOT NULL,
  first_seen INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS object_by_size ON object (world_id, voxels);
CREATE INDEX IF NOT EXISTS object_by_place ON object (world_id, cx, cz);

-- The voxels of an object inside one tile.
CREATE TABLE IF NOT EXISTS object_part (
  object_id INTEGER NOT NULL,
  world_id INTEGER NOT NULL,
  tx INTEGER NOT NULL,
  ty INTEGER NOT NULL,
  tz INTEGER NOT NULL,
  voxels INTEGER NOT NULL,
  mask BLOB NOT NULL,
  PRIMARY KEY (object_id, tx, ty, tz)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS object_part_by_tile ON object_part (world_id, tx, ty, tz);

CREATE TABLE IF NOT EXISTS object_material (
  object_id INTEGER NOT NULL,
  material_id INTEGER NOT NULL,
  voxels INTEGER NOT NULL,
  PRIMARY KEY (object_id, material_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS object_material_by_material ON object_material (material_id, object_id);

-- Who placed the blocks of an object, when a block log (CoreProtect) could tell. An object the
-- log was asked about also has a row for the user '#unknown' with the number of its blocks the
-- log does not know a placer of (0 when it knows them all); an object without any row has not
-- been asked about, or has changed since.
CREATE TABLE IF NOT EXISTS object_author (
  object_id INTEGER NOT NULL,
  user TEXT NOT NULL,
  uuid TEXT,
  blocks INTEGER NOT NULL,
  first_at INTEGER,
  last_at INTEGER,
  PRIMARY KEY (object_id, user)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS object_author_by_user ON object_author (user, object_id);
