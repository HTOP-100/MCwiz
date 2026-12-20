package com.mcwiz.index;

import com.mcwiz.scan.Bundle;
import com.mcwiz.scan.Detector;
import com.mcwiz.scan.TileResult;

import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Collection;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Writes what the detector finds into the index, the way {@code mcwiz-data build-index} does.
 *
 * <p>A writer has an index connection of its own: with WAL journalling the lookups of the other
 * connection go on reading while a scan writes. Every method is one transaction.
 */
public final class IndexWriter {
    /** A column stack whose blocks changed, and which of its tiles have to be read again. */
    public record Dirty(int tx, int tz, long windows, long firstAt, long lastAt, int changes) {
        /** Whether a tile of the stack is due; a stack without a mask is due as a whole. */
        public boolean window(int ty) {
            return windows == 0 || (windows >>> ty & 1) != 0;
        }
    }

    private final IndexStore store;
    private final Connection connection;
    private final int bundleId;
    private final int[] materialOfKind;
    private final int minObjectVoxels;

    public IndexWriter(IndexStore store, Bundle bundle) throws SQLException {
        this.store = store;
        this.connection = store.connection();
        this.minObjectVoxels = bundle.minObjectVoxels;
        synchronized (store) {
            connection.setAutoCommit(false);
            try {
                bundleId = bundleId(bundle.name, bundle.details);
                Map<String, Integer> known = store.materialIds();
                materialOfKind = new int[bundle.vocab.length];
                try (PreparedStatement insert = connection.prepareStatement(
                        "INSERT INTO material (name) VALUES (?)", Statement.RETURN_GENERATED_KEYS)) {
                    for (int kind = 0; kind < bundle.vocab.length; kind++) {
                        Integer id = known.get(bundle.vocab[kind]);
                        if (id == null) {
                            insert.setString(1, bundle.vocab[kind]);
                            insert.executeUpdate();
                            try (ResultSet keys = insert.getGeneratedKeys()) {
                                keys.next();
                                id = keys.getInt(1);
                            }
                            known.put(bundle.vocab[kind], id);
                        }
                        materialOfKind[kind] = id;
                    }
                }
                connection.commit();
            } catch (SQLException | RuntimeException e) {
                connection.rollback();
                throw e;
            } finally {
                connection.setAutoCommit(true);
            }
        }
    }

    private int bundleId(String name, String details) throws SQLException {
        try (PreparedStatement select = connection.prepareStatement("SELECT id FROM bundle WHERE name = ?")) {
            select.setString(1, name);
            try (ResultSet rows = select.executeQuery()) {
                if (rows.next()) {
                    return rows.getInt(1);
                }
            }
        }
        try (PreparedStatement insert = connection.prepareStatement(
                "INSERT INTO bundle (name, details) VALUES (?, ?)", Statement.RETURN_GENERATED_KEYS)) {
            insert.setString(1, name);
            insert.setString(2, details);
            insert.executeUpdate();
            try (ResultSet keys = insert.getGeneratedKeys()) {
                keys.next();
                return keys.getInt(1);
            }
        }
    }

    public IndexStore store() {
        return store;
    }

    public int bundleId() {
        return bundleId;
    }

    private interface Work<T> {
        T run() throws SQLException;
    }

    private <T> T transaction(Work<T> work) throws SQLException {
        synchronized (store) {
            connection.setAutoCommit(false);
            try {
                T result = work.run();
                connection.commit();
                return result;
            } catch (SQLException | RuntimeException e) {
                connection.rollback();
                throw e;
            } finally {
                connection.setAutoCommit(true);
            }
        }
    }

    /**
     * Replaces what the index holds of a region by a fresh scan of it, and rebuilds the objects
     * the region's tiles can touch.
     *
     * @param scannedAt unix seconds at which the scan began; changes noted later stay due
     */
    public Grouping.Result writeRegion(int worldId, Detector.RegionScan scan, long scannedAt) throws SQLException {
        return transaction(() -> {
            int tx0 = scan.rx * 8, tz0 = scan.rz * 8;
            List<Grouping.TileKey> touched = new ArrayList<>();
            try (PreparedStatement before = connection.prepareStatement(
                    "SELECT tx, ty, tz FROM tile WHERE world_id = ? AND tx BETWEEN ? AND ? AND tz BETWEEN ? AND ?"
                            + " AND player_voxels > 0")) {
                before.setInt(1, worldId);
                before.setInt(2, tx0);
                before.setInt(3, tx0 + 7);
                before.setInt(4, tz0);
                before.setInt(5, tz0 + 7);
                try (ResultSet rows = before.executeQuery()) {
                    while (rows.next()) {
                        touched.add(new Grouping.TileKey(rows.getInt(1), rows.getInt(2), rows.getInt(3)));
                    }
                }
            }
            try (PreparedStatement delete = connection.prepareStatement(
                    "DELETE FROM tile WHERE world_id = ? AND tx BETWEEN ? AND ? AND tz BETWEEN ? AND ?")) {
                delete.setInt(1, worldId);
                delete.setInt(2, tx0);
                delete.setInt(3, tx0 + 7);
                delete.setInt(4, tz0);
                delete.setInt(5, tz0 + 7);
                delete.executeUpdate();
            }
            saveTiles(worldId, scan.tiles, null);
            for (TileResult tile : scan.tiles) {
                if (tile.player != null) {
                    touched.add(new Grouping.TileKey(tile.tx, tile.ty, tile.tz));
                }
            }
            markScanned(worldId, scan.stacks, scannedAt);
            return touched.isEmpty() ? new Grouping.Result(0, 0, 0, 0, 0)
                    : Grouping.regroup(connection, worldId, touched, scannedAt, minObjectVoxels);
        });
    }

    /**
     * Replaces single tiles and rebuilds the objects they can touch. A tile with nothing to keep
     * loses its row.
     *
     * @param stacks the column stacks, as {@code {tx, tz}}, these tiles complete the reading of
     */
    public Grouping.Result writeTiles(int worldId, Collection<TileResult> tiles, List<int[]> stacks, long scannedAt)
            throws SQLException {
        return transaction(() -> {
            List<Grouping.TileKey> touched = new ArrayList<>();
            saveTiles(worldId, tiles, touched);
            markScanned(worldId, stacks, scannedAt);
            return touched.isEmpty() ? new Grouping.Result(0, 0, 0, 0, 0)
                    : Grouping.regroup(connection, worldId, touched, scannedAt, minObjectVoxels);
        });
    }

    // A changed terrain block often leaves the prediction identical. Regrouping an unchanged
    // tile can otherwise walk the entire connected city. Compare all fields, including material
    // and anchor masks. Different compression of equal contents only costs one extra regroup.
    private void saveTiles(int worldId, Collection<TileResult> tiles, List<Grouping.TileKey> touched) throws SQLException {
        try (PreparedStatement delete = connection.prepareStatement(
                "DELETE FROM tile WHERE world_id = ? AND tx = ? AND ty = ? AND tz = ?");
             PreparedStatement insert = connection.prepareStatement(
                "INSERT INTO tile (world_id, tx, ty, tz, judged, player_voxels, marked, player, kinds, rare)"
                        + " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                        + " ON CONFLICT(world_id, tx, ty, tz) DO UPDATE SET judged=excluded.judged,"
                        + " player_voxels=excluded.player_voxels, marked=excluded.marked, player=excluded.player,"
                        + " kinds=excluded.kinds, rare=excluded.rare"
                        + " WHERE judged IS NOT excluded.judged OR player_voxels IS NOT excluded.player_voxels"
                        + " OR marked IS NOT excluded.marked OR player IS NOT excluded.player"
                        + " OR kinds IS NOT excluded.kinds OR rare IS NOT excluded.rare")) {
            for (TileResult tile : tiles) {
                // A judged but empty tile must stay: it prevents spillover scanning it again.
                if (tile.isEmpty() && !tile.judged) {
                    delete.setInt(1, worldId);
                    delete.setInt(2, tile.tx);
                    delete.setInt(3, tile.ty);
                    delete.setInt(4, tile.tz);
                    if (delete.executeUpdate() != 0 && touched != null) {
                        touched.add(new Grouping.TileKey(tile.tx, tile.ty, tile.tz));
                    }
                    continue;
                }
                int voxels = tile.playerVoxels();
                insert.setInt(1, worldId);
                insert.setInt(2, tile.tx);
                insert.setInt(3, tile.ty);
                insert.setInt(4, tile.tz);
                insert.setInt(5, tile.judged ? 1 : 0);
                insert.setInt(6, voxels);
                insert.setBytes(7, tile.marked == null || tile.marked.isEmpty() ? null
                        : MaskCodec.encodeBits(tile.marked, MaskCodec.TILE_COLUMNS));
                insert.setBytes(8, voxels == 0 ? null : MaskCodec.encodeBits(tile.player, MaskCodec.TILE_VOXELS));
                byte[] kinds = null;
                if (voxels > 0 && tile.kinds != null) {
                    int[] materials = new int[tile.kinds.length];
                    for (int i = 0; i < materials.length; i++) {
                        materials[i] = materialOfKind[tile.kinds[i]];
                    }
                    kinds = MaskCodec.encodeKinds(materials);
                }
                insert.setBytes(9, kinds);
                insert.setBytes(10, tile.rare == null || tile.rare.isEmpty() ? null
                        : MaskCodec.encodeBits(tile.rare, MaskCodec.TILE_VOXELS));
                if (insert.executeUpdate() != 0 && touched != null) {
                    touched.add(new Grouping.TileKey(tile.tx, tile.ty, tile.tz));
                }
            }
        }
    }

    private void markScanned(int worldId, List<int[]> stacks, long scannedAt) throws SQLException {
        try (PreparedStatement scanned = connection.prepareStatement(
                "INSERT OR REPLACE INTO scan_column (world_id, tx, tz, scanned_at, bundle_id) VALUES (?, ?, ?, ?, ?)");
             PreparedStatement clean = connection.prepareStatement(
                     // Only the scanner drains changes to SQLite, between scans. Later edits, even
                     // in the same second, are still in the in-memory buffer until after this commit.
                     "DELETE FROM dirty_column WHERE world_id = ? AND tx = ? AND tz = ? AND last_at <= ?")) {
            for (int[] stack : stacks) {
                scanned.setInt(1, worldId);
                scanned.setInt(2, stack[0]);
                scanned.setInt(3, stack[1]);
                scanned.setLong(4, scannedAt);
                scanned.setInt(5, bundleId);
                scanned.addBatch();
                clean.setInt(1, worldId);
                clean.setInt(2, stack[0]);
                clean.setInt(3, stack[1]);
                clean.setLong(4, scannedAt);
                clean.addBatch();
            }
            scanned.executeBatch();
            clean.executeBatch();
        }
    }

    /** Notes column stacks whose blocks changed; a stack noted before keeps its first time. */
    public void markDirty(int worldId, Collection<Dirty> stacks) throws SQLException {
        if (stacks.isEmpty()) {
            return;
        }
        transaction(() -> {
            try (PreparedStatement upsert = connection.prepareStatement(
                    "INSERT INTO dirty_column (world_id, tx, tz, first_at, last_at, changes, windows)"
                            + " SELECT ?, ?, ?, ?, ?, ?, ? WHERE NOT EXISTS (SELECT 1 FROM scan_column"
                            + " WHERE world_id=? AND tx=? AND tz=? AND scanned_at > ? AND bundle_id=?)"
                            + " ON CONFLICT(world_id, tx, tz) DO UPDATE SET"
                            + " first_at = MIN(first_at, excluded.first_at), last_at = MAX(last_at, excluded.last_at),"
                            + " changes = changes + excluded.changes,"
                            + " windows = CASE WHEN windows = 0 OR excluded.windows = 0 THEN 0"
                            + " ELSE windows | excluded.windows END")) {
                for (Dirty stack : stacks) {
                    upsert.setInt(1, worldId);
                    upsert.setInt(2, stack.tx());
                    upsert.setInt(3, stack.tz());
                    upsert.setLong(4, stack.firstAt());
                    upsert.setLong(5, stack.lastAt());
                    upsert.setInt(6, stack.changes());
                    upsert.setLong(7, stack.windows());
                    // A late block-log report can already be covered by the last scan.
                    upsert.setInt(8, worldId);
                    upsert.setInt(9, stack.tx());
                    upsert.setInt(10, stack.tz());
                    upsert.setLong(11, stack.lastAt());
                    upsert.setInt(12, bundleId);
                    upsert.addBatch();
                }
                upsert.executeBatch();
            }
            return null;
        });
    }

    /**
     * The oldest waiting stacks first. Isolated edits have a longer quiet period. The hard
     * deadline also applies to a stack being edited continuously.
     */
    public List<Dirty> dirty(int worldId, long quietSince, long waitingSince, int limit) throws SQLException {
        return dirty(worldId, quietSince, quietSince, 1, waitingSince, limit);
    }

    public List<Dirty> dirty(int worldId, long quietSince, long sparseSince, int threshold, long waitingSince, int limit)
            throws SQLException {
        synchronized (store) {
            List<Dirty> stacks = new ArrayList<>();
            try (PreparedStatement select = connection.prepareStatement(
                    "SELECT tx, tz, windows, first_at, last_at, changes FROM dirty_column WHERE world_id = ?"
                            + " AND (first_at <= ? OR last_at <= CASE WHEN changes >= ? OR windows = 0"
                            + " THEN ? ELSE ? END) ORDER BY first_at, last_at LIMIT ?")) {
                select.setInt(1, worldId);
                select.setLong(2, waitingSince);
                select.setInt(3, threshold);
                select.setLong(4, quietSince);
                select.setLong(5, sparseSince);
                select.setInt(6, limit);
                try (ResultSet rows = select.executeQuery()) {
                    while (rows.next()) {
                        stacks.add(new Dirty(rows.getInt(1), rows.getInt(2), rows.getLong(3), rows.getLong(4),
                                rows.getLong(5), rows.getInt(6)));
                    }
                }
            }
            return stacks;
        }
    }

    /** What the index holds of single tiles, for a scan that builds on it; tiles without a row are absent. */
    public Map<Grouping.TileKey, TileResult> tiles(int worldId, Collection<Grouping.TileKey> keys) throws SQLException {
        synchronized (store) {
            Map<Grouping.TileKey, TileResult> found = new HashMap<>();
            try (PreparedStatement select = connection.prepareStatement(
                    "SELECT judged, marked, player FROM tile WHERE world_id = ? AND tx = ? AND ty = ? AND tz = ?")) {
                for (Grouping.TileKey key : keys) {
                    select.setInt(1, worldId);
                    select.setInt(2, key.tx());
                    select.setInt(3, key.ty());
                    select.setInt(4, key.tz());
                    try (ResultSet rows = select.executeQuery()) {
                        if (rows.next()) {
                            TileResult tile = new TileResult(key.tx(), key.ty(), key.tz());
                            tile.judged = rows.getInt(1) != 0;
                            BitSet marked = MaskCodec.decodeBits(rows.getBytes(2));
                            BitSet player = MaskCodec.decodeBits(rows.getBytes(3));
                            tile.marked = marked.isEmpty() ? null : marked;
                            tile.player = player.isEmpty() ? null : player;
                            found.put(key, tile);
                        }
                    }
                }
            }
            return found;
        }
    }

    /** Whether a column stack has been read by this writer's bundle. */
    public boolean stackScanned(int worldId, int tx, int tz) throws SQLException {
        synchronized (store) {
            try (PreparedStatement select = connection.prepareStatement(
                    "SELECT 1 FROM scan_column WHERE world_id = ? AND tx = ? AND tz = ? AND bundle_id = ?")) {
                select.setInt(1, worldId);
                select.setInt(2, tx);
                select.setInt(3, tz);
                select.setInt(4, bundleId);
                try (ResultSet rows = select.executeQuery()) {
                    return rows.next();
                }
            }
        }
    }

    public int dirtyCount(int worldId) throws SQLException {
        synchronized (store) {
            try (PreparedStatement select = connection.prepareStatement(
                    "SELECT COUNT(*) FROM dirty_column WHERE world_id = ?")) {
                select.setInt(1, worldId);
                try (ResultSet rows = select.executeQuery()) {
                    return rows.next() ? rows.getInt(1) : 0;
                }
            }
        }
    }

    /** Whether a region has been read by this writer's bundle: one of its stacks is in the index for it. */
    public boolean regionScanned(int worldId, int rx, int rz) throws SQLException {
        synchronized (store) {
            try (PreparedStatement select = connection.prepareStatement(
                    "SELECT 1 FROM scan_column WHERE world_id = ? AND bundle_id = ? AND tx BETWEEN ? AND ?"
                            + " AND tz BETWEEN ? AND ? LIMIT 1")) {
                select.setInt(1, worldId);
                select.setInt(2, bundleId);
                select.setInt(3, rx * 8);
                select.setInt(4, rx * 8 + 7);
                select.setInt(5, rz * 8);
                select.setInt(6, rz * 8 + 7);
                try (ResultSet rows = select.executeQuery()) {
                    return rows.next();
                }
            }
        }
    }

    /** Rebuilds every object of a world from its tiles. */
    public Grouping.Result regroupAll(int worldId, long now) throws SQLException {
        return transaction(() -> Grouping.regroup(connection, worldId, null, now, minObjectVoxels));
    }
}
