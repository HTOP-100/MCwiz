package com.mcwiz.overlay;

import com.mcwiz.index.IndexStore;
import com.mcwiz.index.MaskCodec;

import java.nio.file.Path;
import java.sql.PreparedStatement;
import java.util.BitSet;

/** A small index for the overlay tests: objects and their parts, written straight into the tables. */
final class TestIndex implements AutoCloseable {
    final IndexStore store;

    TestIndex(Path folder) throws Exception {
        store = IndexStore.open(folder.resolve("index.db"));
    }

    int world(String name, int yMin) throws Exception {
        return store.worldIdOrCreate(name, null, yMin, yMin + 384);
    }

    void object(long id, int worldId, int voxels, long updatedAt) throws Exception {
        try (PreparedStatement statement = store.connection().prepareStatement(
                "INSERT INTO object (id, world_id, voxels, tiles, min_x, min_y, min_z, max_x, max_y, max_z, cx, cy, cz,"
                        + " first_seen, updated_at) VALUES (?, ?, ?, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, ?, ?)")) {
            statement.setLong(1, id);
            statement.setInt(2, worldId);
            statement.setInt(3, voxels);
            statement.setLong(4, updatedAt);
            statement.setLong(5, updatedAt);
            statement.executeUpdate();
        }
    }

    void touch(long id, long updatedAt) throws Exception {
        try (PreparedStatement statement = store.connection().prepareStatement(
                "UPDATE object SET updated_at = ? WHERE id = ?")) {
            statement.setLong(1, updatedAt);
            statement.setLong(2, id);
            statement.executeUpdate();
        }
    }

    /** A part with the given voxels set (bit indices); returns the blob as stored. */
    byte[] part(long objectId, int worldId, int tx, int ty, int tz, int... bits) throws Exception {
        BitSet mask = new BitSet();
        for (int bit : bits) {
            mask.set(bit);
        }
        byte[] blob = MaskCodec.encodeBits(mask, MaskCodec.TILE_VOXELS);
        rawPart(objectId, worldId, tx, ty, tz, Math.max(bits.length, 1), blob);
        return blob;
    }

    void rawPart(long objectId, int worldId, int tx, int ty, int tz, int voxels, byte[] blob) throws Exception {
        try (PreparedStatement statement = store.connection().prepareStatement(
                "INSERT INTO object_part (object_id, world_id, tx, ty, tz, voxels, mask) VALUES (?, ?, ?, ?, ?, ?, ?)")) {
            statement.setLong(1, objectId);
            statement.setInt(2, worldId);
            statement.setInt(3, tx);
            statement.setInt(4, ty);
            statement.setInt(5, tz);
            statement.setInt(6, voxels);
            statement.setBytes(7, blob);
            statement.executeUpdate();
        }
    }

    @Override
    public void close() throws Exception {
        store.close();
    }
}
