package com.mcwiz.index;

import com.mcwiz.query.LookupParser;
import com.mcwiz.query.LookupQuery;
import com.mcwiz.query.LookupSql;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.sql.PreparedStatement;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Lookups against a small index: four builds in one world and one in another. */
class IndexStoreTest {
    private static final long NOW = 1_000_000;
    @TempDir
    Path folder;
    private IndexStore store;
    private int world;
    private int nether;

    @BeforeEach
    void fill() throws Exception {
        store = IndexStore.open(folder.resolve("index.db"));
        world = store.worldIdOrCreate("world", null, -64, 320);
        nether = store.worldIdOrCreate("other", null, -64, 320);
        try (Statement statement = store.connection().createStatement()) {
            statement.executeUpdate("INSERT INTO material (id, name) VALUES (1, 'stone_bricks'), (2, 'wood_planks'),"
                    + " (3, 'hopper'), (4, 'glass')");
        }
        // id, world, voxels, box, centre height, updated at
        object(1, world, 5000, 0, 60, 0, 40, 90, 40, 75, NOW - 86400 * 30);    // a house at spawn
        object(2, world, 800, 300, -40, 0, 320, -20, 20, -30, NOW - 3600);       // a base underground
        object(3, world, 40, 1000, 64, 1000, 1004, 70, 1004, 67, NOW - 86400);   // a lamp post far away
        object(4, world, 6, 10, 64, 100, 11, 66, 101, 65, NOW - 60);             // a trace
        object(5, nether, 2000, 0, 60, 0, 20, 80, 20, 70, NOW - 100);
        material(1, 1, 3000);
        material(1, 2, 1500);
        material(1, 4, 500);
        material(2, 1, 500);
        material(2, 3, 300);
        material(3, 2, 40);
        try (Statement statement = store.connection().createStatement()) {
            statement.executeUpdate("INSERT INTO object_author (object_id, user, blocks, first_at, last_at) VALUES"
                    + " (1, 'Steve', 4000, 1, 2), (1, 'Alex', 1000, 1, 2), (2, 'Alex', 800, 1, 2)");
        }
    }

    @AfterEach
    void close() throws Exception {
        store.close();
    }

    private void object(long id, int worldId, int voxels, int minX, int minY, int minZ, int maxX, int maxY, int maxZ,
                        double cy, long updatedAt) throws Exception {
        try (PreparedStatement statement = store.connection().prepareStatement(
                "INSERT INTO object (id, world_id, voxels, tiles, min_x, min_y, min_z, max_x, max_y, max_z, cx, cy, cz,"
                        + " first_seen, updated_at) VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")) {
            Object[] values = {id, worldId, voxels, minX, minY, minZ, maxX, maxY, maxZ,
                    (minX + maxX) / 2.0, cy, (minZ + maxZ) / 2.0, updatedAt - 1000, updatedAt};
            for (int i = 0; i < values.length; i++) {
                statement.setObject(i + 1, values[i]);
            }
            statement.executeUpdate();
        }
    }

    private void material(long objectId, int materialId, int voxels) throws Exception {
        try (Statement statement = store.connection().createStatement()) {
            statement.executeUpdate("INSERT INTO object_material (object_id, material_id, voxels) VALUES ("
                    + objectId + ", " + materialId + ", " + voxels + ")");
        }
    }

    private LookupSql.Scope at(Double x, Double z) {
        LookupSql.Scope scope = new LookupSql.Scope();
        scope.worldId = world;
        scope.x = x;
        scope.z = z;
        scope.now = NOW;
        scope.defaultMinBlocks = 32;
        return scope;
    }

    private List<Long> ids(String line, LookupSql.Scope scope) throws Exception {
        LookupQuery query = LookupParser.parse(line.isEmpty() ? new String[0] : line.split(" "));
        LookupSql sql = LookupSql.build(query, scope);
        List<Long> ids = new ArrayList<>();
        for (IndexObject object : store.lookup(sql, 50, 0)) {
            ids.add(object.id());
        }
        assertEquals(ids.size(), store.countObjects(sql));
        return ids;
    }

    @Test
    void aNewIndexIsStampedWithItsFormat() throws Exception {
        assertEquals(IndexStore.FORMAT, store.meta("format"));
        assertEquals(world, store.worldId("world"));
        assertNull(store.worldId("nowhere"));
    }

    @Test
    void aPlayerGetsTheNearestFirstAndSmallThingsLeftOut() throws Exception {
        assertEquals(List.of(1L, 2L, 3L), ids("", at(10.0, 10.0)));
        assertEquals(List.of(2L, 1L, 3L), ids("", at(310.0, 10.0)));
    }

    @Test
    void theConsoleGetsTheLargestFirst() throws Exception {
        assertEquals(List.of(1L, 2L, 3L), ids("", at(null, null)));
    }

    @Test
    void allIncludesTraces() throws Exception {
        assertEquals(List.of(1L, 4L, 2L, 3L), ids("#all", at(10.0, 10.0)));
        assertEquals(List.of(4L), ids("max:10", at(10.0, 10.0)));
    }

    @Test
    void radiusIsMeasuredToTheNearestPointOfTheBuild() throws Exception {
        // 50 blocks east of the house's wall, 259 from the base.
        assertEquals(List.of(1L), ids("r:60", at(91.0, 20.0)));
        assertEquals(List.of(1L, 2L), ids("r:260", at(41.0, 0.0)));
        assertEquals(List.of(), ids("r:10", at(500.0, 500.0)));
        // Standing inside a build, it is at distance 0 whatever its size.
        assertEquals(List.of(1L), ids("r:1", at(20.0, 20.0)));
    }

    @Test
    void sizeHeightAndTime() throws Exception {
        assertEquals(List.of(1L), ids("min:1000", at(null, null)));
        assertEquals(List.of(2L, 3L), ids("max:1000", at(null, null)));
        assertEquals(List.of(2L), ids("y:<0", at(null, null)));
        assertEquals(List.of(1L, 3L), ids("y:60..80", at(null, null)));
        assertEquals(List.of(2L), ids("t:2h", at(null, null)));
        assertEquals(List.of(2L, 3L), ids("t:2d", at(null, null)));
    }

    @Test
    void blocksAreMatchedThroughTheMaterialTable() throws Exception {
        LookupSql.Scope scope = at(null, null);
        scope.include = Set.of(3);
        assertEquals(List.of(2L), ids("b:hopper", scope));
        scope.include = Set.of(1, 2);
        assertEquals(List.of(1L, 2L, 3L), ids("b:stone_bricks,wood_planks", scope));
        scope.include = Set.of();
        assertEquals(List.of(), ids("b:nothing_here", scope));
        scope.include = null;
        scope.exclude = Set.of(2);
        assertEquals(List.of(2L), ids("e:wood_planks", scope));
    }

    @Test
    void buildersAreMatchedWhateverTheCase() throws Exception {
        assertEquals(List.of(1L), ids("u:steve", at(null, null)));
        assertEquals(List.of(1L, 2L), ids("u:ALEX", at(null, null)));
        assertEquals(List.of(), ids("u:herobrine", at(null, null)));
        assertTrue(store.hasAuthors());
        assertEquals("Steve", store.authors(1, 5).get(0).user());
    }

    @Test
    void sorting() throws Exception {
        assertEquals(List.of(2L, 3L, 1L), ids("sort:new", at(null, null)));
        assertEquals(List.of(1L, 3L, 2L), ids("sort:old", at(null, null)));
        assertEquals(List.of(1L, 3L, 2L), ids("sort:new:asc", at(null, null)));
        assertEquals(List.of(2L, 3L, 1L), ids("sort:old:desc", at(null, null)));
        assertEquals(List.of(1L, 2L, 3L), ids("sort:id", at(10.0, 10.0)));
        assertEquals(List.of(3L, 2L, 1L), ids("sort:id:desc", at(10.0, 10.0)));
        assertEquals(List.of(1L, 2L, 3L), ids("sort:size", at(900.0, 900.0)));
        assertEquals(List.of(1L, 2L, 3L), ids("sort:size:desc", at(900.0, 900.0)));
        assertEquals(List.of(3L, 2L, 1L), ids("sort:size:asc", at(900.0, 900.0)));
        assertEquals(List.of(3L, 2L, 1L), ids("sort:small", at(900.0, 900.0)));
        assertEquals(List.of(3L, 2L, 1L), ids("sort:dist", at(900.0, 900.0)));
        assertEquals(List.of(1L, 2L, 3L), ids("sort:dist:desc", at(900.0, 900.0)));
        assertEquals(List.of(1L, 2L, 3L), ids("sort:far", at(900.0, 900.0)));
    }

    @Test
    void globalLooksIntoEveryWorldAndHasNoDistances() throws Exception {
        assertEquals(List.of(1L, 5L, 2L, 3L), ids("r:#global", at(10.0, 10.0)));
        assertThrows(IllegalArgumentException.class, () -> ids("r:#global sort:dist", at(10.0, 10.0)));
    }

    @Test
    void whatCannotBeAnsweredFromTheConsoleSaysSo() {
        assertThrows(IllegalArgumentException.class, () -> ids("r:50", at(null, null)));
        assertThrows(IllegalArgumentException.class, () -> ids("sort:dist", at(null, null)));
        LookupSql.Scope nowhere = at(null, null);
        nowhere.worldId = null;
        assertThrows(IllegalArgumentException.class, () -> ids("", nowhere));
    }

    @Test
    void materialsOfAnObjectComeMostFrequentFirst() throws Exception {
        List<IndexStore.MaterialShare> shares = store.materials(1, 2);

        assertEquals(List.of("stone_bricks", "wood_planks"), List.of(shares.get(0).material(), shares.get(1).material()));
        assertEquals(3000, shares.get(0).voxels());
    }

    @Test
    void aBlockIsFoundInTheObjectWhoseMaskHoldsIt() throws Exception {
        // Tile (0, 2, 0) starts at y = -64 + 2 * 64 = 64. The voxel (3, 70, 5) is bit (3, 6, 5) of it.
        BitSet part = new BitSet();
        part.set(MaskCodec.voxelBit(3, 6, 5));
        BitSet player = (BitSet) part.clone();
        player.set(MaskCodec.voxelBit(9, 9, 9));
        try (PreparedStatement statement = store.connection().prepareStatement(
                "INSERT INTO object_part (object_id, world_id, tx, ty, tz, voxels, mask) VALUES (1, ?, 0, 2, 0, 1, ?)")) {
            statement.setInt(1, world);
            statement.setBytes(2, MaskCodec.encodeBits(part, MaskCodec.TILE_VOXELS));
            statement.executeUpdate();
        }
        try (PreparedStatement statement = store.connection().prepareStatement(
                "INSERT INTO tile (world_id, tx, ty, tz, judged, player_voxels, player) VALUES (?, 0, 2, 0, 1, 2, ?)")) {
            statement.setInt(1, world);
            statement.setBytes(2, MaskCodec.encodeBits(player, MaskCodec.TILE_VOXELS));
            statement.executeUpdate();
        }
        try (Statement statement = store.connection().createStatement()) {
            statement.executeUpdate("INSERT INTO scan_column (world_id, tx, tz, scanned_at, bundle_id) VALUES ("
                    + world + ", 0, 0, 777, 1)");
        }

        IndexStore.VoxelInfo inObject = store.voxelAt(world, 3, 70, 5);
        IndexStore.VoxelInfo loose = store.voxelAt(world, 9, 73, 9);
        IndexStore.VoxelInfo empty = store.voxelAt(world, 3, 71, 5);
        IndexStore.VoxelInfo unscanned = store.voxelAt(world, -200, 70, 5);

        assertEquals(1L, inObject.objectId());
        assertNull(loose.objectId());
        assertTrue(loose.player());
        assertFalse(empty.player());
        assertEquals(777, empty.scannedAt());
        assertEquals(0, unscanned.scannedAt());
        assertEquals(1, store.parts(1).size());
        assertTrue(store.parts(1).get(0).mask().get(MaskCodec.voxelBit(3, 6, 5)));
    }

    @Test
    void statsCountPerWorld() throws Exception {
        List<IndexStore.WorldStats> worlds = store.worlds();

        assertEquals(2, worlds.size());
        assertEquals(4, worlds.get(0).objects());
        assertEquals(5846, worlds.get(0).objectVoxels());
        assertEquals(1, worlds.get(1).objects());
    }

    /** Writes a part with the given voxels (bit indices) and returns its blob as stored. */
    private byte[] part(long objectId, int worldId, int tx, int ty, int tz, int... bits) throws Exception {
        BitSet mask = new BitSet();
        for (int bit : bits) {
            mask.set(bit);
        }
        byte[] blob = MaskCodec.encodeBits(mask, MaskCodec.TILE_VOXELS);
        try (PreparedStatement statement = store.connection().prepareStatement(
                "INSERT INTO object_part (object_id, world_id, tx, ty, tz, voxels, mask) VALUES (?, ?, ?, ?, ?, ?, ?)")) {
            statement.setLong(1, objectId);
            statement.setInt(2, worldId);
            statement.setInt(3, tx);
            statement.setInt(4, ty);
            statement.setInt(5, tz);
            statement.setInt(6, bits.length);
            statement.setBytes(7, blob);
            statement.executeUpdate();
        }
        return blob;
    }

    private void overlayParts() throws Exception {
        part(1, world, 0, 2, 0, 1, 2, 3);       // the house, over two tiles
        part(1, world, 1, 2, 0, 4);
        part(2, world, 4, 0, 0, 5, 6);          // the base
        part(3, world, 15, 2, 15, 7);           // the lamp post, far away
        part(4, world, 0, 2, 1, 8);             // the trace of 6 blocks
        part(5, nether, 0, 2, 0, 9);            // another world
    }

    @Test
    void theOverlayReadsThePartsOfARectangleOfTiles() throws Exception {
        overlayParts();

        List<IndexStore.AreaPart> parts = new ArrayList<>(store.partsInArea(world, -1, 4, -1, 1, 32));
        parts.sort(java.util.Comparator.comparingLong(IndexStore.AreaPart::objectId)
                .thenComparingInt(IndexStore.AreaPart::tx));

        assertEquals(List.of(
                new IndexStore.AreaPart(1, 0, 2, 0, 3, 5000, NOW - 86400 * 30),
                new IndexStore.AreaPart(1, 1, 2, 0, 1, 5000, NOW - 86400 * 30),
                new IndexStore.AreaPart(2, 4, 0, 0, 2, 800, NOW - 3600)), parts);
        assertEquals(4, store.partsInArea(world, -1, 4, -1, 1, 1).size());
        assertEquals(List.of(), store.partsInArea(world, 5, 14, -1, 14, 1));
        assertEquals(1, store.partsInArea(world, 15, 15, 15, 15, 1).size());
    }

    @Test
    void theFingerprintOfAnAreaChangesWithWhatIsInIt() throws Exception {
        overlayParts();
        IndexStore.AreaFingerprint before = store.areaFingerprint(world, -1, 4, -1, 1, 1);

        assertEquals(4, before.parts());
        assertEquals(before, store.areaFingerprint(world, -1, 4, -1, 1, 1));
        assertEquals(0, store.areaFingerprint(world, 100, 101, 100, 101, 1).parts());

        // A part far away, an object in another world: the area is as it was.
        part(3, world, 15, 3, 15, 1);
        part(5, nether, 1, 2, 0, 1);
        assertEquals(before, store.areaFingerprint(world, -1, 4, -1, 1, 1));

        // An object of the area regrouped in the same second, with a part more.
        part(2, world, 4, 1, 0, 1);
        IndexStore.AreaFingerprint grown = store.areaFingerprint(world, -1, 4, -1, 1, 1);
        assertNotEquals(before, grown);

        // An object of the area changed.
        try (Statement statement = store.connection().createStatement()) {
            statement.executeUpdate("UPDATE object SET updated_at = updated_at + 1 WHERE id = 1");
        }
        assertNotEquals(grown, store.areaFingerprint(world, -1, 4, -1, 1, 1));
    }

    @Test
    void aStoredMaskIsReturnedAsItLiesWithItsObjectsRevision() throws Exception {
        byte[] blob = part(2, world, 4, 0, 0, MaskCodec.voxelBit(1, 2, 3), MaskCodec.voxelBit(60, 61, 62));

        IndexStore.StoredMask stored = store.storedMask(2, 4, 0, 0);

        assertArrayEquals(blob, stored.mask());
        assertEquals(NOW - 3600, stored.updatedAt());
        assertNull(store.storedMask(2, 4, 1, 0));
        assertNull(store.storedMask(99, 4, 0, 0));
    }

    @Test
    void theAreaQueriesGoThroughTheIndexByTileAndTheObjectsById() throws Exception {
        for (String sql : List.of(IndexStore.AREA_PARTS_SQL, IndexStore.AREA_FINGERPRINT_SQL)) {
            List<String> plan = new ArrayList<>();
            try (PreparedStatement statement = store.connection().prepareStatement("EXPLAIN QUERY PLAN " + sql)) {
                Object[] values = {world, -4, 4, -4, 4, 4};
                for (int i = 0; i < values.length; i++) {
                    statement.setObject(i + 1, values[i]);
                }
                try (java.sql.ResultSet rows = statement.executeQuery()) {
                    while (rows.next()) {
                        plan.add(rows.getString(4));
                    }
                }
            }
            // One range of the index by tile (the world, then tx), and each part's object by its id.
            assertEquals(2, plan.size(), plan.toString());
            assertTrue(plan.get(0).startsWith("SEARCH p USING") && plan.get(0).contains("object_part_by_tile")
                    && plan.get(0).contains("world_id=?") && plan.get(0).contains("tx>?"), plan.toString());
            assertTrue(plan.get(1).startsWith("SEARCH o USING INTEGER PRIMARY KEY"), plan.toString());
        }
    }

    @Test
    void anIndexOfAnotherFormatIsRefused() throws Exception {
        Path other = folder.resolve("other.db");
        try (IndexStore first = IndexStore.open(other)) {
            first.setMeta("format", "mcwiz_index_v0");
        }

        assertThrows(java.sql.SQLException.class, () -> IndexStore.open(other));
    }
}
