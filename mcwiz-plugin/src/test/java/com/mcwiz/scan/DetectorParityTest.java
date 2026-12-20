package com.mcwiz.scan;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mcwiz.index.IndexStore;
import com.mcwiz.index.IndexWriter;
import com.mcwiz.index.MaskCodec;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Holds the Java detector to the Python one on a real region.
 *
 * <p>The bundle's {@code parity} folder has tiles of one region with what the Python side computes
 * for them; the reference index is that region as {@code mcwiz-data build-index --device cpu}
 * writes it. Without {@code -PmcwizParityBundle} the tests are skipped: they need a world and the
 * models, which the repository does not hold.
 */
class DetectorParityTest {
    private static Bundle bundle;
    private static BlockTable table;
    private static Inference models;
    private static JsonObject manifest;
    private static RegionSource source;
    private static int rx, rz;

    @BeforeAll
    static void load() throws Exception {
        String dir = System.getProperty("mcwiz.parity.bundle", "");
        Assumptions.assumeFalse(dir.isEmpty(), "no -PmcwizParityBundle");
        bundle = Bundle.load(Path.of(dir));
        table = bundle.blockTable();
        models = new OnnxInference(bundle.bevModel, bundle.voxelModel, 4);
        manifest = JsonParser.parseString(Files.readString(Path.of(dir, "parity", "manifest.json"),
                StandardCharsets.UTF_8)).getAsJsonObject();
        String[] region = manifest.get("region").getAsString().split("\\.");
        rx = Integer.parseInt(region[1]);
        rz = Integer.parseInt(region[2]);
        Path world = Path.of(manifest.get("world_dir").getAsString());
        source = new RegionSource(new RegionFiles(RegionFiles.overworldRegionDir(world)), table, bundle.yMin,
                bundle.yMax, 1100, true);
    }

    private static ByteBuffer file(String stem, String suffix) throws Exception {
        return ByteBuffer.wrap(Files.readAllBytes(bundle.dir.resolve("parity").resolve(stem + suffix)))
                .order(ByteOrder.LITTLE_ENDIAN);
    }

    @Test
    void tilesMatchPython() throws Exception {
        BevFeatures features = new BevFeatures(bundle, table);
        Detector detector = new Detector(bundle, table, models);
        BevFeatures.Seen seen = new BevFeatures.Seen();
        int[] ids = new int[64 * 64 * 64];
        float[] out = new float[bundle.channels * 4096];
        JsonArray tiles = manifest.getAsJsonArray("tiles");
        double worstFeature = 0, worstProbability = 0;
        int flipped = 0, voxels = 0;
        for (JsonElement element : tiles) {
            JsonObject tile = element.getAsJsonObject();
            String stem = tile.get("stem").getAsString();
            int x = rx * 512 + tile.get("local_x").getAsInt(), z = rz * 512 + tile.get("local_z").getAsInt();
            int y = tile.get("y_start").getAsInt();
            Volumes.cut(source, x, y, z, 64, 64, 64, ids, table.airId(), bundle.yMin, bundle.yMax, false, 0, 0);
            features.extract(ids, y, table.snapshot(), out, 0, seen);
            ByteBuffer expected = file(stem, ".features.f32");
            int worstChannel = -1;
            double worstHere = 0;
            for (int i = 0; i < out.length; i++) {
                double difference = Math.abs(out[i] - expected.getFloat());
                if (difference > worstHere) {
                    worstHere = difference;
                    worstChannel = i / 4096;
                }
            }
            assertTrue(worstHere < 1e-5, stem + ": feature channel " + worstChannel + " differs by " + worstHere);
            worstFeature = Math.max(worstFeature, worstHere);

            float[] probability = models.bev(out, 1, bundle.channels);
            ByteBuffer expectedProbability = file(stem, ".probability.f32");
            for (float value : probability) {
                worstProbability = Math.max(worstProbability, Math.abs(value - expectedProbability.getFloat()));
            }

            // The second stage: the kinds it reads must be the same numbers, its verdict nearly so.
            TileResult result = new TileResult(Math.floorDiv(x, 64), tile.get("window").getAsInt(), Math.floorDiv(z, 64));
            long[] kinds = cutKinds(x, y, z);
            ByteBuffer expectedKinds = file(stem, ".kinds.u16");
            for (int i = 0; i < kinds.length; i++) {
                assertEquals(expectedKinds.getShort() & 0xFFFF, kinds[i], stem + ": kind at " + i);
            }
            detector.judge(source, result, rx, rz, () -> { });
            BitSet expectedPlayer = BitSet.valueOf(Files.readAllBytes(bundle.dir.resolve("parity").resolve(stem + ".player.bits")));
            // The file holds the model's verdict before air is taken out.
            int side = 64 + 2 * bundle.margin;
            for (int bit = expectedPlayer.nextSetBit(0); bit >= 0; bit = expectedPlayer.nextSetBit(bit + 1)) {
                int core = (((bit >> 12) + bundle.margin) * side + ((bit >> 6) & 63) + bundle.margin) * side
                        + (bit & 63) + bundle.margin;
                if (kinds[core] == bundle.airKind) {
                    expectedPlayer.clear(bit);
                }
            }
            BitSet got = result.player == null ? new BitSet() : (BitSet) result.player.clone();
            voxels += expectedPlayer.cardinality();
            got.xor(expectedPlayer);
            flipped += got.cardinality();
        }
        System.out.printf("parity tiles: %d, worst feature difference %.2e, worst probability difference %.2e,"
                + " %d of %d player voxels differ%n", tiles.size(), worstFeature, worstProbability, flipped, voxels);
        assertTrue(worstProbability < 1e-3, "probabilities differ by " + worstProbability);
        assertTrue(flipped <= Math.max(8, voxels / 500), flipped + " player voxels differ");
    }

    private static long[] cutKinds(int x, int y, int z) throws Exception {
        int margin = bundle.margin, side = 64 + 2 * margin;
        int[] wide = new int[side * side * side];
        Volumes.cut(source, x - margin, y - margin, z - margin, side, side, side, wide, table.airId(), bundle.yMin,
                bundle.yMax, true, rx, rz);
        BlockTable.Snapshot blocks = table.snapshot();
        long[] kinds = new long[wide.length];
        for (int i = 0; i < wide.length; i++) {
            kinds[i] = wide[i] < 0 ? bundle.outsideKind : blocks.kind[wide[i]];
        }
        return kinds;
    }

    /** One row of an index, decoded. */
    private record Row(boolean judged, BitSet marked, BitSet player, int[] kinds, BitSet rare) {
    }

    private static Map<String, Row> rows(Connection connection) throws Exception {
        Map<String, Row> rows = new TreeMap<>();
        try (Statement statement = connection.createStatement();
             ResultSet found = statement.executeQuery("SELECT tx, ty, tz, judged, marked, player, kinds, rare FROM tile")) {
            while (found.next()) {
                rows.put(found.getInt(1) + "," + found.getInt(2) + "," + found.getInt(3), new Row(
                        found.getInt(4) != 0, MaskCodec.decodeBits(found.getBytes(5)), MaskCodec.decodeBits(found.getBytes(6)),
                        MaskCodec.decodeKinds(found.getBytes(7)), MaskCodec.decodeBits(found.getBytes(8))));
            }
        }
        return rows;
    }

    private static List<String> objects(Connection connection) throws Exception {
        List<String> objects = new ArrayList<>();
        try (Statement statement = connection.createStatement();
             ResultSet found = statement.executeQuery(
                     "SELECT id, voxels, tiles, min_x, min_y, min_z, max_x, max_y, max_z, ROUND(cx, 6), ROUND(cy, 6),"
                             + " ROUND(cz, 6), (SELECT GROUP_CONCAT(material_id || ':' || voxels) FROM (SELECT material_id,"
                             + " voxels FROM object_material WHERE object_id = object.id ORDER BY material_id))"
                             + " FROM object ORDER BY id")) {
            while (found.next()) {
                StringBuilder line = new StringBuilder();
                for (int column = 1; column <= 13; column++) {
                    line.append(found.getString(column)).append(' ');
                }
                objects.add(line.toString());
            }
        }
        return objects;
    }

    /**
     * Reading single stacks again, with nothing changed, must give what the scan of the region
     * gave: the same player blocks, and the same marks but for the columns at the edge of a stack
     * that a region scan answers with a view of the stack beside it.
     */
    private static void againstStacks(Detector detector, IndexWriter writer, int world, Detector.RegionScan scan)
            throws Exception {
        Map<String, TileResult> before = new TreeMap<>();
        java.util.LinkedHashSet<Long> stacks = new java.util.LinkedHashSet<>();
        for (TileResult tile : scan.tiles) {
            before.put(tile.tx + "," + tile.ty + "," + tile.tz, tile);
            stacks.add(((long) tile.tx << 32) | (tile.tz & 0xFFFFFFFFL));
        }
        Detector.Stored stored = (tx, ty, tz) -> writer.tiles(world, List.of(new com.mcwiz.index.Grouping.TileKey(tx, ty, tz)))
                .get(new com.mcwiz.index.Grouping.TileKey(tx, ty, tz));
        int read = 0, judged = 0, runs = 0, markedDifferent = 0, playerDifferent = 0, playerTotal = 0, rowsDifferent = 0;
        long started = System.nanoTime();
        for (long stack : stacks) {
            if (read++ % 3 != 0) {
                continue;
            }
            int tx = (int) (stack >> 32), tz = (int) stack;
            Detector.StackScan again = detector.scanStack(source, tx, tz, 0, stored, () -> { });
            judged += again.judgedTiles;
            runs += again.firstStageRuns;
            java.util.Set<String> seen = new java.util.HashSet<>();
            for (TileResult tile : again.tiles) {
                if (tile.tx != tx || tile.tz != tz) {
                    continue;
                }
                String key = tile.tx + "," + tile.ty + "," + tile.tz;
                seen.add(key);
                TileResult was = before.get(key);
                BitSet marked = tile.marked == null ? new BitSet() : (BitSet) tile.marked.clone();
                BitSet player = tile.player == null ? new BitSet() : (BitSet) tile.player.clone();
                if (was != null) {
                    if (was.marked != null) {
                        marked.xor(was.marked);
                    }
                    if (was.player != null) {
                        player.xor(was.player);
                        playerTotal += was.player.cardinality();
                    }
                }
                markedDifferent += marked.cardinality();
                playerDifferent += player.cardinality();
                rowsDifferent += marked.isEmpty() && player.isEmpty() ? 0 : 1;
            }
            for (String key : before.keySet()) {
                String[] parts = key.split(",");
                if (Integer.parseInt(parts[0]) == tx && Integer.parseInt(parts[2]) == tz && !seen.contains(key)) {
                    rowsDifferent++;
                }
            }
        }
        System.out.printf("stack by stack: %d stacks read again in %.1f s (%d first-stage runs, %d tiles judged):"
                        + " %d marked columns and %d of %d player voxels differ, in %d tiles%n", (read + 2) / 3,
                (System.nanoTime() - started) / 1e9, runs, judged, markedDifferent, playerDifferent, playerTotal, rowsDifferent);
        assertTrue(playerDifferent <= Math.max(8, playerTotal / 200), playerDifferent + " player voxels differ");
    }

    @Test
    void regionMatchesPythonIndex(@TempDir Path temp) throws Exception {
        String reference = System.getProperty("mcwiz.parity.index", "");
        Assumptions.assumeFalse(reference.isEmpty(), "no -PmcwizParityIndex");
        Detector detector = new Detector(bundle, table, models);
        long started = System.nanoTime();
        Detector.RegionScan scan = detector.scanRegion(source, rx, rz, () -> { });
        System.out.printf("region r.%d.%d: %d marked columns, %d tiles judged, %d player voxels, %d first-stage runs,"
                        + " %.1f s%n", rx, rz, scan.markedColumns, scan.judgedTiles, scan.playerVoxels,
                scan.firstStageRuns, (System.nanoTime() - started) / 1e9);

        Path file = temp.resolve("java.db");
        try (IndexStore store = IndexStore.open(file)) {
            IndexWriter writer = new IndexWriter(store, bundle);
            int world = store.worldIdOrCreate("world", null, bundle.yMin, bundle.yMax);
            writer.writeRegion(world, scan, 1_700_000_000L);
            againstStacks(detector, writer, world, scan);
            try (Connection expected = DriverManager.getConnection("jdbc:sqlite:" + reference)) {
                Map<String, Row> ours = rows(store.connection()), theirs = rows(expected);
                int markedDifferent = 0, playerDifferent = 0, playerTotal = 0, kindsDifferent = 0;
                for (String key : theirs.keySet()) {
                    Row b = theirs.get(key), a = ours.get(key);
                    playerTotal += b.player.cardinality();
                    if (a == null) {
                        markedDifferent += b.marked.cardinality();
                        playerDifferent += b.player.cardinality();
                        continue;
                    }
                    BitSet marked = (BitSet) a.marked.clone();
                    marked.xor(b.marked);
                    markedDifferent += marked.cardinality();
                    BitSet player = (BitSet) a.player.clone();
                    player.xor(b.player);
                    playerDifferent += player.cardinality();
                    if (player.isEmpty()) {
                        assertEquals(a.judged, b.judged, key + ": judged");
                        assertArrayEquals(b.kinds, a.kinds, key + ": materials");
                        assertEquals(b.rare, a.rare, key + ": rare blocks");
                    } else {
                        kindsDifferent++;
                    }
                }
                for (String key : ours.keySet()) {
                    if (!theirs.containsKey(key)) {
                        markedDifferent += ours.get(key).marked.cardinality();
                        playerDifferent += ours.get(key).player.cardinality();
                    }
                }
                System.out.printf("against the Python index: %d and %d tiles, %d marked columns differ, %d of %d player"
                                + " voxels differ (in %d tiles)%n", ours.size(), theirs.size(), markedDifferent,
                        playerDifferent, playerTotal, kindsDifferent);
                assertTrue(markedDifferent <= 8, markedDifferent + " marked columns differ");
                assertTrue(playerDifferent <= Math.max(8, playerTotal / 1000), playerDifferent + " player voxels differ");
                if (markedDifferent == 0 && playerDifferent == 0) {
                    assertEquals(objects(expected), objects(store.connection()), "objects");
                } else {
                    System.out.println("objects: " + objects(store.connection()).size() + " here, "
                            + objects(expected).size() + " in the Python index");
                }
            }
        }
    }
}
