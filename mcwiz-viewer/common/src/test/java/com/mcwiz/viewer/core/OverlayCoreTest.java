package com.mcwiz.viewer.core;

import org.junit.jupiter.api.Test;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Base64;
import java.util.BitSet;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.DeflaterOutputStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OverlayCoreTest {
    private static final OverlayProtocol.PartKey KEY = new OverlayProtocol.PartKey(41L, -3, 2, 7, 1_700_000_000L);

    /** Records what the client sends and lets the test decide whether the server listens. */
    private static final class Wire implements OverlayClient.Transport {
        private final List<byte[]> sent = new ArrayList<>();
        private boolean listening = true;

        @Override
        public boolean canSend() {
            return listening;
        }

        @Override
        public void send(byte[] message) {
            sent.add(message);
        }

        private byte[] last() {
            return sent.get(sent.size() - 1);
        }
    }

    @Test
    void messagesSurviveTheTrip() throws Exception {
        assertEquals(160, OverlayProtocol.readHelloRadius(OverlayProtocol.hello(160)));
        assertEquals(List.of(KEY), OverlayProtocol.readRequest(OverlayProtocol.request(List.of(KEY))));
        OverlayProtocol.Welcome welcome = new OverlayProtocol.Welcome(1, -64, 256, "bev@0.2+voxel_v6");
        assertEquals(welcome, OverlayProtocol.readWelcome(OverlayProtocol.welcome(welcome)));
        assertArrayEquals(new int[]{9, 2}, OverlayProtocol.readIndexBegin(OverlayProtocol.indexBegin(9, 2)));
        List<OverlayProtocol.IndexRow> rows = List.of(new OverlayProtocol.IndexRow(KEY, 12, 3456));
        assertEquals(rows, OverlayProtocol.readIndexRows(OverlayProtocol.indexRows(9, rows)));
        assertEquals(9, OverlayProtocol.readIndexSequence(OverlayProtocol.indexEnd(9)));
        OverlayProtocol.PartPiece piece = OverlayProtocol.readPart(OverlayProtocol.part(
                new OverlayProtocol.PartPiece(KEY, true, 5, 2, new byte[]{7, 8, 9})));
        assertEquals(KEY, piece.key());
        assertEquals(5, piece.totalBytes());
        assertEquals(2, piece.offset());
        assertArrayEquals(new byte[]{7, 8, 9}, piece.bytes());
        assertEquals(OverlayProtocol.BYE, OverlayProtocol.type(OverlayProtocol.bye()));
    }

    /** The mask of a part is read the way the index and the Python side write it. */
    @Test
    void aPartReadsTheIndexBitOrder() throws Exception {
        Path fixture = Path.of(System.getProperty("mcwiz.fixtures", "../../../data-pipeline/tests/fixtures"))
                .resolve("index_masks.json");
        String json = Files.readString(fixture, StandardCharsets.UTF_8);
        String tile = json.substring(json.indexOf("\"tile\""), json.indexOf("\"columns\""));
        Matcher blob = Pattern.compile("\"blob_base64\"\\s*:\\s*\"([^\"]+)\"").matcher(tile);
        assertTrue(blob.find());
        Set<List<Integer>> expected = new HashSet<>();
        String voxels = tile.substring(tile.indexOf("\"voxels\""), tile.indexOf("\"raw_sha256\""));
        Matcher triple = Pattern.compile("\\[\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,\\s*(\\d+)\\s*\\]").matcher(voxels);
        while (triple.find()) {
            expected.add(List.of(Integer.parseInt(triple.group(1)), Integer.parseInt(triple.group(2)),
                    Integer.parseInt(triple.group(3))));
        }
        assertFalse(expected.isEmpty());

        OverlayPart part = new OverlayPart(KEY, -64, 0, OverlayPart.inflate(Base64.getDecoder().decode(blob.group(1))));
        Set<List<Integer>> found = new HashSet<>();
        for (int x = 0; x < 64; x++) {
            for (int y = 0; y < 64; y++) {
                for (int z = 0; z < 64; z++) {
                    if (part.hasLocal(x, y, z)) found.add(List.of(x, y, z));
                }
            }
        }
        assertEquals(expected, found);
        assertEquals(-3 * 64, part.originX());
        assertEquals(-64 + 2 * 64, part.originY());
        assertEquals(7 * 64, part.originZ());
        assertTrue(part.hasWorld(-3 * 64 + 1, 64 + 2, 7 * 64 + 3));
        assertFalse(part.hasWorld(-3 * 64 + 3, 64 + 2, 7 * 64 + 3));
    }

    @Test
    void theClientGreetsAsksAndAssemblesAMaskSentInPieces() throws Exception {
        Wire wire = new Wire();
        OverlayClient client = new OverlayClient(wire);
        wire.listening = false;
        client.tick(0, 70, 0);
        assertTrue(wire.sent.isEmpty(), "nothing is sent to a server without the plugin");
        wire.listening = true;
        client.tick(0, 70, 0);
        assertEquals(OverlayProtocol.HELLO, OverlayProtocol.type(wire.last()));

        OverlayProtocol.PartKey near = new OverlayProtocol.PartKey(5L, 0, 2, 0, 3L);
        OverlayProtocol.PartKey far = new OverlayProtocol.PartKey(6L, 100, 2, 0, 3L);
        client.onMessage(OverlayProtocol.welcome(new OverlayProtocol.Welcome(1, -64, 256, "bundle")));
        client.onMessage(OverlayProtocol.indexBegin(1, 2));
        client.onMessage(OverlayProtocol.indexRows(1, List.of(
                new OverlayProtocol.IndexRow(near, 2, 2), new OverlayProtocol.IndexRow(far, 1, 1))));
        client.onMessage(OverlayProtocol.indexEnd(1));
        client.tick(0, 70, 0);
        assertEquals(List.of(near), OverlayProtocol.readRequest(wire.last()), "only the part within the radius");

        BitSet bits = new BitSet();
        bits.set(OverlayPart.bitIndex(1, 2, 3));
        bits.set(OverlayPart.bitIndex(63, 0, 5));
        byte[] deflated = deflate(bits.toByteArray());
        int half = deflated.length / 2;
        client.onMessage(OverlayProtocol.part(new OverlayProtocol.PartPiece(
                near, true, deflated.length, 0, java.util.Arrays.copyOfRange(deflated, 0, half))));
        assertEquals(0, client.loadedCount());
        client.onMessage(OverlayProtocol.part(new OverlayProtocol.PartPiece(
                near, true, deflated.length, half, java.util.Arrays.copyOfRange(deflated, half, deflated.length))));
        assertEquals(1, client.loadedCount());
        OverlayPart part = client.loadedParts().get(0);
        assertTrue(part.hasLocal(1, 2, 3));
        assertTrue(part.hasLocal(63, 0, 5));
        assertFalse(part.hasLocal(3, 2, 1));
        assertEquals(2, part.voxels());

        // Dropping the masks keeps what the server listed, so the part is asked for again.
        client.clear();
        assertEquals(0, client.loadedCount());
        int sentBefore = wire.sent.size();
        client.tick(0, 70, 0);
        assertEquals(sentBefore + 1, wire.sent.size());
        assertEquals(List.of(near), OverlayProtocol.readRequest(wire.last()));

        // A new snapshot without the part takes its mask away.
        client.onMessage(OverlayProtocol.indexBegin(2, 0));
        client.onMessage(OverlayProtocol.indexEnd(2));
        assertEquals(0, client.loadedCount());

        client.setEnabled(false);
        assertEquals(OverlayProtocol.BYE, OverlayProtocol.type(wire.last()));
    }

    @Test
    void theDemoShowsBarsOfThreeFiveAndSevenBlocksAlongTheAxes() {
        OverlayClient client = new OverlayClient(new Wire());
        client.startDemo(10.5, 70.0, -20.5);
        int ox = 10 + 4;
        int oy = 70 + 2;
        int oz = -21 + 4;
        int[] length = new int[3];
        for (OverlayPart part : client.loadedParts()) {
            if (part.objectId() != -2L) continue;
            for (int i = 0; i < 8; i++) {
                if (part.hasWorld(ox + i, oy, oz)) length[0]++;
                if (part.hasWorld(ox, oy + i, oz)) length[1]++;
                if (part.hasWorld(ox, oy, oz + i)) length[2]++;
            }
        }
        assertArrayEquals(new int[]{3, 5, 7}, length);
        assertTrue(client.loadedCount() > 2, "the sphere reaches over several tiles");
    }

    @Test
    void partsOfOneObjectShareAColourAndNeighboursDiffer() {
        PartColors colors = new PartColors();
        List<OverlayProtocol.IndexRow> rows = new ArrayList<>();
        for (long object = 1; object <= 6; object++) {
            // Six objects in one tile, and each of them also in the next tile.
            rows.add(new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(object, 0, 2, 0, 1L), 10, 100));
            rows.add(new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(object, 1, 2, 0, 1L), 10, 100));
        }
        colors.update(rows);
        Set<PartColors.Color> seen = new HashSet<>();
        for (long object = 1; object <= 6; object++) {
            seen.add(colors.of(object));
        }
        assertEquals(6, seen.size(), "objects that share a tile get colours of their own");

        PartColors.Color before = colors.of(3L);
        rows.add(new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(7L, 0, 2, 0, 1L), 10, 5000));
        colors.update(rows);
        assertEquals(before, colors.of(3L), "an arrival does not recolour what is there");
        assertNotEquals(colors.of(7L), colors.of(3L));
    }

    @Test
    void paletteUsesAllTintsAndIsStableAcrossSnapshots() {
        PartColors colors = new PartColors();
        List<OverlayProtocol.IndexRow> rows = new ArrayList<>();
        for (long id = 1; id <= 512; id++) {
            // Distant objects should not all start at the same end of the palette.
            rows.add(new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(id, (int) id * 3, 0, 0, 1), 10, 10));
        }
        colors.update(rows);
        Set<PartColors.Color> used = new HashSet<>();
        for (long id = 1; id <= 512; id++) used.add(colors.of(id));
        assertEquals(24, used.size());

        PartColors.Color original = colors.of(42);
        colors.update(List.of());
        colors.update(List.of(new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(42, -4, 3, -9, 2), 1, 50)));
        assertEquals(original, colors.of(42));
        java.util.Collections.reverse(rows);
        PartColors reordered = new PartColors();
        reordered.update(rows);
        for (long id = 1; id <= 512; id++) assertEquals(colors.of(id), reordered.of(id));
    }

    @Test
    void paletteIsLocalAndPersistsAcrossRestarts(@org.junit.jupiter.api.io.TempDir Path temp) {
        Wire wire = new Wire();
        Path file = temp.resolve("viewer.properties");
        ViewerCore<Integer> core = new ViewerCore<>(wire, file);
        assertEquals(256, core.client().radius());
        core.command("radius 192");
        PartColors.Color original = core.client().colors().of(42);
        core.command("palette");
        PartColors.Color rotated = core.client().colors().of(42);
        assertNotEquals(original, rotated);
        ViewerCore<Integer> restarted = new ViewerCore<>(wire, file);
        assertEquals(rotated, restarted.client().colors().of(42));
        assertEquals(192, restarted.client().radius());
        for (int i = 1; i < 24; i++) restarted.client().colors().nextPalette();
        assertEquals(original, restarted.client().colors().of(42));
        assertTrue(wire.sent.isEmpty());
    }

    private static final OverlayProtocol.PartKey BELOW = new OverlayProtocol.PartKey(5L, 0, 0, 0, 3L);

    private static OverlayClient clientAboveTerrain(Wire wire) throws Exception {
        OverlayClient client = new OverlayClient(wire);
        client.tick(0, 310, 0);
        client.onMessage(OverlayProtocol.welcome(new OverlayProtocol.Welcome(1, -64, 64, "bundle")));
        client.onMessage(OverlayProtocol.indexBegin(1, 2));
        client.onMessage(OverlayProtocol.indexRows(1, List.of(
                new OverlayProtocol.IndexRow(BELOW, 1, 1),
                new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(6L, 2, 0, 0, 3L), 1, 1))));
        client.onMessage(OverlayProtocol.indexEnd(1));
        client.tick(0, 310, 0);
        assertEquals(List.of(BELOW), OverlayProtocol.readRequest(wire.last()));
        return client;
    }

    private static final OverlayProtocol.PartKey UPPER = new OverlayProtocol.PartKey(5L, 0, 4, 0, 3L);

    private static void sendVerticalPair(OverlayClient client) {
        client.onMessage(OverlayProtocol.welcome(new OverlayProtocol.Welcome(1, -64, 64, "bundle")));
        client.onMessage(OverlayProtocol.indexBegin(1, 2));
        client.onMessage(OverlayProtocol.indexRows(1, List.of(
                new OverlayProtocol.IndexRow(BELOW, 1, 2), new OverlayProtocol.IndexRow(UPPER, 1, 2))));
        client.onMessage(OverlayProtocol.indexEnd(1));
        client.tick(0, 310, 0);
    }

    @Test
    void togglingPreservesCompleteMasksButImmediatelyRetriesPartialOnes() throws Exception {
        Wire wire = new Wire();
        OverlayClient client = new OverlayClient(wire);
        client.tick(0, 310, 0);
        sendVerticalPair(client);
        byte[] blob = deflate(new byte[]{1});
        client.onMessage(OverlayProtocol.part(new OverlayProtocol.PartPiece(UPPER, true, blob.length, 0, blob)));
        client.onMessage(OverlayProtocol.part(new OverlayProtocol.PartPiece(
                BELOW, true, blob.length, 0, java.util.Arrays.copyOf(blob, 3))));
        assertEquals(1, client.pendingCount());
        client.setEnabled(false);
        assertEquals(OverlayProtocol.BYE, OverlayProtocol.type(wire.last()));
        assertEquals(0, client.pendingCount());
        client.onMessage(OverlayProtocol.indexBegin(2, 0));
        client.onMessage(OverlayProtocol.indexEnd(2));
        assertEquals(1, client.loadedCount());
        client.setEnabled(true);
        client.tick(0, 310, 0);
        assertEquals(OverlayProtocol.HELLO, OverlayProtocol.type(wire.last()));
        sendVerticalPair(client);
        assertEquals(List.of(BELOW), OverlayProtocol.readRequest(wire.last()));
        client.onMessage(OverlayProtocol.part(new OverlayProtocol.PartPiece(BELOW, true, blob.length, 0, blob)));
        assertEquals(2, client.loadedCount());
        assertEquals(0, client.pendingCount());
    }

    @Test
    void demoStopsStreamingAndIgnoresLateSnapshotsUntilItEnds() throws Exception {
        Wire wire = new Wire();
        OverlayClient client = clientAboveTerrain(wire);
        client.startDemo(0, 70, 0);
        assertEquals(OverlayProtocol.BYE, OverlayProtocol.type(wire.last()));
        var demoParts = client.loadedParts();
        assertFalse(demoParts.isEmpty());
        int before = wire.sent.size();
        sendVerticalPair(client);
        assertEquals(demoParts, client.loadedParts());
        assertEquals(0, client.pendingCount());
        assertEquals(before, wire.sent.size());
        client.stopDemo();
        assertEquals(0, client.loadedCount());
        client.tick(0, 310, 0);
        assertEquals(OverlayProtocol.HELLO, OverlayProtocol.type(wire.last()));
        sendVerticalPair(client);
        assertEquals(2, client.pendingCount());
    }

    @Test
    void disconnectForgetsServerLimitsAndLateWelcome() {
        Wire wire = new Wire();
        OverlayClient client = new OverlayClient(wire);
        client.setRadius(320);
        client.tick(0, 70, 0);
        byte[] welcome = OverlayProtocol.welcome(new OverlayProtocol.Welcome(1, -32, 64, "old"));
        client.onMessage(welcome);
        assertEquals(64, client.effectiveRadius());
        client.onDisconnect();
        client.onMessage(welcome);
        assertEquals(320, client.effectiveRadius());
        assertFalse(client.statusText().contains("server allows"));
        client.startDemo(0, 70, 0);
        assertTrue(client.loadedParts().stream().allMatch(p -> p.originY() % 64 == 0));
    }

    @Test
    void rendererRecoversOnClearOrDisconnect() {
        ViewerCore<Integer> core = new ViewerCore<>(new Wire(), null);
        core.suspendRendering();
        assertTrue(core.renderingSuspended());
        assertTrue(core.command("status").contains("/mcwizview clear"));
        core.command("  ClEaR ");
        assertFalse(core.renderingSuspended());
        core.suspendRendering();
        core.onDisconnect();
        assertFalse(core.renderingSuspended());
    }

    @Test
    void sameColumnRequestsNearestFirstAndDrawsFarthestFirst() throws Exception {
        Wire wire = new Wire();
        OverlayClient client = new OverlayClient(wire);
        client.tick(0, 310, 0);
        sendVerticalPair(client);
        assertEquals(List.of(UPPER, BELOW), OverlayProtocol.readRequest(wire.last()));
        byte[] blob = deflate(new byte[]{1});
        for (var key : List.of(UPPER, BELOW)) {
            client.onMessage(OverlayProtocol.part(new OverlayProtocol.PartPiece(key, true, blob.length, 0, blob)));
        }
        OverlayRenderer<Integer> renderer = new OverlayRenderer<>();
        var gpu = new SingleVoxelGpu();
        try {
            var draws = awaitDraws(renderer, client, gpu, 2);
            assertEquals(-64 - 310f, draws.get(0).offsetY());
            assertEquals(192 - 310f, draws.get(1).offsetY());
            assertEquals(draws.get(0).red(), draws.get(1).red());
            assertEquals(draws.get(0).green(), draws.get(1).green());
            assertEquals(draws.get(0).blue(), draws.get(1).blue());
        } finally {
            renderer.releaseAll(gpu);
        }
    }

    @Test
    void interruptedTransferExpiresAndCanBeRequestedAgain() throws Exception {
        Wire wire = new Wire();
        OverlayClient client = clientAboveTerrain(wire);
        byte[] blob = deflate(new byte[]{1});
        client.onMessage(OverlayProtocol.part(new OverlayProtocol.PartPiece(
                BELOW, true, blob.length, 0, java.util.Arrays.copyOf(blob, 3))));
        assertEquals(1, client.pendingCount());
        int before = wire.sent.size();
        for (int i = 0; i < 401; i++) client.tick(0, 310, 0);
        assertEquals(before + 1, wire.sent.size());
        assertEquals(List.of(BELOW), OverlayProtocol.readRequest(wire.last()));
        client.onMessage(OverlayProtocol.part(new OverlayProtocol.PartPiece(BELOW, true, blob.length, 0, blob)));
        assertEquals(0, client.pendingCount());
        assertEquals(1, client.loadedCount());
    }

    @Test
    void aerialViewUsesGridAlignedFacesAndChangingPaletteReusesTheMesh() throws Exception {
        OverlayClient client = clientAboveTerrain(new Wire());
        byte[] blob = deflate(new byte[]{1});
        client.onMessage(OverlayProtocol.part(new OverlayProtocol.PartPiece(BELOW, true, blob.length, 0, blob)));
        OverlayRenderer<Integer> renderer = new OverlayRenderer<>();
        var gpu = new SingleVoxelGpu();
        try {
            var draws = awaitDraws(renderer, client, gpu, 1);
            client.colors().nextPalette();
            var rotated = renderer.frame(client, gpu, 0, 310, 0, 0, -1, 0, 64).get(0);
            assertEquals(draws.get(0).handle(), rotated.handle());
            assertNotEquals(draws.get(0), rotated);
            assertEquals(1, gpu.uploads);
        } finally {
            renderer.releaseAll(gpu);
        }
    }

    @Test
    void occupiedChunksTracksOnlyChunksWithVoxelsIncludingNegativeTiles() {
        OverlayProtocol.PartKey neg = new OverlayProtocol.PartKey(7L, -1, 2, -2, 1L);
        BitSet bits = new BitSet();
        // Local (0, 1, 0) -> chunk (-4, -8); local (33, 5, 48) -> chunk (-2, -5)
        bits.set(OverlayPart.bitIndex(0, 1, 0));
        bits.set(OverlayPart.bitIndex(33, 5, 48));
        OverlayPart part = new OverlayPart(neg, -64, 2, bits);
        assertEquals((1 << 0) | (1 << (2 * 4 + 3)), part.occupiedChunkMask());
        assertTrue(part.allOccupiedChunksLoaded((cx, cz) ->
                (cx == -4 && cz == -8) || (cx == -2 && cz == -5)));
        assertFalse(part.allOccupiedChunksLoaded((cx, cz) -> cx == -4 && cz == -8));
        assertFalse(part.allOccupiedChunksLoaded((cx, cz) -> cx == -2 && cz == -5));
        assertTrue(part.anyOccupiedChunkLoaded((cx, cz) -> cx == -4 && cz == -8));
        assertTrue(part.anyOccupiedChunkLoaded((cx, cz) -> cx == -2 && cz == -5));
        assertFalse(part.anyOccupiedChunkLoaded((cx, cz) -> cx == -3 && cz == -8));
        OverlayPart empty = new OverlayPart(neg, -64, 0, new BitSet());
        assertFalse(empty.allOccupiedChunksLoaded((cx, cz) -> true));
        assertFalse(empty.anyOccupiedChunkLoaded((cx, cz) -> true));
    }

    @Test
    void autoRadiusTracksChunkDistancePersistsAndHasHelp(@org.junit.jupiter.api.io.TempDir Path temp) throws Exception {
        Wire wire = new Wire();
        Path file = temp.resolve("viewer.properties");
        ViewerCore<Integer> core = new ViewerCore<>(wire, file);
        assertTrue(core.client().isAutoRadius());
        core.tick(0, 70, 0, 160);
        assertEquals(160, core.client().radius());
        assertEquals(160 + OverlayClient.AUTO_PREFETCH_BLOCKS, OverlayProtocol.readHelloRadius(wire.last()));
        core.onMessage(OverlayProtocol.welcome(new OverlayProtocol.Welcome(1, -64, 256, "bundle")));
        assertTrue(core.command("status").contains("radius auto (160)"));

        // Slider moved up to 20 chunks (320 blocks): HELLO updates, server caps effective radius at 256.
        core.tick(0, 70, 0, 320);
        assertEquals(320 + OverlayClient.AUTO_PREFETCH_BLOCKS, OverlayProtocol.readHelloRadius(wire.last()));
        assertEquals(256, core.client().effectiveRadius());
        assertTrue(core.command("status").contains("radius auto (320, server allows 256)"));

        // Manual override switches off auto and persists as integer; switching back persists "auto".
        String manualReply = core.command("radius 384");
        assertFalse(core.client().isAutoRadius());
        assertEquals(384, core.client().radius());
        assertTrue(manualReply.contains("384") && manualReply.contains("server allows 256"));
        assertFalse(new ViewerCore<>(wire, file).client().isAutoRadius());

        String autoReply = core.command("radius auto");
        assertTrue(core.client().isAutoRadius());
        assertTrue(autoReply.contains("auto"));
        ViewerCore<Integer> restarted = new ViewerCore<>(wire, file);
        assertTrue(restarted.client().isAutoRadius());

        String help = core.command("help");
        assertTrue(help.contains("/mcwizview radius auto"));
        assertTrue(help.contains("/mcwizview radius <blocks>"));
        assertTrue(help.contains("/mcwizview help"));
    }

    @Test
    void autoModeDrawsPartOnceAnyOccupiedChunkIsVisibleWhileManualExceedsChunkDistance() throws Exception {
        Wire wire = new Wire();
        OverlayClient client = new OverlayClient(wire);
        client.tick(8, 70, 8, 128);
        client.onMessage(OverlayProtocol.welcome(new OverlayProtocol.Welcome(1, -64, 384, "bundle")));
        OverlayProtocol.PartKey near = new OverlayProtocol.PartKey(1L, 0, 2, 0, 1L);
        OverlayProtocol.PartKey far = new OverlayProtocol.PartKey(2L, 3, 2, 0, 1L); // x=192..255
        client.onMessage(OverlayProtocol.indexBegin(1, 2));
        client.onMessage(OverlayProtocol.indexRows(1, List.of(
                new OverlayProtocol.IndexRow(near, 2, 2), new OverlayProtocol.IndexRow(far, 1, 1))));
        client.onMessage(OverlayProtocol.indexEnd(1));
        client.tick(8, 70, 8, 128);
        // Auto mode at 128 (+32 prefetch = 160) asks only for near, not far (distance 184).
        assertEquals(List.of(near), OverlayProtocol.readRequest(wire.last()));

        // Near part spans two chunks: (0, 0) [x=0..15] and (3, 0) [x=48..63].
        BitSet twoChunks = new BitSet();
        twoChunks.set(OverlayPart.bitIndex(0, 0, 0));
        twoChunks.set(OverlayPart.bitIndex(48, 0, 0));
        byte[] twoBlob = deflate(twoChunks.toByteArray());
        client.onMessage(OverlayProtocol.part(new OverlayProtocol.PartPiece(near, true, twoBlob.length, 0, twoBlob)));

        OverlayRenderer<Integer> renderer = new OverlayRenderer<>();
        OverlayRenderer.Gpu<Integer> gpu = new OverlayRenderer.Gpu<>() {
            int uploads;
            @Override public Integer upload(java.nio.ByteBuffer vertices, int quadCount) { return ++uploads; }
            @Override public void release(Integer handle) {}
        };
        try {
            OverlayPart.ChunkCheck none = (cx, cz) -> false;
            OverlayPart.ChunkCheck onlyNearChunk = (cx, cz) -> cx == 0 && cz == 0;
            OverlayPart.ChunkCheck all = (cx, cz) -> true;
            long deadline = System.nanoTime() + 5_000_000_000L;
            while (renderer.frame(client, gpu, 8, 70, 8, 1, 0, 0, 64, onlyNearChunk).isEmpty()) {
                assertTrue(System.nanoTime() < deadline, "mesh should bake");
                Thread.sleep(2);
            }
            // Soft chunk check: if no occupied chunk is loaded, hidden; as soon as ONE occupied chunk is loaded
            // and inside 4 chunks (64 blocks), the part draws even if its far chunk (3, 0) is unloaded/outside.
            assertTrue(renderer.frame(client, gpu, 8, 70, 8, 1, 0, 0, 64, none).isEmpty());
            assertEquals(1, renderer.frame(client, gpu, 8, 70, 8, 1, 0, 0, 64, onlyNearChunk).size());
            // Even when ClientChunkCache holds all chunks, a part whose nearest occupied chunk (x=0..15) is farther
            // than renderDistance (32) from camX=-40 (gap=40 > 32) is hidden in auto mode.
            assertTrue(renderer.frame(client, gpu, -40, 70, 8, 1, 0, 0, 32, all).isEmpty(),
                    "auto mode hides parts whose occupied chunks all lie beyond render distance");

            // Switching to manual radius 256 allows requesting and drawing beyond chunkDistance (128) and unloaded chunks.
            client.setRadius(256);
            client.tick(8, 70, 8, 128); // sends HELLO(256)
            assertEquals(256, OverlayProtocol.readHelloRadius(wire.last()));
            client.onMessage(OverlayProtocol.welcome(new OverlayProtocol.Welcome(1, -64, 384, "bundle")));
            client.tick(8, 70, 8, 128); // requests far
            assertEquals(List.of(far), OverlayProtocol.readRequest(wire.last()));
            byte[] oneBlob = deflate(new byte[]{1});
            client.onMessage(OverlayProtocol.part(new OverlayProtocol.PartPiece(far, true, oneBlob.length, 0, oneBlob)));
            deadline = System.nanoTime() + 5_000_000_000L;
            List<OverlayRenderer.Draw<Integer>> manualDraws;
            do {
                manualDraws = renderer.frame(client, gpu, 8, 70, 8, 1, 0, 0, 64, none);
                if (manualDraws.size() == 2) break;
                Thread.sleep(2);
            } while (System.nanoTime() < deadline);
            assertEquals(2, manualDraws.size(), "manual mode draws both parts even when chunks are unloaded");
        } finally {
            renderer.releaseAll(gpu);
        }
    }

    private static class SingleVoxelGpu implements OverlayRenderer.Gpu<Integer> {
        int uploads;
        @Override
        public Integer upload(java.nio.ByteBuffer vertices, int quadCount) {
            assertEquals(6, quadCount);
            assertEquals(6 * 4 * 16, vertices.remaining());
            vertices.order(java.nio.ByteOrder.nativeOrder());
            while (vertices.hasRemaining()) {
                for (int axis = 0; axis < 3; axis++) {
                    float value = vertices.getFloat();
                    assertTrue(value == 0f || value == 1f, "faces must meet on the voxel grid");
                }
                assertEquals(-1, vertices.getInt());
            }
            return ++uploads;
        }
        @Override
        public void release(Integer handle) {}
    }

    private static List<OverlayRenderer.Draw<Integer>> awaitDraws(OverlayRenderer<Integer> renderer,
            OverlayClient client, SingleVoxelGpu gpu, int count) throws InterruptedException {
        long deadline = System.nanoTime() + 5_000_000_000L;
        List<OverlayRenderer.Draw<Integer>> draws;
        do {
            draws = renderer.frame(client, gpu, 0, 310, 0, 0, -1, 0, 64);
            if (draws.size() >= count) break;
            Thread.sleep(2);
        } while (System.nanoTime() < deadline);
        assertEquals(count, draws.size());
        return draws;
    }

    private static byte[] deflate(byte[] raw) throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        try (DeflaterOutputStream deflater = new DeflaterOutputStream(out)) {
            deflater.write(raw);
        }
        return out.toByteArray();
    }
}
