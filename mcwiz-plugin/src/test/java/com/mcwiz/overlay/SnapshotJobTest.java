package com.mcwiz.overlay;

import com.mcwiz.index.IndexStore;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Snapshots against a small index. The viewer stands at (32, 70, 32), in the middle of tile column (0, 0), at
 * height 70, which is in tile ty = 2 of a world that starts at -64.
 */
class SnapshotJobTest {
    private static final double X = 32;
    private static final double Y = 70;
    private static final double Z = 32;

    @TempDir
    Path folder;
    private TestIndex index;
    private int world;

    @BeforeEach
    void fill() throws Exception {
        index = new TestIndex(folder);
        world = index.world("world", -64);
        int other = index.world("other", -64);
        index.object(1, world, 5000, 100);   // a house over three tiles
        index.part(1, world, 0, 1, 0, 1, 2, 3);
        index.part(1, world, 0, 2, 0, 4, 5);
        index.part(1, world, 1, 1, 0, 6);
        index.object(2, world, 3, 200);      // a trace, under the size limit
        index.part(2, world, 0, 2, 0, 9, 10, 11);
        index.object(3, world, 50, 300);     // 576 blocks east of the tile: out of reach
        index.part(3, world, 10, 1, 0, 1);
        index.object(4, world, 40, 400);     // 288 blocks west: out of reach
        index.part(4, world, -5, 1, 0, 1);
        index.object(5, other, 900, 500);    // another world
        index.part(5, other, 0, 2, 0, 1);
    }

    @AfterEach
    void close() throws Exception {
        index.close();
    }

    private static SnapshotJob.Request request(int sequence, SnapshotJob.Kind kind, String world, Boolean known,
                                               IndexStore.AreaFingerprint fingerprint, long hash,
                                               OverlaySettings settings) {
        return new SnapshotJob.Request(sequence, kind, world, -64, X, Y, Z, 256, settings, known, fingerprint, hash);
    }

    private static SnapshotJob.Request announce(String world) {
        return request(1, SnapshotJob.Kind.ANNOUNCE, world, null, null, 0, OverlaySettings.DEFAULTS);
    }

    /** What the viewer makes of a list of messages. */
    private record Seen(OverlayProtocol.Welcome welcome, List<OverlayProtocol.IndexRow> rows, String notice,
                        int snapshots) {
    }

    private static Seen read(List<byte[]> messages) throws Exception {
        OverlayProtocol.Welcome welcome = null;
        List<OverlayProtocol.IndexRow> rows = null;
        List<OverlayProtocol.IndexRow> incoming = null;
        String notice = null;
        int sequence = 0;
        int announced = -1;
        int snapshots = 0;
        for (byte[] message : messages) {
            assertTrue(message.length <= OverlaySettings.MAX_MESSAGE_BYTES);
            switch (OverlayProtocol.type(message)) {
                case OverlayProtocol.WELCOME -> {
                    assertNull(incoming, "WELCOME in the middle of a snapshot");
                    welcome = OverlayProtocol.readWelcome(message);
                }
                case OverlayProtocol.INDEX_BEGIN -> {
                    int[] begin = OverlayProtocol.readIndexBegin(message);
                    sequence = begin[0];
                    announced = begin[1];
                    incoming = new ArrayList<>();
                }
                case OverlayProtocol.INDEX_ROWS -> {
                    assertEquals(sequence, OverlayProtocol.readIndexSequence(message));
                    incoming.addAll(OverlayProtocol.readIndexRows(message));
                }
                case OverlayProtocol.INDEX_END -> {
                    assertEquals(sequence, OverlayProtocol.readIndexSequence(message));
                    assertEquals(announced, incoming.size());
                    rows = incoming;
                    incoming = null;
                    snapshots++;
                }
                case OverlayProtocol.NOTICE -> notice = OverlayProtocol.readNotice(message);
                default -> throw new AssertionError("unexpected message " + OverlayProtocol.type(message));
            }
        }
        assertNull(incoming, "a snapshot without its end");
        return new Seen(welcome, rows, notice, snapshots);
    }

    private static List<Long> objects(List<OverlayProtocol.IndexRow> rows) {
        List<Long> ids = new ArrayList<>();
        for (OverlayProtocol.IndexRow row : rows) {
            ids.add(row.key().objectId());
        }
        return ids;
    }

    @Test
    void aGreetedViewerGetsWelcomeAndThePartsWithinReachNearestFirst() throws Exception {
        SnapshotJob.Result result = SnapshotJob.run(index.store, null, announce("world"), () -> "models@1");

        Seen seen = read(result.messages());
        assertEquals(new OverlayProtocol.Welcome(OverlayProtocol.VERSION, -64, 256, "models@1"), seen.welcome());
        assertNull(seen.notice());
        assertEquals(1, seen.snapshots());
        // The tile the viewer stands in, at its height first, then the one below, then the next column east.
        assertEquals(List.of(
                new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(1, 0, 2, 0, 100), 2, 5000),
                new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(1, 0, 1, 0, 100), 3, 5000),
                new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(1, 1, 1, 0, 100), 1, 5000)), seen.rows());
        assertTrue(result.worldKnown());
        assertNotNull(result.fingerprint());
        assertEquals(SnapshotJob.contentHash(seen.rows()), result.hash());
        assertEquals(3, result.rows());
    }

    @Test
    void theSizeLimitAndTheNumberOfRowsAreTheServers() throws Exception {
        OverlaySettings everything = new OverlaySettings(256, 1, 4096, 16, 5);
        OverlaySettings two = new OverlaySettings(256, 1, 2, 16, 5);

        Seen all = read(SnapshotJob.run(index.store, null,
                request(1, SnapshotJob.Kind.ANNOUNCE, "world", null, null, 0, everything), () -> "").messages());
        Seen nearest = read(SnapshotJob.run(index.store, null,
                request(1, SnapshotJob.Kind.ANNOUNCE, "world", null, null, 0, two), () -> "").messages());

        assertEquals(List.of(1L, 2L, 1L, 1L), objects(all.rows()));
        assertEquals(2, nearest.rows().size());
        assertEquals(0, nearest.rows().get(0).key().tx());
        assertEquals(0, nearest.rows().get(1).key().tx());
    }

    @Test
    void aWorldTheIndexDoesNotHoldGetsAnEmptySnapshotAndANotice() throws Exception {
        SnapshotJob.Result result = SnapshotJob.run(index.store, null,
                new SnapshotJob.Request(4, SnapshotJob.Kind.ANNOUNCE, "world_nether", 0, X, Y, Z, 256,
                        OverlaySettings.DEFAULTS, null, null, 0), () -> "models@1");

        Seen seen = read(result.messages());
        assertEquals(0, seen.welcome().yMin());
        assertEquals(List.of(), seen.rows());
        assertTrue(seen.notice().contains("world_nether"), seen.notice());
        assertFalse(result.worldKnown());

        // Checking again changes nothing while the world stays unknown.
        SnapshotJob.Result again = SnapshotJob.run(index.store, null,
                new SnapshotJob.Request(5, SnapshotJob.Kind.REFRESH, "world_nether", 0, X, Y, Z, 256,
                        OverlaySettings.DEFAULTS, false, null, 0), () -> "models@1");
        assertFalse(again.sent());
    }

    @Test
    void aCheckSendsNothingUntilTheAreaChanges() throws Exception {
        SnapshotJob.Result first = SnapshotJob.run(index.store, null, announce("world"), () -> "");

        SnapshotJob.Result unchanged = SnapshotJob.run(index.store, null, request(2, SnapshotJob.Kind.REFRESH, "world",
                true, first.fingerprint(), first.hash(), OverlaySettings.DEFAULTS), () -> "");
        assertFalse(unchanged.sent());
        assertEquals(first.fingerprint(), unchanged.fingerprint());

        index.touch(1, 150);
        SnapshotJob.Result changed = SnapshotJob.run(index.store, null, request(3, SnapshotJob.Kind.REFRESH, "world",
                true, first.fingerprint(), first.hash(), OverlaySettings.DEFAULTS), () -> {
            throw new AssertionError("no WELCOME on a refresh");
        });
        Seen seen = read(changed.messages());
        assertNull(seen.welcome());
        assertEquals(150, seen.rows().get(0).key().revision());
        assertNotEquals(first.fingerprint(), changed.fingerprint());
        assertNotEquals(first.hash(), changed.hash());
    }

    @Test
    void aChangeInTheCornersOfTheRectangleReadIsNoChangeOfTheSnapshot() throws Exception {
        SnapshotJob.Result first = SnapshotJob.run(index.store, null, announce("world"), () -> "");
        // Tile column (4, 4) is in the 9 x 9 rectangle around the viewer but 316 blocks away from it.
        index.object(6, world, 100, 600);
        index.part(6, world, 4, 1, 4, 1);

        SnapshotJob.Result check = SnapshotJob.run(index.store, null, request(2, SnapshotJob.Kind.REFRESH, "world",
                true, first.fingerprint(), first.hash(), OverlaySettings.DEFAULTS), () -> "");

        assertFalse(check.sent());
        assertNotEquals(first.fingerprint(), check.fingerprint());
    }

    @Test
    void aWorldThatEntersTheIndexIsAnnouncedAgain() throws Exception {
        SnapshotJob.Result check = SnapshotJob.run(index.store, null, request(2, SnapshotJob.Kind.REFRESH, "world",
                false, null, 0, OverlaySettings.DEFAULTS), () -> "models@1");

        Seen seen = read(check.messages());
        assertEquals(SnapshotJob.Kind.ANNOUNCE, check.kind());
        assertEquals(-64, seen.welcome().yMin());
        assertEquals(3, seen.rows().size());
    }

    @Test
    void anIndexThatIsNotOpenIsSaidOnceAndOtherwiseLeavesTheViewerAlone() throws Exception {
        SnapshotJob.Result greeting = SnapshotJob.run(null, "disk full", announce("world"), () -> "");
        Seen seen = read(greeting.messages());
        assertNotNull(seen.welcome());
        assertEquals(List.of(), seen.rows());
        assertTrue(seen.notice().contains("disk full"), seen.notice());

        assertFalse(SnapshotJob.run(null, null, request(2, SnapshotJob.Kind.REFRESH, "world", true, null, 0,
                OverlaySettings.DEFAULTS), () -> "").sent());
        assertFalse(SnapshotJob.run(null, null, request(3, SnapshotJob.Kind.SNAPSHOT, "world", true, null, 0,
                OverlaySettings.DEFAULTS), () -> "").sent());
    }

    @Test
    void aFailedReadGreetsTheViewerAndIsReported() throws Exception {
        index.store.close();

        SnapshotJob.Result greeting = SnapshotJob.run(index.store, null, announce("world"), () -> "");
        SnapshotJob.Result moved = SnapshotJob.run(index.store, null, request(2, SnapshotJob.Kind.SNAPSHOT, "world",
                true, null, 0, OverlaySettings.DEFAULTS), () -> "");

        Seen seen = read(greeting.messages());
        assertNotNull(seen.welcome());
        assertTrue(seen.notice().startsWith("MCwiz: reading the index failed"), seen.notice());
        assertNotNull(greeting.failure());
        assertFalse(moved.sent());
        assertNotNull(moved.failure());
        index = new TestIndex(folder);
    }

    @Test
    void manyRowsComeInMessagesOfFiveHundred() throws Exception {
        List<OverlayProtocol.IndexRow> rows = new ArrayList<>();
        for (int i = 0; i < 1201; i++) {
            rows.add(new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(i, i % 9, i % 6, i % 7, i), 10, 20));
        }

        List<byte[]> messages = SnapshotJob.messages(42, rows);

        assertEquals(5, messages.size());
        assertEquals(OverlayProtocol.INDEX_BEGIN, OverlayProtocol.type(messages.get(0)));
        assertEquals(500, OverlayProtocol.readIndexRows(messages.get(1)).size());
        assertEquals(500, OverlayProtocol.readIndexRows(messages.get(2)).size());
        assertEquals(201, OverlayProtocol.readIndexRows(messages.get(3)).size());
        assertEquals(OverlayProtocol.INDEX_END, OverlayProtocol.type(messages.get(4)));
        assertEquals(rows, read(messages).rows());
        assertEquals(List.of(), read(SnapshotJob.messages(1, List.of())).rows());
    }

    @Test
    void theContentHashIgnoresTheOrderButNotTheRevision() {
        OverlayProtocol.IndexRow a = new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(1, 0, 0, 0, 5), 3, 9);
        OverlayProtocol.IndexRow b = new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(2, 0, 0, 0, 5), 3, 9);
        OverlayProtocol.IndexRow newer = new OverlayProtocol.IndexRow(new OverlayProtocol.PartKey(1, 0, 0, 0, 6), 3, 9);

        assertEquals(SnapshotJob.contentHash(List.of(a, b)), SnapshotJob.contentHash(List.of(b, a)));
        assertNotEquals(SnapshotJob.contentHash(List.of(a, b)), SnapshotJob.contentHash(List.of(newer, b)));
        assertNotEquals(SnapshotJob.contentHash(List.of(a)), SnapshotJob.contentHash(List.of(a, b)));
    }
}
