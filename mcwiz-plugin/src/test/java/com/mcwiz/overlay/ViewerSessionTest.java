package com.mcwiz.overlay;

import com.mcwiz.index.IndexStore;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ViewerSessionTest {
    private static final int REFRESH_TICKS = 100;
    private static final OverlaySettings SETTINGS = new OverlaySettings(256, 4, 4096, 16, 5);

    private static SnapshotJob.Result sent(SnapshotJob.Kind kind) {
        return new SnapshotJob.Result(kind, List.of(new byte[]{1}), true,
                new IndexStore.AreaFingerprint(1, 2, 3, 4, 5), 77, 1, null);
    }

    private static SnapshotJob.Result nothing() {
        return new SnapshotJob.Result(SnapshotJob.Kind.REFRESH, List.of(), true,
                new IndexStore.AreaFingerprint(1, 2, 3, 4, 6), 0, 0, null);
    }

    private static SnapshotJob.Request step(ViewerSession session, String world, double x, double z, long tick) {
        session.observe(world, x, z, tick);
        return session.start(world, -64, x, 70, z, tick, REFRESH_TICKS, SETTINGS);
    }

    @Test
    void aNewSessionIsGreetedOnceAndThenLeftAloneUntilItIsTimeToCheck() {
        ViewerSession session = new ViewerSession(UUID.randomUUID(), 192);

        SnapshotJob.Request greeting = step(session, "world", 10, 10, 1);
        assertEquals(SnapshotJob.Kind.ANNOUNCE, greeting.kind());
        assertEquals(1, greeting.sequence());
        assertEquals(192, greeting.radius());
        assertNull(greeting.worldKnown());
        assertTrue(session.greeting());
        assertNull(step(session, "world", 10, 10, 2), "one job at a time");
        assertTrue(session.finish(sent(SnapshotJob.Kind.ANNOUNCE)));
        assertTrue(session.isGreeted());
        assertFalse(session.greeting());

        for (long tick = 3; tick < 101; tick++) {
            assertNull(step(session, "world", 10 + tick * 0.2, 10, tick), "tick " + tick);
        }
        // Time to check: the area of the last snapshot is checked, not where the player is now.
        SnapshotJob.Request check = step(session, "world", 30, 10, 101);
        assertEquals(SnapshotJob.Kind.REFRESH, check.kind());
        assertEquals(10, check.x());
        assertTrue(check.worldKnown());
        assertEquals(new IndexStore.AreaFingerprint(1, 2, 3, 4, 5), check.lastFingerprint());
        assertEquals(77, check.lastHash());
        assertFalse(session.finish(nothing()));
        assertEquals(new IndexStore.AreaFingerprint(1, 2, 3, 4, 6), step(session, "world", 30, 10, 201).lastFingerprint());
    }

    @Test
    void movingThirtyTwoBlocksOrChangingWorldsAsksForANewSnapshot() {
        ViewerSession session = new ViewerSession(UUID.randomUUID(), 192);
        step(session, "world", 0, 0, 1);
        session.finish(sent(SnapshotJob.Kind.ANNOUNCE));

        assertNull(step(session, "world", 22, 22, 2), "31.1 blocks is not far enough");
        SnapshotJob.Request moved = step(session, "world", 0, 32, 3);
        assertEquals(SnapshotJob.Kind.SNAPSHOT, moved.kind());
        assertEquals(32, moved.z());
        session.finish(sent(SnapshotJob.Kind.SNAPSHOT));

        SnapshotJob.Request otherWorld = step(session, "world_nether", 0, 32, 4);
        assertEquals(SnapshotJob.Kind.ANNOUNCE, otherWorld.kind());
        assertEquals("world_nether", otherWorld.world());
    }

    @Test
    void aResultOvertakenByAMoveIsThrownAwayAndAskedAgainAtLeastAsStrong() {
        ViewerSession session = new ViewerSession(UUID.randomUUID(), 192);
        SnapshotJob.Request greeting = step(session, "world", 0, 0, 1);

        // The player teleports while the greeting is being read.
        assertNull(step(session, "world", 500, 0, 2));
        assertFalse(session.finish(sent(SnapshotJob.Kind.ANNOUNCE)));
        assertFalse(session.isGreeted());
        SnapshotJob.Request again = step(session, "world", 500, 0, 3);
        assertEquals(SnapshotJob.Kind.ANNOUNCE, again.kind(), "the WELCOME is still owed");
        assertEquals(500, again.x());
        assertTrue(again.sequence() > greeting.sequence());
    }

    @Test
    void aCheckWantedWhileASnapshotIsReadIsAnsweredByIt() {
        ViewerSession session = new ViewerSession(UUID.randomUUID(), 192);
        step(session, "world", 0, 0, 1);
        session.finish(sent(SnapshotJob.Kind.ANNOUNCE));
        step(session, "world", 0, 40, 2);              // a snapshot goes out
        session.want(SnapshotJob.Kind.REFRESH);        // and a check comes due meanwhile

        assertTrue(session.finish(sent(SnapshotJob.Kind.SNAPSHOT)));
        assertNull(step(session, "world", 0, 40, 3));
    }

    @Test
    void aHelloWithAnotherRadiusGreetsAgainAndTheRadiusIsCappedByTheServer() {
        ViewerSession session = new ViewerSession(UUID.randomUUID(), 900);
        SnapshotJob.Request greeting = step(session, "world", 0, 0, 1);
        assertEquals(256, greeting.radius());
        session.finish(sent(SnapshotJob.Kind.ANNOUNCE));

        session.hello(64);
        SnapshotJob.Request again = step(session, "world", 0, 0, 2);
        assertEquals(SnapshotJob.Kind.ANNOUNCE, again.kind());
        assertEquals(64, again.radius());
    }

    @Test
    void aJobThatIsLostIsAskedAgain() {
        ViewerSession session = new ViewerSession(UUID.randomUUID(), 192);
        assertNotNull(step(session, "world", 0, 0, 1));
        assertTrue(session.isBusy());

        session.lost();

        assertFalse(session.isBusy());
        assertEquals(SnapshotJob.Kind.ANNOUNCE, step(session, "world", 0, 0, 2).kind());
    }
}
