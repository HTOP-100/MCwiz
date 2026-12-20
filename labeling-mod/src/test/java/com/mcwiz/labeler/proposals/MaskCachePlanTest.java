package com.mcwiz.labeler.proposals;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class MaskCachePlanTest {
    private static final long NO_BYTE_LIMIT = Long.MAX_VALUE / 4;
    private static final double MARGIN = 32.0;

    @Test
    void everythingWantedIsAskedForWhileThereIsRoom() {
        MaskCachePlan.Plan plan = MaskCachePlan.plan(
                new double[]{10, 20, 30}, bytes(3, 100), new double[]{5, 400}, bytes(2, 100),
                0, 0, 8, NO_BYTE_LIMIT, 12, MARGIN);

        assertEquals(3, plan.requests());
        assertEquals(0, plan.evict().length);
    }

    @Test
    void theRequestBudgetCutsTheListShort() {
        MaskCachePlan.Plan plan = MaskCachePlan.plan(
                new double[]{10, 20, 30}, bytes(3, 100), new double[0], new long[0],
                0, 0, 8, NO_BYTE_LIMIT, 2, MARGIN);

        assertEquals(2, plan.requests());
    }

    @Test
    void masksOnTheirWayTakeRoomToo() {
        MaskCachePlan.Plan plan = MaskCachePlan.plan(
                new double[]{10, 20, 30}, bytes(3, 100), new double[]{5}, bytes(1, 100),
                2, 200, 4, NO_BYTE_LIMIT, 12, MARGIN);

        assertEquals(1, plan.requests());
        assertEquals(0, plan.evict().length);
    }

    @Test
    void aFullCacheGivesUpItsFarthestMasksForNearerOnes() {
        MaskCachePlan.Plan plan = MaskCachePlan.plan(
                new double[]{10, 20}, bytes(2, 100), new double[]{300, 5, 500, 250}, bytes(4, 100),
                0, 0, 4, NO_BYTE_LIMIT, 12, MARGIN);

        assertEquals(2, plan.requests());
        assertArrayEquals(new int[]{2, 0}, plan.evict());
    }

    @Test
    void aMaskThatIsHardlyNearerTakesNoPlace() {
        MaskCachePlan.Plan plan = MaskCachePlan.plan(
                new double[]{200}, bytes(1, 100), new double[]{231, 5}, bytes(2, 100),
                0, 0, 2, NO_BYTE_LIMIT, 12, MARGIN);

        assertEquals(0, plan.requests());
        assertEquals(0, plan.evict().length);
    }

    @Test
    void aLargeMaskNeedsRoomInBytesAndDropsNothingWhenItCannotGetIt() {
        // Dropping both far masks frees 200 bytes, the mask needs 250 of the 400 with 100 held by the near one.
        MaskCachePlan.Plan enough = MaskCachePlan.plan(
                new double[]{10}, new long[]{250}, new double[]{5, 300, 400}, bytes(3, 100),
                0, 0, 100, 400, 12, MARGIN);
        assertEquals(1, enough.requests());
        assertArrayEquals(new int[]{2, 1}, enough.evict());

        // Here only one mask is far enough to give way, which is not enough: it stays.
        MaskCachePlan.Plan tooLittle = MaskCachePlan.plan(
                new double[]{10}, new long[]{250}, new double[]{5, 30, 400}, bytes(3, 100),
                0, 0, 100, 400, 12, MARGIN);
        assertEquals(0, tooLittle.requests());
        assertEquals(0, tooLittle.evict().length);
    }

    @Test
    void anOverfullCacheIsTrimmedFromTheFarEnd() {
        MaskCachePlan.Plan plan = MaskCachePlan.plan(
                new double[0], new long[0], new double[]{40, 10, 30, 20}, bytes(4, 100),
                0, 0, 2, NO_BYTE_LIMIT, 12, MARGIN);

        assertEquals(0, plan.requests());
        assertArrayEquals(new int[]{0, 2}, plan.evict());
    }

    /** The case that made masks blink: more masks in range than the cache holds, and a player standing still. */
    @Test
    void aFullCacheSettlesOnTheNearestMasksAndStopsTrading() {
        Random random = new Random(20261130L);
        double[] distance = new double[930];
        for (int i = 0; i < distance.length; i++) {
            distance[i] = random.nextDouble() * 256.0;
        }
        Cache cache = new Cache(512);

        int trades = 0;
        for (int tick = 0; tick < 200; tick++) {
            trades += cache.tick(distance);
        }
        assertEquals(512, cache.loaded.size());
        assertEquals(512, trades, "every mask is loaded once and none is dropped");
        assertEquals(0, cache.tick(distance), "nothing left to do");

        List<Integer> nearest = new ArrayList<>();
        for (int i = 0; i < distance.length; i++) {
            nearest.add(i);
        }
        nearest.sort(Comparator.comparingDouble(i -> distance[i]));
        assertEquals(new HashSet<>(nearest.subList(0, 512)), cache.loaded);
    }

    @Test
    void aMovingPlayerTradesFarMasksForNearOnesWithoutLosingTheNearest() {
        Random random = new Random(7L);
        double[] x = new double[1500];
        for (int i = 0; i < x.length; i++) {
            x[i] = random.nextDouble() * 1200.0;
        }
        Cache cache = new Cache(300);
        double[] distance = new double[x.length];
        for (int step = 0; step <= 120; step++) {
            double player = 300.0 + step * 5.0;
            for (int i = 0; i < x.length; i++) {
                double d = Math.abs(x[i] - player);
                // Only masks within the radius are wanted; the others are far away for the planner.
                distance[i] = d <= 256.0 ? d : -1.0;
            }
            for (int tick = 0; tick < 10; tick++) {
                cache.tick(distance, x, player);
            }
            // Settled: whatever is missing is no nearer than the farthest loaded mask, less the margin.
            double farthestLoaded = 0.0;
            for (int index : cache.loaded) {
                farthestLoaded = Math.max(farthestLoaded, Math.abs(x[index] - player));
            }
            for (int i = 0; i < x.length; i++) {
                if (distance[i] < 0.0 || cache.loaded.contains(i)) continue;
                assertTrue(distance[i] > farthestLoaded - MARGIN, "step " + step + " leaves a near mask out");
            }
            assertTrue(cache.loaded.size() <= 300);
        }
    }

    private static long[] bytes(int count, long each) {
        long[] out = new long[count];
        java.util.Arrays.fill(out, each);
        return out;
    }

    /** A cache driven the way the client drives it: what is asked for arrives before the next tick. */
    private static final class Cache {
        private final int maxMasks;
        private final Set<Integer> loaded = new HashSet<>();

        private Cache(int maxMasks) {
            this.maxMasks = maxMasks;
        }

        /** Every mask is wanted at the given distance; a negative distance means out of range. */
        private int tick(double[] distance) {
            return tick(distance, null, 0.0);
        }

        private int tick(double[] distance, double[] position, double player) {
            List<Integer> wanted = new ArrayList<>();
            for (int i = 0; i < distance.length; i++) {
                if (distance[i] >= 0.0 && !loaded.contains(i)) wanted.add(i);
            }
            wanted.sort(Comparator.comparingDouble(i -> distance[i]));
            List<Integer> held = new ArrayList<>(loaded);
            double[] wantedDistance = new double[wanted.size()];
            for (int i = 0; i < wantedDistance.length; i++) {
                wantedDistance[i] = distance[wanted.get(i)];
            }
            double[] heldDistance = new double[held.size()];
            for (int i = 0; i < heldDistance.length; i++) {
                int index = held.get(i);
                heldDistance[i] = position == null ? distance[index] : Math.abs(position[index] - player);
            }
            MaskCachePlan.Plan plan = MaskCachePlan.plan(
                    wantedDistance, bytes(wantedDistance.length, 100), heldDistance, bytes(heldDistance.length, 100),
                    0, 0, maxMasks, NO_BYTE_LIMIT, 12, MARGIN);
            for (int index : plan.evict()) {
                loaded.remove(held.get(index));
            }
            for (int i = 0; i < plan.requests(); i++) {
                loaded.add(wanted.get(i));
            }
            return plan.requests() + plan.evict().length;
        }
    }
}
