package com.mcwiz.viewer.core;

import java.util.Arrays;

/**
 * Decides which masks to ask the server for and which loaded ones to drop, so that a full cache holds the masks
 * nearest to the player.
 *
 * <p>A mask that is wanted may push loaded ones out, but only ones that lie clearly farther from the player than
 * it does, the farthest first. A cache that drops whatever it loaded first trades its masks in a circle when more
 * of them are in range than it can hold: what was dropped is wanted again at once. The class has no Minecraft
 * dependencies, so it can be tested on its own.
 */
public final class MaskCachePlan {
    /** Ask for the first {@code requests} of the wanted masks; drop the loaded masks with the indices in {@code evict}. */
    public record Plan(int requests, int[] evict) {
    }

    /**
     * @param wantedDistance distance of each missing mask from the player, in blocks, nearest first
     * @param wantedBytes    upper bound of the size each of them will have in the cache
     * @param loadedDistance distance of each loaded mask from the player
     * @param loadedBytes    size of each loaded mask in the cache
     * @param inFlight       masks asked for and not here yet
     * @param inFlightBytes  upper bound of their size
     * @param maxRequests    how many masks may be asked for now
     * @param replaceMargin  a loaded mask gives way only to one that is nearer by at least this many blocks
     */
    public static Plan plan(double[] wantedDistance, long[] wantedBytes, double[] loadedDistance, long[] loadedBytes,
                     int inFlight, long inFlightBytes, int maxMasks, long maxBytes, int maxRequests,
                     double replaceMargin) {
        int[] farthestFirst = null;
        int evicted = 0;
        int count = loadedDistance.length;
        long bytes = 0;
        for (long value : loadedBytes) {
            bytes += value;
        }

        // A cache that is over its limits by itself gives up its farthest masks, wanted or not.
        while (evicted < loadedDistance.length && (count > maxMasks || bytes > maxBytes)) {
            if (farthestFirst == null) farthestFirst = farthestFirst(loadedDistance);
            bytes -= loadedBytes[farthestFirst[evicted++]];
            count--;
        }

        count += inFlight;
        bytes += inFlightBytes;
        int requests = 0;
        while (requests < wantedDistance.length && requests < maxRequests) {
            long need = wantedBytes[requests];
            int drop = evicted;
            int countAfter = count;
            long bytesAfter = bytes;
            boolean fits = true;
            while (countAfter + 1 > maxMasks || bytesAfter + need > maxBytes) {
                if (farthestFirst == null) farthestFirst = farthestFirst(loadedDistance);
                if (drop >= farthestFirst.length
                        || loadedDistance[farthestFirst[drop]] < wantedDistance[requests] + replaceMargin) {
                    fits = false;
                    break;
                }
                bytesAfter -= loadedBytes[farthestFirst[drop++]];
                countAfter--;
            }
            // The wanted masks are listed nearest first, so none of the others could take a place either.
            if (!fits) break;
            evicted = drop;
            count = countAfter + 1;
            bytes = bytesAfter + need;
            requests++;
        }
        return new Plan(requests, evicted == 0 ? new int[0] : Arrays.copyOf(farthestFirst, evicted));
    }

    private static int[] farthestFirst(double[] distance) {
        Integer[] order = new Integer[distance.length];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Double.compare(distance[b], distance[a]));
        int[] out = new int[order.length];
        for (int i = 0; i < out.length; i++) {
            out[i] = order[i];
        }
        return out;
    }

    private MaskCachePlan() {
    }
}
