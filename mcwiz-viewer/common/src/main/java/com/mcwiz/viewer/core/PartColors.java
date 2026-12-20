package com.mcwiz.viewer.core;

import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Gives every object a colour, the same for all its parts, that is easy to tell from its neighbours.
 *
 * <p>An object keeps the colour it was first given, also after its parts were unloaded, so nothing on screen
 * changes colour while the player moves. An object that arrives chooses among the colours its neighbours have left;
 * two objects are neighbours when they have parts in the same tile or in tiles that touch. The class has no
 * Minecraft dependencies, so it can be tested on its own.
 */
public final class PartColors {
    public record Color(float r, float g, float b, float a) {
    }

    // Two turns around the hue wheel. Rotating the indices changes the overlay without reassigning masks.
    private static final Color[] PALETTE = {
            tint(0xFF6575), tint(0xFF9948), tint(0xFADA42), tint(0xB1ED52),
            tint(0x50E689), tint(0x33E2BA), tint(0x39D9F0), tint(0x49ACFF),
            tint(0x7488FF), tint(0xA57BFF), tint(0xDD76FF), tint(0xFF70BE),
            tint(0xE94463), tint(0xF4763D), tint(0xE4BB29), tint(0x85CB41),
            tint(0x2FCC79), tint(0x17BDA6), tint(0x23B3D9), tint(0x3287EE),
            tint(0x6066E5), tint(0x8858EB), tint(0xC352DE), tint(0xEA479D)
    };

    private static Color tint(int rgb) {
        return new Color((rgb >>> 16) / 255f, ((rgb >>> 8) & 255) / 255f, (rgb & 255) / 255f, 0.56f);
    }

    /** Perceptual distance between every two palette colours. */
    private static final double[][] PALETTE_DISTANCE = paletteDistances();
    /** Objects remembered, in sight or not. Beyond this many the ones out of sight are forgotten. */
    private static final int MAX_REMEMBERED = 20_000;

    private int paletteShift;
    private final Map<Long, Integer> colorOf = new HashMap<>();
    /**
     * Takes note of the parts the server listed. Objects seen for the first time get their colour here, the
     * largest first, so that the choice does not depend on the order of the rows.
     */
    public void update(Collection<OverlayProtocol.IndexRow> rows) {
        Map<Long, Integer> sizeOfFresh = new HashMap<>();
        Map<Long, List<Long>> tilesOf = new HashMap<>();
        for (OverlayProtocol.IndexRow row : rows) {
            long id = row.key().objectId();
            tilesOf.computeIfAbsent(id, key -> new ArrayList<>())
                    .add(tileKey(row.key().tx(), row.key().ty(), row.key().tz()));
            if (!colorOf.containsKey(id)) sizeOfFresh.put(id, row.objectVoxels());
        }
        if (colorOf.size() + sizeOfFresh.size() > MAX_REMEMBERED) {
            colorOf.keySet().retainAll(tilesOf.keySet());
        }
        // A 24-bit colour set per tile keeps neighbour checks bounded in dense cities.
        Map<Long, Integer> occupied = new HashMap<>();
        for (Map.Entry<Long, List<Long>> entry : tilesOf.entrySet()) {
            Integer colour = colorOf.get(entry.getKey());
            if (colour != null) occupy(occupied, entry.getValue(), colour);
        }
        List<Long> fresh = new ArrayList<>(sizeOfFresh.keySet());
        fresh.sort((a, b) -> {
            int bySize = Integer.compare(sizeOfFresh.get(b), sizeOfFresh.get(a));
            return bySize != 0 ? bySize : Long.compare(a, b);
        });
        for (long id : fresh) {
            int taken = 0;
            for (long tile : tilesOf.get(id)) {
                taken |= neighbours(occupied, tile);
            }
            int start = preferredIndex(id);
            int best = start;
            double bestScore = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < PALETTE.length; i++) {
                int candidate = (start + i * 7) % PALETTE.length;
                double minDistance = 10.0;
                for (int other = 0; other < PALETTE.length; other++) {
                    if ((taken & (1 << other)) != 0) minDistance = Math.min(minDistance, PALETTE_DISTANCE[candidate][other]);
                }
                // Accept the first clear contrast instead of always choosing the same two extremes.
                if (minDistance > bestScore) {
                    bestScore = minDistance;
                    best = candidate;
                }
                if (bestScore >= 0.16) break;
            }
            colorOf.put(id, best);
            occupy(occupied, tilesOf.get(id), best);
        }
    }

    public Color of(long objectId) {
        Integer index = colorOf.get(objectId);
        return PALETTE[((index != null ? index : preferredIndex(objectId)) + paletteShift) % PALETTE.length];
    }

    public int paletteShift() {
        return paletteShift;
    }

    public void setPaletteShift(int shift) {
        paletteShift = Math.floorMod(shift, PALETTE.length);
    }

    public void nextPalette() {
        setPaletteShift(paletteShift + 5);
    }

    /** Forgets every colour, for another server or world. */
    public void reset() {
        colorOf.clear();
    }

    private static void occupy(Map<Long, Integer> occupied, List<Long> tiles, int colour) {
        for (long tile : tiles) occupied.merge(tile, 1 << colour, (a, b) -> a | b);
    }

    private static int neighbours(Map<Long, Integer> occupied, long tile) {
        int taken = 0;
        int tx = (int) (tile >> 40);
        int ty = (int) ((tile >> 32) & 0xFF);
        int tz = (int) (tile << 32 >> 32);
        for (int dx = -1; dx <= 1; dx++) {
            for (int dy = -1; dy <= 1; dy++) {
                for (int dz = -1; dz <= 1; dz++) {
                    taken |= occupied.getOrDefault(tileKey(tx + dx, ty + dy, tz + dz), 0);
                }
            }
        }
        return taken;
    }

    /** 24 bits of tx, 8 of ty, 32 of tz: far more than a world has tiles. */
    static long tileKey(int tx, int ty, int tz) {
        return ((long) tx << 40) | ((long) (ty & 0xFF) << 32) | (tz & 0xFFFFFFFFL);
    }

    private static int preferredIndex(long objectId) {
        // Mix adjacent numeric object IDs before reducing to 24 choices.
        int h = Long.hashCode(objectId);
        h = (h ^ (h >>> 16)) * 0x7feb352d;
        h = (h ^ (h >>> 15)) * 0x846ca68b;
        return Math.floorMod(h ^ (h >>> 16), PALETTE.length);
    }

    private static double[][] paletteDistances() {
        int count = PALETTE.length;
        double[][] lab = new double[count][];
        for (int i = 0; i < count; i++) {
            lab[i] = oklab(PALETTE[i].r(), PALETTE[i].g(), PALETTE[i].b());
        }
        double[][] distance = new double[count][count];
        for (int i = 0; i < count; i++) {
            for (int j = 0; j < count; j++) {
                double dl = lab[i][0] - lab[j][0];
                double da = lab[i][1] - lab[j][1];
                double db = lab[i][2] - lab[j][2];
                distance[i][j] = Math.sqrt(dl * dl + da * da + db * db);
            }
        }
        return distance;
    }

    private static double[] oklab(float r, float g, float b) {
        double lr = linear(r);
        double lg = linear(g);
        double lb = linear(b);
        double l = Math.cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
        double m = Math.cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
        double s = Math.cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6300000547 * lb);
        return new double[]{
                0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
                1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
                0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
        };
    }

    private static double linear(float value) {
        return value <= 0.04045 ? value / 12.92 : Math.pow((value + 0.055) / 1.055, 2.4);
    }
}
