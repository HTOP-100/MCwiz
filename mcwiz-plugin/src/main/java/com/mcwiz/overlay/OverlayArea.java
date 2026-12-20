package com.mcwiz.overlay;

/**
 * Which tiles lie within a radius of a player, and how far they are.
 *
 * <p>Distances are measured from the player to the box of a tile, 0 inside it, the way the viewer measures them
 * ({@code OverlayPart.boxDistanceSq}): a tile {@code tx} spans {@code tx * 64 .. tx * 64 + 64}, both ends included.
 * Whether a tile is within the radius goes by the horizontal distance alone, so that a snapshot holds every height.
 */
public final class OverlayArea {
    private static final int TILE = OverlayProtocol.TILE;

    /** A rectangle of tile columns, both ends included. */
    public record TileRange(int txMin, int txMax, int tzMin, int tzMax) {
        public int columns() {
            return (txMax - txMin + 1) * (tzMax - tzMin + 1);
        }
    }

    private OverlayArea() {
    }

    /** The smallest rectangle of tile columns that holds every tile within {@code radius} of (x, z), horizontally. */
    public static TileRange range(double x, double z, int radius) {
        int r = Math.max(radius, 0);
        return new TileRange(low(x, r), high(x, r), low(z, r), high(z, r));
    }

    // A tile t is within reach along one axis when t * 64 <= v + r and t * 64 + 64 >= v - r.
    private static int low(double v, int r) {
        return (int) Math.ceil((v - r) / TILE) - 1;
    }

    private static int high(double v, int r) {
        return (int) Math.floor((v + r) / TILE);
    }

    /** Squared horizontal distance from (x, z) to the square of the tile column (tx, tz), 0 inside it. */
    public static double horizontalDistanceSq(int tx, int tz, double x, double z) {
        double dx = gap((long) tx * TILE, x);
        double dz = gap((long) tz * TILE, z);
        return dx * dx + dz * dz;
    }

    /** Vertical distance from height y to the tile ty of a world whose tiles start at yMin, 0 inside it. */
    public static double verticalDistance(int ty, int yMin, double y) {
        return gap(yMin + (long) ty * TILE, y);
    }

    private static double gap(long low, double v) {
        if (v < low) {
            return low - v;
        }
        return v > low + TILE ? v - (low + TILE) : 0;
    }

    /** Whether the tile column (tx, tz) lies within {@code radius} blocks of (x, z), horizontally. */
    public static boolean within(int tx, int tz, double x, double z, int radius) {
        return horizontalDistanceSq(tx, tz, x, z) <= (double) radius * radius;
    }
}
