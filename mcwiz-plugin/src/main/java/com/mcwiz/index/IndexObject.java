package com.mcwiz.index;

/**
 * One object of the index: player voxels that hang together.
 *
 * @param voxels    how many blocks it holds
 * @param tiles     how many 64-block tiles it reaches into
 * @param firstSeen unix seconds of the scan that first found it
 * @param updatedAt unix seconds of the last scan that found it changed
 */
public record IndexObject(
        long id,
        int worldId,
        String world,
        int voxels,
        int tiles,
        int minX, int minY, int minZ,
        int maxX, int maxY, int maxZ,
        double centreX, double centreY, double centreZ,
        long firstSeen,
        long updatedAt) {

    public int sizeX() {
        return maxX - minX + 1;
    }

    public int sizeY() {
        return maxY - minY + 1;
    }

    public int sizeZ() {
        return maxZ - minZ + 1;
    }

    /** Horizontal distance from a point to the object's box, 0 inside it. */
    public double distanceTo(double x, double z) {
        double dx = Math.max(Math.max(minX - x, 0), x - (maxX + 1));
        double dz = Math.max(Math.max(minZ - z, 0), z - (maxZ + 1));
        return Math.sqrt(dx * dx + dz * dz);
    }
}
