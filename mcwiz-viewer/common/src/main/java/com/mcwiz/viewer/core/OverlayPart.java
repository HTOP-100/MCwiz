package com.mcwiz.viewer.core;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.BitSet;
import java.util.zip.InflaterInputStream;

/**
 * The voxels of one object inside one tile, as the plugin's index stores them.
 *
 * <p>Bit {@code ((x * 64) + y) * 64 + z} is the voxel at the local coordinates x, y, z of the tile. The origin is
 * the tile's lowest corner in the world.
 */
public final class OverlayPart {
    private static final int TILE = OverlayProtocol.TILE;

    /** Reports whether a 16x16 world chunk is currently loaded on the client. */
    @FunctionalInterface
    public interface ChunkCheck {
        boolean isLoaded(int chunkX, int chunkZ);
    }

    private final OverlayProtocol.PartKey key;
    private final int originX;
    private final int originY;
    private final int originZ;
    private final int voxels;
    private final int objectVoxels;
    private final int occupiedChunks;
    private final BitSet bits;

    public OverlayPart(OverlayProtocol.PartKey key, int yMin, int objectVoxels, BitSet bits) {
        this.key = key;
        this.originX = key.tx() * TILE;
        this.originY = yMin + key.ty() * TILE;
        this.originZ = key.tz() * TILE;
        this.objectVoxels = objectVoxels;
        this.bits = bits;
        this.voxels = bits.cardinality();
        this.occupiedChunks = computeOccupiedChunks(bits);
    }

    private static int computeOccupiedChunks(BitSet bits) {
        int mask = 0;
        for (int bit = bits.nextSetBit(0); bit >= 0; bit = bits.nextSetBit(bit + 1)) {
            // bit = ((x * 64) + y) * 64 + z -> dx = x / 16 = bit >> 16, dz = z / 16 = (bit >> 4) & 3
            int dx = (bit >> 16) & 3;
            int dz = (bit >> 4) & 3;
            mask |= 1 << (dx * 4 + dz);
            if (mask == 0xFFFF) break;
        }
        return mask;
    }

    /** Reads a mask as the server sends it: the packed bits, deflated with zlib. */
    public static BitSet inflate(byte[] deflated) throws IOException {
        try (InflaterInputStream in = new InflaterInputStream(new ByteArrayInputStream(deflated));
             ByteArrayOutputStream out = new ByteArrayOutputStream(OverlayProtocol.TILE_BYTES)) {
            byte[] buffer = new byte[8192];
            int read;
            while ((read = in.read(buffer)) >= 0) {
                out.write(buffer, 0, read);
                if (out.size() > OverlayProtocol.TILE_BYTES) {
                    throw new IOException("a part mask is larger than a tile");
                }
            }
            return BitSet.valueOf(out.toByteArray());
        }
    }

    public static int bitIndex(int x, int y, int z) {
        return ((x * TILE) + y) * TILE + z;
    }

    public OverlayProtocol.PartKey key() {
        return key;
    }

    public long objectId() {
        return key.objectId();
    }

    public int originX() {
        return originX;
    }

    public int originY() {
        return originY;
    }

    public int originZ() {
        return originZ;
    }

    /** Blocks of this part. */
    public int voxels() {
        return voxels;
    }

    /** Blocks of the whole object, as the server counted them. */
    public int objectVoxels() {
        return objectVoxels;
    }

    /** What the mask takes in memory, in bytes. */
    public int memoryBytes() {
        return bits.size() / 8;
    }

    /** Local coordinates; anything outside the tile is empty. */
    public boolean hasLocal(int x, int y, int z) {
        if (x < 0 || x >= TILE || y < 0 || y >= TILE || z < 0 || z >= TILE) return false;
        return bits.get(bitIndex(x, y, z));
    }

    public boolean hasWorld(int x, int y, int z) {
        return hasLocal(x - originX, y - originY, z - originZ);
    }

    /** Bit {@code dx * 4 + dz} is set when this part has at least one voxel in chunk {@code (tx * 4 + dx, tz * 4 + dz)}. */
    public int occupiedChunkMask() {
        return occupiedChunks;
    }

    /** True when every 16x16 chunk containing at least one voxel of this part is loaded. */
    public boolean allOccupiedChunksLoaded(ChunkCheck chunks) {
        if (occupiedChunks == 0) return false;
        int baseCx = key.tx() * 4;
        int baseCz = key.tz() * 4;
        int remaining = occupiedChunks;
        while (remaining != 0) {
            int bit = Integer.numberOfTrailingZeros(remaining);
            remaining &= remaining - 1;
            if (!chunks.isLoaded(baseCx + (bit >> 2), baseCz + (bit & 3))) {
                return false;
            }
        }
        return true;
    }

    /** True when at least one 16x16 chunk containing voxels of this part passes {@code chunks}. */
    public boolean anyOccupiedChunkLoaded(ChunkCheck chunks) {
        if (occupiedChunks == 0) return false;
        int baseCx = key.tx() * 4;
        int baseCz = key.tz() * 4;
        int remaining = occupiedChunks;
        while (remaining != 0) {
            int bit = Integer.numberOfTrailingZeros(remaining);
            remaining &= remaining - 1;
            if (chunks.isLoaded(baseCx + (bit >> 2), baseCz + (bit & 3))) {
                return true;
            }
        }
        return false;
    }

    /** Squared distance in blocks from a point to the tile's box, zero inside it. */
    public double distanceSq(double x, double y, double z) {
        return boxDistanceSq(originX, originY, originZ, x, y, z);
    }

    static double boxDistanceSq(int originX, int originY, int originZ, double x, double y, double z) {
        double dy = y - Math.max(originY, Math.min(originY + TILE, y));
        return horizontalDistanceSq(originX, originZ, x, z) + dy * dy;
    }

    /** The server uses a horizontal radius. A tall object should keep its top and its base. */
    static double horizontalDistanceSq(int originX, int originZ, double x, double z) {
        double dx = x - Math.max(originX, Math.min(originX + TILE, x));
        double dz = z - Math.max(originZ, Math.min(originZ + TILE, z));
        return dx * dx + dz * dz;
    }
}
