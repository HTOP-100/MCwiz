package com.mcwiz.labeler.paper;

import org.bukkit.World;
import org.bukkit.block.Block;

import java.util.Arrays;
import java.util.BitSet;

final class MaskState {
    private static final int MAX_MASK_VOLUME = 8_388_608;

    private int originX;
    private int originY;
    private int originZ;
    private int width;
    private int height;
    private int length;
    private BitSet mask;

    MaskState(int originX, int originY, int originZ, int width, int height, int length, boolean filled) {
        checkedVolume(width, height, length);
        this.originX = originX;
        this.originY = originY;
        this.originZ = originZ;
        this.width = width;
        this.height = height;
        this.length = length;
        this.mask = new BitSet(volume());
        if (filled) {
            this.mask.set(0, volume());
        }
    }

    static MaskState fromBytes(int originX, int originY, int originZ, int width, int height, int length, byte[] bytes) {
        MaskState state = new MaskState(originX, originY, originZ, width, height, length, false);
        BitSet restored = BitSet.valueOf(bytes);
        int volume = state.volume();
        if (restored.length() > volume) {
            restored.clear(volume, restored.length());
        }
        state.mask = restored;
        return state;
    }

    static MaskState fromPythonXyzBytes(int originX, int originY, int originZ, int width, int height, int length, byte[] bytes) {
        MaskState state = new MaskState(originX, originY, originZ, width, height, length, false);
        BitSet encoded = BitSet.valueOf(bytes);
        BitSet restored = new BitSet(state.volume());
        int yzPlane = height * length;
        for (int sourceIdx = encoded.nextSetBit(0); sourceIdx >= 0 && sourceIdx < state.volume(); sourceIdx = encoded.nextSetBit(sourceIdx + 1)) {
            int x = sourceIdx / yzPlane;
            int yAndZ = sourceIdx % yzPlane;
            int y = yAndZ / length;
            int z = yAndZ % length;
            if (x < width && y < height && z < length) {
                restored.set(index(x, y, z, width, length));
            }
        }
        state.mask = restored;
        return state;
    }

    int originX() { return originX; }
    int originY() { return originY; }
    int originZ() { return originZ; }
    int width() { return width; }
    int height() { return height; }
    int length() { return length; }
    int minX() { return originX; }
    int minY() { return originY; }
    int minZ() { return originZ; }
    int maxX() { return originX + width - 1; }
    int maxY() { return originY + height - 1; }
    int maxZ() { return originZ + length - 1; }
    int volume() { return width * height * length; }
    int includedCount() { return mask.cardinality(); }

    boolean isIncluded(int localX, int localY, int localZ) {
        if (localX < 0 || localX >= width || localY < 0 || localY >= height || localZ < 0 || localZ >= length) {
            return false;
        }
        return mask.get(index(localX, localY, localZ));
    }

    byte[] maskBytes() {
        return Arrays.copyOf(mask.toByteArray(), (volume() + 7) / 8);
    }

    int setBox(int x0, int y0, int z0, int x1, int y1, int z1, boolean included) {
        int minX = Math.max(Math.min(x0, x1), minX());
        int minY = Math.max(Math.min(y0, y1), minY());
        int minZ = Math.max(Math.min(z0, z1), minZ());
        int maxX = Math.min(Math.max(x0, x1), maxX());
        int maxY = Math.min(Math.max(y0, y1), maxY());
        int maxZ = Math.min(Math.max(z0, z1), maxZ());
        if (minX > maxX || minY > maxY || minZ > maxZ) return 0;

        int changed = 0;
        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    changed += setBlock(x, y, z, included);
                }
            }
        }
        return changed;
    }

    int setBlockType(World world, String blockKey, int x0, int y0, int z0, int x1, int y1, int z1, boolean included) {
        int minX = Math.max(Math.min(x0, x1), minX());
        int minY = Math.max(Math.min(y0, y1), minY());
        int minZ = Math.max(Math.min(z0, z1), minZ());
        int maxX = Math.min(Math.max(x0, x1), maxX());
        int maxY = Math.min(Math.max(y0, y1), maxY());
        int maxZ = Math.min(Math.max(z0, z1), maxZ());
        if (minX > maxX || minY > maxY || minZ > maxZ) return 0;

        int changed = 0;
        for (int y = minY; y <= maxY; y++) {
            for (int z = minZ; z <= maxZ; z++) {
                for (int x = minX; x <= maxX; x++) {
                    Block block = world.getBlockAt(x, y, z);
                    if (!block.getBlockData().getMaterial().getKey().toString().equals(blockKey)) continue;
                    changed += setBlock(x, y, z, included);
                }
            }
        }
        return changed;
    }

    int includeBlockExpanding(int x, int y, int z) {
        if (!contains(x, y, z)) {
            expandTo(x, y, z, x, y, z);
        }
        return setBlock(x, y, z, true);
    }

    int expandTo(int x0, int y0, int z0, int x1, int y1, int z1) {
        int newMinX = Math.min(minX(), Math.min(x0, x1));
        int newMinY = Math.min(minY(), Math.min(y0, y1));
        int newMinZ = Math.min(minZ(), Math.min(z0, z1));
        int newMaxX = Math.max(maxX(), Math.max(x0, x1));
        int newMaxY = Math.max(maxY(), Math.max(y0, y1));
        int newMaxZ = Math.max(maxZ(), Math.max(z0, z1));
        if (newMinX == minX() && newMinY == minY() && newMinZ == minZ()
                && newMaxX == maxX() && newMaxY == maxY() && newMaxZ == maxZ()) {
            return 0;
        }
        int oldVolume = volume();
        resize(newMinX, newMinY, newMinZ, newMaxX, newMaxY, newMaxZ);
        return volume() - oldVolume;
    }

    int unmaskFace(int x0, int y0, int z0, int x1, int y1, int z1) {
        int sx0 = Math.max(Math.min(x0, x1), minX());
        int sy0 = Math.max(Math.min(y0, y1), minY());
        int sz0 = Math.max(Math.min(z0, z1), minZ());
        int sx1 = Math.min(Math.max(x0, x1), maxX());
        int sy1 = Math.min(Math.max(y0, y1), maxY());
        int sz1 = Math.min(Math.max(z0, z1), maxZ());
        if (sx0 > sx1 || sy0 > sy1 || sz0 > sz1) {
            throw new IllegalArgumentException(fullFaceMessage());
        }

        int newMinX = minX(), newMinY = minY(), newMinZ = minZ();
        int newMaxX = maxX(), newMaxY = maxY(), newMaxZ = maxZ();
        boolean matched = false;

        if (covers(sy0, sy1, minY(), maxY()) && covers(sz0, sz1, minZ(), maxZ())) {
            if (sx0 == minX() && sx1 < maxX()) {
                newMinX = sx1 + 1;
                matched = true;
            } else if (sx1 == maxX() && sx0 > minX()) {
                newMaxX = sx0 - 1;
                matched = true;
            }
        }
        if (!matched && covers(sx0, sx1, minX(), maxX()) && covers(sz0, sz1, minZ(), maxZ())) {
            if (sy0 == minY() && sy1 < maxY()) {
                newMinY = sy1 + 1;
                matched = true;
            } else if (sy1 == maxY() && sy0 > minY()) {
                newMaxY = sy0 - 1;
                matched = true;
            }
        }
        if (!matched && covers(sx0, sx1, minX(), maxX()) && covers(sy0, sy1, minY(), maxY())) {
            if (sz0 == minZ() && sz1 < maxZ()) {
                newMinZ = sz1 + 1;
                matched = true;
            } else if (sz1 == maxZ() && sz0 > minZ()) {
                newMaxZ = sz0 - 1;
                matched = true;
            }
        }
        if (!matched) throw new IllegalArgumentException(fullFaceMessage());

        int oldIncluded = includedCount();
        resize(newMinX, newMinY, newMinZ, newMaxX, newMaxY, newMaxZ);
        return oldIncluded - includedCount();
    }

    String columnMaskJson() {
        StringBuilder runs = new StringBuilder();
        boolean firstRun = true;
        for (int z = 0; z < length; z++) {
            int runStart = -1;
            for (int x = 0; x < width; x++) {
                boolean includedColumn = false;
                for (int y = 0; y < height; y++) {
                    if (mask.get(index(x, y, z))) {
                        includedColumn = true;
                        break;
                    }
                }
                if (includedColumn && runStart < 0) {
                    runStart = x;
                } else if (!includedColumn && runStart >= 0) {
                    if (!firstRun) runs.append(',');
                    runs.append('[').append(z).append(',').append(runStart).append(',').append(x - 1).append(']');
                    firstRun = false;
                    runStart = -1;
                }
            }
            if (runStart >= 0) {
                if (!firstRun) runs.append(',');
                runs.append('[').append(z).append(',').append(runStart).append(',').append(width - 1).append(']');
                firstRun = false;
            }
        }
        return "{\"encoding\":\"xz_runs_v1\",\"width\":" + width + ",\"length\":" + length + ",\"runs\":[" + runs + "]}";
    }

    private int setBlock(int worldX, int worldY, int worldZ, boolean included) {
        if (!contains(worldX, worldY, worldZ)) return 0;
        int idx = index(worldX - originX, worldY - originY, worldZ - originZ);
        if (mask.get(idx) == included) return 0;
        mask.set(idx, included);
        return 1;
    }

    private boolean contains(int worldX, int worldY, int worldZ) {
        return worldX >= minX() && worldX <= maxX()
                && worldY >= minY() && worldY <= maxY()
                && worldZ >= minZ() && worldZ <= maxZ();
    }

    private void resize(int newMinX, int newMinY, int newMinZ, int newMaxX, int newMaxY, int newMaxZ) {
        int newWidth = newMaxX - newMinX + 1;
        int newHeight = newMaxY - newMinY + 1;
        int newLength = newMaxZ - newMinZ + 1;
        checkedVolume(newWidth, newHeight, newLength);
        BitSet oldMask = mask;
        int oldOriginX = originX;
        int oldOriginY = originY;
        int oldOriginZ = originZ;
        int oldWidth = width;
        int oldLength = length;
        BitSet newMask = new BitSet(newWidth * newHeight * newLength);

        for (int oldIdx = oldMask.nextSetBit(0); oldIdx >= 0; oldIdx = oldMask.nextSetBit(oldIdx + 1)) {
            int oldX = oldIdx % oldWidth;
            int oldYz = oldIdx / oldWidth;
            int oldZ = oldYz % oldLength;
            int oldY = oldYz / oldLength;
            int worldX = oldOriginX + oldX;
            int worldY = oldOriginY + oldY;
            int worldZ = oldOriginZ + oldZ;
            if (worldX < newMinX || worldX > newMaxX || worldY < newMinY || worldY > newMaxY
                    || worldZ < newMinZ || worldZ > newMaxZ) continue;
            int newX = worldX - newMinX;
            int newY = worldY - newMinY;
            int newZ = worldZ - newMinZ;
            newMask.set((newY * newLength + newZ) * newWidth + newX);
        }

        originX = newMinX;
        originY = newMinY;
        originZ = newMinZ;
        width = newWidth;
        height = newHeight;
        length = newLength;
        mask = newMask;
    }

    private int index(int x, int y, int z) {
        return index(x, y, z, width, length);
    }

    private static int index(int x, int y, int z, int width, int length) {
        return (y * length + z) * width + x;
    }

    private static boolean covers(int min, int max, int requiredMin, int requiredMax) {
        return min == requiredMin && max == requiredMax;
    }

    private static String fullFaceMessage() {
        return "Selection must cover a full face of the mask. Use O/client exclude for specific blocks.";
    }

    private static int checkedVolume(int width, int height, int length) {
        if (width <= 0 || height <= 0 || length <= 0) {
            throw new IllegalArgumentException("Mask dimensions must be positive");
        }
        long volume = (long) width * height * length;
        if (volume > MAX_MASK_VOLUME) {
            throw new IllegalArgumentException(
                    "Mask too large: " + volume + " blocks; max is " + MAX_MASK_VOLUME
            );
        }
        return (int) volume;
    }
}
