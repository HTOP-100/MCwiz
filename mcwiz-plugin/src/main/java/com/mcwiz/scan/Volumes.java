package com.mcwiz.scan;

import java.io.IOException;
import java.util.Arrays;

/** Cuts boxes of blocks out of a world. */
final class Volumes {
    /** In a cut volume: a place the world has nothing to say about, as opposed to air. */
    static final int OUTSIDE = -1;

    private Volumes() {
    }

    /**
     * Fills {@code out} with the block numbers of a box, in the order {@code (x * sy + y) * sz + z}.
     *
     * <p>What a missing chunk is read as depends on the stage. The first stage takes it for air.
     * The second stage, which reads a margin around its tile, takes it for air inside the region
     * of the tile and for {@link #OUTSIDE} beyond it, and heights the world does not have for
     * {@link #OUTSIDE} too: that is how its tiles were cut in training.
     *
     * @param homeRx    region of the tile the box is cut for; only used with {@code beyondIsOutside}
     * @param beyondIsOutside whether missing chunks of other regions and heights beyond the world are
     *                  {@link #OUTSIDE} instead of air
     */
    static void cut(BlockSource source, int x0, int y0, int z0, int sx, int sy, int sz, int[] out, int airId,
                    int yMin, int yMax, boolean beyondIsOutside, int homeRx, int homeRz) throws IOException {
        Arrays.fill(out, 0, sx * sy * sz, airId);
        int yLow = Math.max(y0, yMin), yHigh = Math.min(y0 + sy, yMax);
        if (beyondIsOutside) {
            for (int x = 0; x < sx; x++) {
                int column = x * sy * sz;
                if (y0 < yLow) {
                    Arrays.fill(out, column, column + (yLow - y0) * sz, OUTSIDE);
                }
                if (yHigh < y0 + sy) {
                    Arrays.fill(out, column + Math.max(yHigh - y0, 0) * sz, column + sy * sz, OUTSIDE);
                }
            }
        }
        if (yLow >= yHigh) {
            return;
        }
        source.prefetch(x0 >> 4, z0 >> 4, (x0 + sx - 1) >> 4, (z0 + sz - 1) >> 4);
        for (int cx = x0 >> 4; cx <= (x0 + sx - 1) >> 4; cx++) {
            for (int cz = z0 >> 4; cz <= (z0 + sz - 1) >> 4; cz++) {
                ChunkBlocks chunk = source.chunk(cx, cz);
                int xFrom = Math.max(x0, cx << 4), xTo = Math.min(x0 + sx, (cx << 4) + 16);
                int zFrom = Math.max(z0, cz << 4), zTo = Math.min(z0 + sz, (cz << 4) + 16);
                if (chunk == null) {
                    if (beyondIsOutside && ((cx >> 5) != homeRx || (cz >> 5) != homeRz)) {
                        for (int x = xFrom; x < xTo; x++) {
                            for (int y = yLow; y < yHigh; y++) {
                                int row = ((x - x0) * sy + (y - y0)) * sz;
                                Arrays.fill(out, row + zFrom - z0, row + zTo - z0, OUTSIDE);
                            }
                        }
                    }
                    continue;
                }
                for (int section = yLow >> 4; section <= (yHigh - 1) >> 4; section++) {
                    int index = section - chunk.minSection;
                    if (index < 0 || index >= chunk.sectionCount()) {
                        continue;
                    }
                    int yFrom = Math.max(yLow, section << 4), yTo = Math.min(yHigh, (section << 4) + 16);
                    char[] blocks = chunk.section(index);
                    int uniform = chunk.uniform(index);
                    if (blocks == null) {
                        if (uniform >= 0 && uniform != airId) {
                            for (int x = xFrom; x < xTo; x++) {
                                for (int y = yFrom; y < yTo; y++) {
                                    int row = ((x - x0) * sy + (y - y0)) * sz;
                                    Arrays.fill(out, row + zFrom - z0, row + zTo - z0, uniform);
                                }
                            }
                        }
                        continue;
                    }
                    for (int y = yFrom; y < yTo; y++) {
                        for (int z = zFrom; z < zTo; z++) {
                            int from = (((y & 15) << 4) | (z & 15)) << 4;
                            for (int x = xFrom; x < xTo; x++) {
                                out[((x - x0) * sy + (y - y0)) * sz + (z - z0)] = blocks[from | (x & 15)];
                            }
                        }
                    }
                }
            }
        }
    }
}
