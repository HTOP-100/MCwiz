package com.mcwiz.scan;

import java.io.IOException;

/** Where the scanner gets the blocks of a world from: its region files, or the running server. */
public interface BlockSource {
    /** Hint about the exact inclusive chunk rectangle of the next cut. */
    default void prefetch(int minX, int minZ, int maxX, int maxZ) { }

    /**
     * The blocks of a chunk, or null when the world has no such chunk.
     *
     * @throws IOException when the chunk exists and cannot be read now
     */
    ChunkBlocks chunk(int cx, int cz) throws IOException;
}
