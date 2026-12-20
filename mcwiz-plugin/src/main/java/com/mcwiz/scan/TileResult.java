package com.mcwiz.scan;

import java.util.BitSet;

/** What the two stages say about one tile; the row the index keeps for it. */
public final class TileResult {
    public final int tx;
    public final int ty;
    public final int tz;
    /** Whether the second stage looked at the tile. */
    public boolean judged;
    /** Columns the first stage marked, bit {@code x * 64 + z}; null for none. */
    public BitSet marked;
    /** Blocks the second stage calls a player's, bit {@code (x * 64 + y) * 64 + z}; null for none. */
    public BitSet player;
    /** Kind index of every set bit of {@link #player}, in bit order. */
    public int[] kinds;
    /** The bits of {@link #player} that are blocks no world generates; null for none. */
    public BitSet rare;

    public TileResult(int tx, int ty, int tz) {
        this.tx = tx;
        this.ty = ty;
        this.tz = tz;
    }

    public int playerVoxels() {
        return player == null ? 0 : player.cardinality();
    }

    public boolean isEmpty() {
        return (marked == null || marked.isEmpty()) && (player == null || player.isEmpty());
    }
}
