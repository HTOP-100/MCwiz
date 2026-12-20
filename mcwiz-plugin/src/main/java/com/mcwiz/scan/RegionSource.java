package com.mcwiz.scan;

import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * The blocks of a world as its region files hold them, with the chunks read last kept in memory.
 *
 * <p>A chunk takes up to 200 KB once it is unpacked (8 KB per section that holds more than one
 * block), so the number of chunks kept is what bounds the memory of a scan.
 */
public final class RegionSource implements BlockSource {
    private static final ChunkBlocks ABSENT = new ChunkBlocks(0, 0);

    private final RegionFiles files;
    private final BlockTable table;
    private final int minSection;
    private final int sections;
    private volatile boolean lenient;
    private final Map<Long, ChunkBlocks> cache;
    private long unreadable;
    private volatile Live live;

    /** The chunks a running server holds in memory, which are newer than their copy in the file. */
    public interface Live {
        default void prefetch(int cx, int cz) { }

        /** The blocks of a chunk as the server has them now, or null when it does not hold the chunk. */
        ChunkBlocks chunk(int cx, int cz) throws IOException;
    }

    /** Lets chunks the server holds in memory be read from there instead of from the file. */
    public void live(Live live) {
        this.live = live;
    }

    /**
     * @param lenient true to take a chunk that cannot be read for an absent one, as a scan of a
     *                world at rest does; false to pass the error on, as a scan of a running
     *                server must, where it means "being written, come back later"
     */
    public RegionSource(RegionFiles files, BlockTable table, int yMin, int yMax, int cachedChunks, boolean lenient) {
        this.files = files;
        this.table = table;
        this.minSection = yMin >> 4;
        this.sections = (yMax - yMin) >> 4;
        this.lenient = lenient;
        this.cache = new LinkedHashMap<>(cachedChunks * 2, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<Long, ChunkBlocks> eldest) {
                return size() > cachedChunks;
            }
        };
    }

    /** Whether a chunk that cannot be read is taken for an absent one from now on. */
    public void lenient(boolean lenient) {
        this.lenient = lenient;
    }

    public RegionFiles files() {
        return files;
    }

    /** Chunks that exist and could not be read, taken for absent. */
    public synchronized long unreadableChunks() {
        return unreadable;
    }

    @Override
    public synchronized void prefetch(int minX, int minZ, int maxX, int maxZ) {
        Live server = live;
        if (server == null) return;
        for (int x = minX; x <= maxX; x++) {
            for (int z = minZ; z <= maxZ; z++) {
                if (!cache.containsKey(((long) x << 32) ^ (z & 0xFFFFFFFFL))) server.prefetch(x, z);
            }
        }
    }

    @Override
    public synchronized ChunkBlocks chunk(int cx, int cz) throws IOException {
        long key = ((long) cx << 32) ^ (cz & 0xFFFFFFFFL);
        ChunkBlocks cached = cache.get(key);
        if (cached != null) {
            return cached == ABSENT ? null : cached;
        }
        ChunkBlocks chunk = null;
        Live server = live;
        if (server != null) {
            chunk = server.chunk(cx, cz);
            if (chunk != null) {
                cache.put(key, chunk);
                return chunk;
            }
        }
        try {
            byte[] nbt = files.chunk(cx, cz);
            if (nbt != null) {
                chunk = ChunkBlocks.parse(nbt, table, minSection, sections);
            }
        } catch (IOException | RuntimeException e) {
            if (!lenient) {
                throw e instanceof IOException ? (IOException) e : new IOException("Chunk " + cx + "," + cz + " is damaged", e);
            }
            unreadable++;
        }
        cache.put(key, chunk == null ? ABSENT : chunk);
        return chunk;
    }

    /** Forgets a chunk, so that the next read takes it from the file again. */
    public synchronized void forget(int cx, int cz) {
        cache.remove(((long) cx << 32) ^ (cz & 0xFFFFFFFFL));
    }

    public synchronized void clear() {
        cache.clear();
    }
}
