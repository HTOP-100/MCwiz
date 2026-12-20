package com.mcwiz.scan;

import java.io.IOException;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.IntFunction;

/**
 * The blocks of one chunk, as numbers of a {@link BlockTable}.
 *
 * <p>A section is 16 x 16 x 16 blocks in the game's own order, {@code (y * 16 + z) * 16 + x}. A
 * section of a single block keeps that block and no array; a section the chunk does not have is
 * air.
 */
public final class ChunkBlocks {
    /** Section Y of {@code sections[0]}: the bottom of the world divided by 16. */
    public final int minSection;
    private final char[][] sections;
    private final int[] uniform;
    private static final int UNREAD = -2;
    private IntFunction<char[]> loader;

    ChunkBlocks(int minSection, int count) {
        this.minSection = minSection;
        this.sections = new char[count][];
        this.uniform = new int[count];
        java.util.Arrays.fill(uniform, -1);
    }

    public int sectionCount() {
        return sections.length;
    }

    /** The blocks of a section, or null when it is uniform or absent. */
    public char[] section(int index) {
        load(index);
        return sections[index];
    }

    /** The block a section consists of, or -1 when it is absent or mixed. */
    public int uniform(int index) {
        load(index);
        return uniform[index];
    }

    public boolean isEmpty() {
        for (int i = 0; i < sections.length; i++) {
            load(i);
            if (sections[i] != null || uniform[i] >= 0) {
                return false;
            }
        }
        return true;
    }

    /** A chunk to be filled section by section, for a source other than a region file. */
    public static ChunkBlocks empty(int minSection, int count) {
        return new ChunkBlocks(minSection, count);
    }

    /** Decode only the sections reached by a rescan. The snapshot lives for one scan batch. */
    public static ChunkBlocks lazy(int minSection, int count, IntFunction<char[]> loader) {
        ChunkBlocks chunk = new ChunkBlocks(minSection, count);
        java.util.Arrays.fill(chunk.uniform, UNREAD);
        chunk.loader = loader;
        return chunk;
    }

    private void load(int index) {
        if (uniform[index] == UNREAD) set(index, loader.apply(index));
    }

    /** Sets the blocks of a section, in the order {@code (y * 16 + z) * 16 + x}; one block throughout is kept as such. */
    public void set(int index, char[] blocks) {
        char first = blocks[0];
        for (char block : blocks) {
            if (block != first) {
                setSection(index, blocks);
                return;
            }
        }
        setUniform(index, first);
    }

    void setUniform(int index, int id) {
        sections[index] = null;
        uniform[index] = id;
    }

    void setSection(int index, char[] blocks) {
        sections[index] = blocks;
        uniform[index] = -1;
    }

    /** The NBT entries a chunk is read for; everything else in it is skipped. */
    static final Nbt.Filter FILTER = (depth, name) -> {
        switch (depth) {
            case 0:
                return name.equals("sections") || name.equals("DataVersion") || name.equals("Status")
                        || name.equals("status");
            case 1:
                return name.equals("Y") || name.equals("block_states");
            case 2:
                return name.equals("palette") || name.equals("data");
            default:
                return true;
        }
    };

    /**
     * Reads the sections of a chunk between two heights; null for a chunk without blocks.
     *
     * <p>A palette entry comes in one of four forms. Until 26.2 it is a compound with
     * {@code Name} and {@code Properties}, every property listed. From 26.3 on it has {@code id}
     * and {@code properties} and leaves out what the default state has; a block in its default
     * state is a plain string, which a palette that also holds compounds wraps as a compound with
     * the single key {@code ""}. One file of an upgraded world can hold both, so the form is
     * decided entry by entry.
     *
     * @param nbt        the chunk, decompressed
     * @param minSection lowest section Y to keep
     * @param count      number of sections to keep
     */
    @SuppressWarnings("unchecked")
    static ChunkBlocks parse(byte[] nbt, BlockTable table, int minSection, int count) throws IOException {
        Map<String, Object> root = Nbt.read(nbt, FILTER);
        Object list = root.get("sections");
        if (!(list instanceof List)) {
            // A chunk nobody has loaded since 1.17 still has the old layout; it is not read.
            return null;
        }
        ChunkBlocks chunk = new ChunkBlocks(minSection, count);
        int airId = table.airId();
        for (Object item : (List<Object>) list) {
            if (!(item instanceof Map)) {
                continue;
            }
            Map<String, Object> section = (Map<String, Object>) item;
            Object y = section.get("Y");
            Object states = section.get("block_states");
            if (!(y instanceof Number) || !(states instanceof Map)) {
                continue;
            }
            int index = ((Number) y).intValue() - minSection;
            Object paletteNbt = ((Map<String, Object>) states).get("palette");
            if (index < 0 || index >= count || !(paletteNbt instanceof List) || ((List<Object>) paletteNbt).isEmpty()) {
                continue;
            }
            List<Object> entries = (List<Object>) paletteNbt;
            int[] palette = new int[entries.size()];
            for (int i = 0; i < palette.length; i++) {
                palette[i] = blockId(entries.get(i), table);
            }
            if (palette.length == 1) {
                chunk.setUniform(index, palette[0]);
                continue;
            }
            Object data = ((Map<String, Object>) states).get("data");
            long[] packed = data instanceof long[] ? (long[]) data : new long[0];
            int bits = Math.max(4, 32 - Integer.numberOfLeadingZeros(palette.length - 1));
            int perLong = 64 / bits;
            long mask = (1L << bits) - 1;
            char[] blocks = new char[4096];
            int position = 0;
            for (long word : packed) {
                for (int entry = 0; entry < perLong && position < 4096; entry++, position++) {
                    int local = (int) ((word >>> (entry * bits)) & mask);
                    blocks[position] = (char) (local < palette.length ? palette[local] : airId);
                }
            }
            for (; position < 4096; position++) {
                blocks[position] = (char) airId;
            }
            chunk.setSection(index, blocks);
        }
        return chunk.isEmpty() ? null : chunk;
    }

    @SuppressWarnings("unchecked")
    private static int blockId(Object entry, BlockTable table) {
        if (entry instanceof Map && ((Map<String, Object>) entry).size() == 1 && ((Map<String, Object>) entry).containsKey("")) {
            entry = ((Map<String, Object>) entry).get("");
        }
        if (entry instanceof String) {
            return table.id((String) entry, null, true);
        }
        if (entry instanceof Map) {
            Map<String, Object> compound = (Map<String, Object>) entry;
            if (compound.get("Name") instanceof String) {
                return table.id((String) compound.get("Name"), properties(compound.get("Properties")), false);
            }
            if (compound.get("id") instanceof String) {
                return table.id((String) compound.get("id"), properties(compound.get("properties")), true);
            }
        }
        return table.airId();
    }

    @SuppressWarnings("unchecked")
    private static Map<String, String> properties(Object nbt) {
        if (!(nbt instanceof Map)) {
            return null;
        }
        Map<String, String> properties = new HashMap<>();
        for (Map.Entry<String, Object> property : ((Map<String, Object>) nbt).entrySet()) {
            properties.put(property.getKey(), String.valueOf(property.getValue()));
        }
        return properties;
    }
}
