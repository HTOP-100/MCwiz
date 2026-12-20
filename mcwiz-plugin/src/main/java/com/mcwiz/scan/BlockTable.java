package com.mcwiz.scan;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * What the detector needs to know about a block, by a small number per distinct block.
 *
 * <p>The Python side names a block by a key: the block id with some variants merged
 * ({@code oak_planks} is {@code wood_planks}) and its properties without the volatile ones
 * ({@code waterlogged}, {@code powered}, ...). Two blocks with the same key are the same block to
 * both models. This class gives every key a number, the way the Python palette does, and answers
 * by that number: is it air, which groups and count planes of the first stage it belongs to, and
 * which kind the second stage reads it as.
 *
 * <p>None of the naming rules are written here. They come as a table, {@code block_tables.json} of
 * the bundle, made by the Python side from the game's own block list.
 */
public final class BlockTable {
    /** Kind of a block the table does not know: "other", which the model reads as "no world generates this". */
    private final int otherKind;
    private final int otherPlane;
    private final int planes;
    private final int groups;
    private final Set<String> ignored = new HashSet<>();
    private final Map<String, JsonObject> blocks = new HashMap<>();
    private final Map<String, Map<String, String>> defaults = new HashMap<>();

    private final Map<String, Integer> idOfKey = new HashMap<>();
    private boolean[] air = new boolean[1024];
    private int[] groupBits = new int[1024];
    private int[] materialPlane = new int[1024];
    private int[] shapePlane = new int[1024];
    private int[] kind = new int[1024];
    private int count;
    private final int airId;
    private final boolean[] rareKind;

    private BlockTable(JsonObject tables, int otherKind, boolean[] rareKind) {
        this.otherKind = otherKind;
        this.rareKind = rareKind;
        this.otherPlane = tables.get("other_plane").getAsInt();
        this.planes = tables.get("planes").getAsInt();
        this.groups = tables.getAsJsonArray("groups").size();
        tables.getAsJsonArray("ignored_properties").forEach(name -> ignored.add(name.getAsString()));
        for (Map.Entry<String, JsonElement> entry : tables.getAsJsonObject("blocks").entrySet()) {
            blocks.put(entry.getKey(), entry.getValue().getAsJsonObject());
        }
        for (Map.Entry<String, JsonElement> entry : tables.getAsJsonObject("default_states").entrySet()) {
            Map<String, String> properties = new HashMap<>();
            for (Map.Entry<String, JsonElement> property : entry.getValue().getAsJsonObject().entrySet()) {
                properties.put(property.getKey(), property.getValue().getAsString());
            }
            defaults.put(entry.getKey(), properties);
        }
        this.airId = id("minecraft:air", null, false);
    }

    /**
     * @param tablesFile {@code block_tables.json} of a bundle
     * @param otherKind  kind index of a block the vocabulary does not have
     * @param rareKinds  kind indices of the blocks no world generates
     * @param kinds      size of the vocabulary
     */
    public static BlockTable load(Path tablesFile, int otherKind, int[] rareKinds, int kinds) throws IOException {
        try (Reader reader = Files.newBufferedReader(tablesFile, StandardCharsets.UTF_8)) {
            return read(reader, otherKind, rareKinds, kinds);
        }
    }

    public static BlockTable read(Reader reader, int otherKind, int[] rareKinds, int kinds) {
        boolean[] rare = new boolean[kinds];
        for (int kind : rareKinds) {
            rare[kind] = true;
        }
        return new BlockTable(JsonParser.parseReader(reader).getAsJsonObject(), otherKind, rare);
    }

    /**
     * The number of a block state.
     *
     * @param name       block id, with or without the {@code minecraft:} namespace
     * @param properties its properties, or null for none
     * @param elided     true when the state comes from a 26.3 chunk, which leaves out the
     *                   properties of a default state: they are put back from the table
     */
    public synchronized int id(String name, Map<String, String> properties, boolean elided) {
        String base = name.startsWith("minecraft:") ? name.substring("minecraft:".length()) : name;
        JsonObject block = blocks.get(base);
        TreeMap<String, String> kept = new TreeMap<>();
        if (elided) {
            Map<String, String> standard = defaults.get(base);
            if (standard != null) {
                kept.putAll(standard);
            }
        }
        if (properties != null) {
            kept.putAll(properties);
        }
        kept.keySet().removeAll(ignored);
        String grouped = block != null && block.has("g") ? block.get("g").getAsString() : base;
        StringBuilder key = new StringBuilder(grouped);
        if (!kept.isEmpty()) {
            key.append('[');
            boolean first = true;
            for (Map.Entry<String, String> property : kept.entrySet()) {
                if (!first) {
                    key.append(',');
                }
                key.append(property.getKey()).append('=').append(property.getValue());
                first = false;
            }
            key.append(']');
        }
        Integer known = idOfKey.get(key.toString());
        if (known != null) {
            return known;
        }
        if (count >= Character.MAX_VALUE) {
            // Sections store a block in 16 bits. No world comes near this many distinct blocks;
            // one that does has the surplus read as the last block that got a number.
            return count - 1;
        }
        int id = count++;
        if (id >= air.length) {
            int size = air.length * 2;
            air = Arrays.copyOf(air, size);
            groupBits = Arrays.copyOf(groupBits, size);
            materialPlane = Arrays.copyOf(materialPlane, size);
            shapePlane = Arrays.copyOf(shapePlane, size);
            kind = Arrays.copyOf(kind, size);
        }
        if (block == null) {
            // A block of a mod or of a game version newer than the table.
            materialPlane[id] = otherPlane;
            shapePlane[id] = -1;
            kind[id] = otherKind;
        } else {
            air[id] = block.has("a") && block.get("a").getAsBoolean();
            JsonArray bev = block.getAsJsonArray("b");
            groupBits[id] = bev.get(0).getAsInt();
            materialPlane[id] = bev.get(1).getAsInt();
            shapePlane[id] = bev.get(2).getAsInt();
            kind[id] = kindOf(block.get("k"), kept);
        }
        idOfKey.put(key.toString(), id);
        return id;
    }

    private static int kindOf(JsonElement spec, Map<String, String> properties) {
        if (spec.isJsonPrimitive()) {
            return spec.getAsInt();
        }
        JsonObject byState = spec.getAsJsonObject();
        StringBuilder values = new StringBuilder();
        for (JsonElement property : byState.getAsJsonArray("props")) {
            if (values.length() > 0) {
                values.append(',');
            }
            String value = properties.get(property.getAsString());
            values.append(value == null ? "" : value);
        }
        JsonElement found = byState.getAsJsonObject("values").get(values.toString());
        return found != null ? found.getAsInt() : byState.get("default").getAsInt();
    }

    public int airId() {
        return airId;
    }

    /** How many block states have a number so far; numbers run from 0 to this. */
    public synchronized int size() {
        return count;
    }

    /** Number of count planes of the first stage: materials, "other", shapes. */
    public int planes() {
        return planes;
    }

    public int groups() {
        return groups;
    }

    /** A view of the tables as they are now, for a pass over a tile without locking per block. */
    public synchronized Snapshot snapshot() {
        boolean[] rare = new boolean[count];
        for (int id = 0; id < count; id++) {
            rare[id] = kind[id] < rareKind.length && rareKind[kind[id]];
        }
        return new Snapshot(Arrays.copyOf(air, count), Arrays.copyOf(groupBits, count),
                Arrays.copyOf(materialPlane, count), Arrays.copyOf(shapePlane, count), Arrays.copyOf(kind, count), rare);
    }

    /** The tables by block number, frozen at the moment they were asked for. */
    public static final class Snapshot {
        public final boolean[] air;
        public final int[] groupBits;
        public final int[] materialPlane;
        public final int[] shapePlane;
        public final int[] kind;
        /** Whether the block is one no world generates. */
        public final boolean[] rare;

        Snapshot(boolean[] air, int[] groupBits, int[] materialPlane, int[] shapePlane, int[] kind, boolean[] rare) {
            this.rare = rare;
            this.air = air;
            this.groupBits = groupBits;
            this.materialPlane = materialPlane;
            this.shapePlane = shapePlane;
            this.kind = kind;
        }
    }
}
