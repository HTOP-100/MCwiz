package com.mcwiz.query;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.util.Collection;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Pattern;

/**
 * Turns the block names a person types into the material names the index holds.
 *
 * <p>The detector merges some blocks: every kind of planks is {@code wood_planks}, most colours of
 * wool are {@code wool}. The table that says which block is which material comes from the Python
 * side ({@code scripts/build_plugin_tables.py}), so the plugin repeats none of those rules. A name
 * can be a block ({@code oak_planks}), a material of the index ({@code wood_planks}), a group
 * ({@code #redstone}), or a pattern ({@code *brick*}).
 */
public final class Materials {
    private final Map<String, String> materialOfBlock = new HashMap<>();
    private final Map<String, Set<String>> groups = new HashMap<>();

    public Materials(Map<String, String> materialOfBlock, Map<String, ? extends Collection<String>> groups) {
        this.materialOfBlock.putAll(materialOfBlock);
        groups.forEach((name, members) -> this.groups.put(name, new TreeSet<>(members)));
    }

    /** The table shipped in the jar. */
    public static Materials load() throws IOException {
        try (InputStream in = Materials.class.getResourceAsStream("/mcwiz/materials.json")) {
            if (in == null) {
                throw new IOException("mcwiz/materials.json is missing from the jar");
            }
            try (Reader reader = new InputStreamReader(in, StandardCharsets.UTF_8)) {
                return parse(JsonParser.parseReader(reader).getAsJsonObject());
            }
        }
    }

    static Materials parse(JsonObject root) {
        Map<String, String> blocks = new HashMap<>();
        for (Map.Entry<String, JsonElement> entry : root.getAsJsonObject("blocks").entrySet()) {
            blocks.put(entry.getKey(), entry.getValue().getAsString());
        }
        Map<String, Set<String>> groups = new HashMap<>();
        for (Map.Entry<String, JsonElement> entry : root.getAsJsonObject("groups").entrySet()) {
            Set<String> members = new TreeSet<>();
            entry.getValue().getAsJsonArray().forEach(member -> members.add(member.getAsString()));
            groups.put(entry.getKey(), members);
        }
        return new Materials(blocks, groups);
    }

    public Set<String> groupNames() {
        return new TreeSet<>(groups.keySet());
    }

    /** Every name a person could type for a material, for tab completion. */
    public Set<String> knownNames() {
        Set<String> names = new TreeSet<>(materialOfBlock.keySet());
        names.addAll(materialOfBlock.values());
        return names;
    }

    /**
     * The materials a typed name stands for.
     *
     * @return the materials, possibly none when the name is known but stands for nothing here
     * @throws IllegalArgumentException when the name is no block, material, group, or pattern
     */
    public Set<String> resolve(String typed, Collection<String> materialsOfIndex) {
        String name = typed.toLowerCase(Locale.ROOT);
        if (name.startsWith("minecraft:")) {
            name = name.substring("minecraft:".length());
        }
        Set<String> found = new LinkedHashSet<>();
        if (name.startsWith("#")) {
            Set<String> members = groups.get(name.substring(1));
            if (members == null) {
                throw new IllegalArgumentException(
                        "Unknown group '" + typed + "'. Groups: #" + String.join(", #", groupNames()));
            }
            found.addAll(members);
            return found;
        }
        if (name.contains("*")) {
            Pattern pattern = Pattern.compile(Pattern.quote(name).replace("*", "\\E.*\\Q"));
            for (String material : materialsOfIndex) {
                if (pattern.matcher(material).matches()) {
                    found.add(material);
                }
            }
            for (Map.Entry<String, String> entry : materialOfBlock.entrySet()) {
                if (pattern.matcher(entry.getKey()).matches()) {
                    found.add(entry.getValue());
                }
            }
            return found;
        }
        String material = materialOfBlock.get(name);
        boolean known = material != null || materialOfBlock.containsValue(name) || materialsOfIndex.contains(name);
        if (!known) {
            throw new IllegalArgumentException("Unknown block '" + typed + "'");
        }
        if (material != null) {
            found.add(material);
        }
        found.add(name);
        return found;
    }
}
