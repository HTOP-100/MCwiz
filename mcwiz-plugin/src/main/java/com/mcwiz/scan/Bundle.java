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
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * A bundle: the two models with the settings they are served with, as
 * {@code mcwiz-data export-plugin-bundle} writes it.
 *
 * <p>The name of a bundle goes into the index with every column stack read by it, so that a
 * stack read by other models can be told apart and read again.
 */
public final class Bundle {
    public static final String FORMAT = "mcwiz_bundle_v1";

    public final Path dir;
    public final String name;
    public final int yMin;
    public final int yMax;

    public final Path bevModel;
    public final int channels;
    public final int windows;
    public final float threshold;
    public final int minArea;
    public final boolean overlap;
    public final float overlapGate;
    public final int smoothSize;
    public final int worldMinY;
    public final int worldMaxY;

    public final Path voxelModel;
    public final int margin;
    public final String[] vocab;
    public final int airKind;
    public final int otherKind;
    public final int outsideKind;
    public final int[] rareKinds;
    public final int spilloverRounds;
    public final int minObjectVoxels;
    public final Path tables;
    /** What the index stores beside the name: the settings, for a person reading the file. */
    public final String details;

    private Bundle(Path dir, JsonObject json) {
        this.dir = dir;
        String format = json.get("format").getAsString();
        if (!FORMAT.equals(format)) {
            throw new IllegalArgumentException("Bundle format '" + format + "', this plugin reads " + FORMAT);
        }
        name = json.get("name").getAsString();
        yMin = json.get("y_min").getAsInt();
        yMax = json.get("y_max").getAsInt();
        JsonObject bev = json.getAsJsonObject("bev");
        bevModel = dir.resolve(bev.get("model").getAsString());
        channels = bev.get("channels").getAsInt();
        windows = bev.get("windows").getAsInt();
        threshold = bev.get("threshold").getAsFloat();
        minArea = bev.get("min_area").getAsInt();
        overlap = bev.get("overlap").getAsBoolean();
        overlapGate = bev.get("overlap_gate").getAsFloat();
        smoothSize = bev.get("smooth_size").getAsInt();
        worldMinY = bev.get("world_min_y").getAsInt();
        worldMaxY = bev.get("world_max_y").getAsInt();
        if (bev.get("tile").getAsInt() != 64 || bev.get("window_height").getAsInt() != 64) {
            throw new IllegalArgumentException("This plugin serves first-stage tiles of 64 x 64 x 64 only");
        }
        JsonObject voxel = json.getAsJsonObject("voxel");
        voxelModel = dir.resolve(voxel.get("model").getAsString());
        margin = voxel.get("margin").getAsInt();
        if (voxel.get("core").getAsInt() != 64) {
            throw new IllegalArgumentException("This plugin serves second-stage tiles with a core of 64 only");
        }
        JsonArray names = voxel.getAsJsonArray("vocab");
        vocab = new String[names.size()];
        for (int i = 0; i < vocab.length; i++) {
            vocab[i] = names.get(i).getAsString();
        }
        airKind = voxel.get("air_index").getAsInt();
        otherKind = voxel.get("other_index").getAsInt();
        outsideKind = voxel.get("outside_index").getAsInt();
        JsonArray rare = voxel.getAsJsonArray("rare_kinds");
        rareKinds = new int[rare.size()];
        for (int i = 0; i < rareKinds.length; i++) {
            rareKinds[i] = rare.get(i).getAsInt();
        }
        spilloverRounds = voxel.get("spillover_rounds").getAsInt();
        minObjectVoxels = voxel.get("min_object_voxels").getAsInt();
        tables = dir.resolve(json.get("tables").getAsString());

        Map<String, Object> shown = new LinkedHashMap<>();
        shown.put("bev_model", bev.get("source").getAsString());
        shown.put("voxel_model", voxel.get("source").getAsString());
        shown.put("threshold", threshold);
        shown.put("min_area", minArea);
        shown.put("overlap", overlap);
        shown.put("overlap_gate", overlapGate);
        shown.put("spillover_rounds", spilloverRounds);
        JsonObject out = new JsonObject();
        for (Map.Entry<String, Object> entry : shown.entrySet()) {
            Object value = entry.getValue();
            if (value instanceof Boolean) {
                out.addProperty(entry.getKey(), (Boolean) value);
            } else if (value instanceof Number) {
                out.addProperty(entry.getKey(), (Number) value);
            } else {
                out.addProperty(entry.getKey(), String.valueOf(value));
            }
        }
        JsonElement aliases = voxel.get("kind_aliases");
        if (aliases != null) {
            out.add("kind_aliases", aliases);
        }
        details = out.toString();
    }

    /** Reads {@code bundle.json} of a bundle directory. */
    public static Bundle load(Path dir) throws IOException {
        try (Reader reader = Files.newBufferedReader(dir.resolve("bundle.json"), StandardCharsets.UTF_8)) {
            return new Bundle(dir, JsonParser.parseReader(reader).getAsJsonObject());
        }
    }

    public BlockTable blockTable() throws IOException {
        return BlockTable.load(tables, otherKind, rareKinds, vocab.length);
    }

    /** Height of the bottom of a Y window. */
    public int windowY(int window) {
        return yMin + window * 64;
    }
}
