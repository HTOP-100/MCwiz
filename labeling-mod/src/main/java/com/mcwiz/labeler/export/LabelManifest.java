package com.mcwiz.labeler.export;

import com.google.gson.*;
import com.mcwiz.labeler.MCwizLabelerClient;
import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import org.jetbrains.annotations.Nullable;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;

public class LabelManifest {
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();

    public static void addEntry(
            String category, String filename,
            BlockPos origin, int width, int height, int length,
            @Nullable String description,
            @Nullable JsonObject columnMask) throws IOException {

        Path manifestPath = getManifestPath();
        JsonArray manifest;

        if (Files.exists(manifestPath)) {
            String content = Files.readString(manifestPath);
            manifest = JsonParser.parseString(content).getAsJsonArray();
        } else {
            manifest = new JsonArray();
            Files.createDirectories(manifestPath.getParent());
        }

        JsonObject entry = new JsonObject();
        entry.addProperty("file", category + "/" + filename);
        entry.addProperty("category", category);
        entry.addProperty("timestamp", Instant.now().toString());

        JsonObject dims = new JsonObject();
        dims.addProperty("width", width);
        dims.addProperty("height", height);
        dims.addProperty("length", length);
        entry.add("dimensions", dims);

        JsonObject originObj = new JsonObject();
        originObj.addProperty("x", origin.getX());
        originObj.addProperty("y", origin.getY());
        originObj.addProperty("z", origin.getZ());
        entry.add("origin", originObj);

        if (description != null && !description.isEmpty()) {
            entry.addProperty("description", description);
        }
        if (columnMask != null) {
            entry.add("column_mask", columnMask);
        }

        manifest.add(entry);
        Files.writeString(manifestPath, GSON.toJson(manifest));
    }

    private static Path getManifestPath() {
        Path gameDir = Minecraft.getInstance().gameDirectory.toPath();
        return gameDir.resolve("labeled_data").resolve("labels.json");
    }
}
