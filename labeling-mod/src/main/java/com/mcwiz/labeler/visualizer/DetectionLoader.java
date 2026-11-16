package com.mcwiz.labeler.visualizer;

import com.google.gson.*;
import com.mcwiz.labeler.MCwizLabelerClient;
import net.minecraft.client.Minecraft;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class DetectionLoader {

    public record Detection(
            int minX, int minY, int minZ,
            int maxX, int maxY, int maxZ,
            int volume, float meanScore, float maxScore
    ) {
        public float normalizedScore(float maxObserved) {
            return Math.min(1.0f, meanScore / maxObserved);
        }
    }

    private static List<Detection> detections = Collections.emptyList();
    private static float maxObservedScore = 1.0f;

    public static List<Detection> getDetections() {
        return detections;
    }

    public static float getMaxObservedScore() {
        return maxObservedScore;
    }

    public static void loadFromWorld() {
        Minecraft client = Minecraft.getInstance();
        if (client.getSingleplayerServer() == null) return;

        Path worldDir = client.getSingleplayerServer().getWorldPath(net.minecraft.world.level.storage.LevelResource.ROOT);
        Path detectionsFile = worldDir.resolve("detections.json");

        if (!Files.exists(detectionsFile)) {
            MCwizLabelerClient.LOGGER.info("No detections.json found in world folder");
            detections = Collections.emptyList();
            return;
        }

        try {
            String content = Files.readString(detectionsFile);
            JsonObject root = JsonParser.parseString(content).getAsJsonObject();
            JsonArray arr = root.getAsJsonArray("detections");

            List<Detection> loaded = new ArrayList<>();
            float maxScore = 0;

            for (JsonElement elem : arr) {
                JsonObject obj = elem.getAsJsonObject();
                JsonArray min = obj.getAsJsonArray("min");
                JsonArray max = obj.getAsJsonArray("max");

                Detection d = new Detection(
                        min.get(0).getAsInt(), min.get(1).getAsInt(), min.get(2).getAsInt(),
                        max.get(0).getAsInt(), max.get(1).getAsInt(), max.get(2).getAsInt(),
                        obj.get("volume").getAsInt(),
                        obj.get("mean_score").getAsFloat(),
                        obj.get("max_score").getAsFloat()
                );
                loaded.add(d);
                maxScore = Math.max(maxScore, d.meanScore);
            }

            detections = loaded;
            maxObservedScore = maxScore > 0 ? maxScore : 1.0f;
            MCwizLabelerClient.LOGGER.info("Loaded {} detections (max score: {})", loaded.size(), maxScore);
        } catch (IOException | JsonSyntaxException e) {
            MCwizLabelerClient.LOGGER.error("Failed to load detections.json", e);
            detections = Collections.emptyList();
        }
    }
}