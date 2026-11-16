package com.mcwiz.labeler.export;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.mcwiz.labeler.MCwizLabelerClient;
import com.mcwiz.labeler.selection.SelectionManager;
import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import net.minecraft.nbt.*;
import net.minecraft.network.chat.Component;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.Property;
import org.jetbrains.annotations.Nullable;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.*;

public class SchematicExporter {

    public static void exportSelection(String category, @Nullable String description) {
        Minecraft client = Minecraft.getInstance();
        if (client.level == null || client.player == null) return;

        SelectionManager sel = MCwizLabelerClient.SELECTION;
        if (!sel.hasExportVolume()) return;

        boolean masked = sel.hasMask();
        BlockPos min = sel.getExportMin();
        int width = sel.getExportWidth();
        int height = sel.getExportHeight();
        int length = sel.getExportLength();

        Level level = client.level;

        List<BlockState> palette = new ArrayList<>();
        Map<BlockState, Integer> paletteMap = new HashMap<>();
        int[] blockData = new int[width * height * length];
        boolean[] exportedNonAirColumns = masked ? new boolean[width * length] : null;
        int totalNonAirBlocks = 0;

        for (int y = 0; y < height; y++) {
            for (int z = 0; z < length; z++) {
                for (int x = 0; x < width; x++) {
                    BlockPos worldPos = new BlockPos(min.getX() + x, min.getY() + y, min.getZ() + z);
                    BlockState state = masked && !sel.isMaskIncluded(x, y, z)
                            ? Blocks.AIR.defaultBlockState()
                            : level.getBlockState(worldPos);
                    if (!state.isAir()) {
                        totalNonAirBlocks++;
                        if (exportedNonAirColumns != null) {
                            exportedNonAirColumns[z * width + x] = true;
                        }
                    }

                    int paletteIdx = paletteMap.computeIfAbsent(state, s -> {
                        palette.add(s);
                        return palette.size() - 1;
                    });

                    int index = (y * length + z) * width + x;
                    blockData[index] = paletteIdx;
                }
            }
        }

        CompoundTag root = buildLitematicNbt(
                palette, blockData, width, height, length, totalNonAirBlocks, category, description);

        String timestamp = String.valueOf(Instant.now().toEpochMilli());
        Path outputDir = getOutputDir(category);
        Path outputFile = outputDir.resolve(timestamp + ".litematic");

        try {
            Files.createDirectories(outputDir);
            NbtIo.writeCompressed(root, outputFile);
            LabelManifest.addEntry(category, outputFile.getFileName().toString(),
                    min, width, height, length, description,
                    masked ? buildColumnMask(exportedNonAirColumns, width, length) : null);
            client.player.displayClientMessage(
                    Component.literal("Exported: " + category + "/" + outputFile.getFileName()), false);
        } catch (IOException e) {
            MCwizLabelerClient.LOGGER.error("Failed to export schematic", e);
            client.player.displayClientMessage(
                    Component.literal("Export failed: " + e.getMessage()), false);
        }

        sel.clear();
    }

    private static CompoundTag buildLitematicNbt(
            List<BlockState> palette, int[] blockData,
            int width, int height, int length, int totalNonAirBlocks,
            String category, @Nullable String description) {

        CompoundTag root = new CompoundTag();
        root.putInt("MinecraftDataVersion", 4189);
        root.putInt("Version", 7);

        CompoundTag metadata = new CompoundTag();
        metadata.putString("Name", category + "_" + Instant.now().toEpochMilli());
        metadata.putLong("TimeCreated", Instant.now().toEpochMilli());
        metadata.putString("MCwizCategory", category);
        if (description != null) {
            metadata.putString("MCwizDescription", description);
        }
        CompoundTag enclosingSize = new CompoundTag();
        enclosingSize.putInt("x", width);
        enclosingSize.putInt("y", height);
        enclosingSize.putInt("z", length);
        metadata.put("EnclosingSize", enclosingSize);
        metadata.putInt("TotalBlocks", totalNonAirBlocks);
        metadata.putInt("TotalVolume", width * height * length);
        root.put("Metadata", metadata);

        CompoundTag regions = new CompoundTag();
        CompoundTag region = new CompoundTag();

        CompoundTag size = new CompoundTag();
        size.putInt("x", width);
        size.putInt("y", height);
        size.putInt("z", length);
        region.put("Size", size);

        CompoundTag position = new CompoundTag();
        position.putInt("x", 0);
        position.putInt("y", 0);
        position.putInt("z", 0);
        region.put("Position", position);

        ListTag paletteTag = new ListTag();
        for (BlockState state : palette) {
            CompoundTag entry = new CompoundTag();
            entry.putString("Name", state.getBlock().builtInRegistryHolder().key().location().toString());
            if (!state.getValues().isEmpty()) {
                CompoundTag props = new CompoundTag();
                for (Map.Entry<Property<?>, Comparable<?>> prop : state.getValues().entrySet()) {
                    props.putString(prop.getKey().getName(), prop.getValue().toString());
                }
                entry.put("Properties", props);
            }
            paletteTag.add(entry);
        }
        region.put("BlockStatePalette", paletteTag);

        long[] packedBlocks = packBlockData(blockData, palette.size());
        region.putLongArray("BlockStates", packedBlocks);

        region.put("TileEntities", new ListTag());
        region.put("Entities", new ListTag());
        region.put("PendingBlockTicks", new ListTag());
        region.put("PendingFluidTicks", new ListTag());

        regions.put("Main", region);
        root.put("Regions", regions);

        return root;
    }

    private static long[] packBlockData(int[] blockData, int paletteSize) {
        int bitsPerBlock = Math.max(2, Integer.SIZE - Integer.numberOfLeadingZeros(paletteSize - 1));
        int totalBits = blockData.length * bitsPerBlock;
        int longCount = (totalBits + 63) / 64;
        long[] longs = new long[longCount];

        for (int i = 0; i < blockData.length; i++) {
            long value = blockData[i] & ((1L << bitsPerBlock) - 1);
            int bitPos = i * bitsPerBlock;
            int longIdx = bitPos / 64;
            int bitIdx = bitPos % 64;

            longs[longIdx] |= value << bitIdx;
            if (bitIdx + bitsPerBlock > 64 && longIdx + 1 < longCount) {
                longs[longIdx + 1] |= value >> (64 - bitIdx);
            }
        }
        return longs;
    }

    private static Path getOutputDir(String category) {
        Path gameDir = Minecraft.getInstance().gameDirectory.toPath();
        return gameDir.resolve("labeled_data").resolve(category);
    }

    private static JsonObject buildColumnMask(boolean[] columns, int width, int length) {
        JsonObject mask = new JsonObject();
        mask.addProperty("encoding", "xz_runs_v1");
        mask.addProperty("width", width);
        mask.addProperty("length", length);

        JsonArray runArray = new JsonArray();
        for (int z = 0; z < length; z++) {
            int runStart = -1;
            for (int x = 0; x < width; x++) {
                boolean included = columns[z * width + x];
                if (included && runStart < 0) {
                    runStart = x;
                } else if (!included && runStart >= 0) {
                    JsonArray row = new JsonArray();
                    row.add(z);
                    row.add(runStart);
                    row.add(x - 1);
                    runArray.add(row);
                    runStart = -1;
                }
            }
            if (runStart >= 0) {
                JsonArray row = new JsonArray();
                row.add(z);
                row.add(runStart);
                row.add(width - 1);
                runArray.add(row);
            }
        }
        mask.add("runs", runArray);
        return mask;
    }
}
