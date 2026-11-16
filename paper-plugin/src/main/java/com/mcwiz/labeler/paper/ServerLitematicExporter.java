package com.mcwiz.labeler.paper;

import org.bukkit.World;
import org.bukkit.block.Block;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.zip.GZIPOutputStream;

final class ServerLitematicExporter {
    private static final int MINECRAFT_DATA_VERSION = 4189;
    private static final int LITEMATIC_VERSION = 7;
    private static final String AIR = "minecraft:air";

    static Result export(World world, MaskState mask, String category, String description, Path outputFile) throws IOException {
        int width = mask.width();
        int height = mask.height();
        int length = mask.length();
        int volume = width * height * length;

        loadChunks(world, mask);

        List<String> palette = new ArrayList<>();
        Map<String, Integer> paletteMap = new LinkedHashMap<>();
        int[] blockData = new int[volume];
        boolean[] exportedNonAirColumns = new boolean[width * length];
        int totalNonAirBlocks = 0;

        for (int y = 0; y < height; y++) {
            int worldY = mask.originY() + y;
            for (int z = 0; z < length; z++) {
                int worldZ = mask.originZ() + z;
                for (int x = 0; x < width; x++) {
                    String state = AIR;
                    if (mask.isIncluded(x, y, z) && worldY >= world.getMinHeight() && worldY < world.getMaxHeight()) {
                        int worldX = mask.originX() + x;
                        Block block = world.getBlockAt(worldX, worldY, worldZ);
                        state = normalizeBlockState(block.getBlockData().getAsString());
                    }

                    if (!AIR.equals(state)) {
                        totalNonAirBlocks++;
                        exportedNonAirColumns[z * width + x] = true;
                    }

                    int paletteIndex = paletteMap.computeIfAbsent(state, key -> {
                        palette.add(key);
                        return palette.size() - 1;
                    });
                    blockData[(y * length + z) * width + x] = paletteIndex;
                }
            }
        }

        Files.createDirectories(outputFile.getParent());
        try (OutputStream file = Files.newOutputStream(outputFile);
             GZIPOutputStream gzip = new GZIPOutputStream(new BufferedOutputStream(file));
             DataOutputStream out = new DataOutputStream(gzip)) {
            writeRoot(out, palette, blockData, width, height, length, totalNonAirBlocks, category, description);
        }

        return new Result(totalNonAirBlocks, palette.size(), buildColumnMaskJson(exportedNonAirColumns, width, length));
    }

    private static void loadChunks(World world, MaskState mask) {
        int minChunkX = Math.floorDiv(mask.minX(), 16);
        int maxChunkX = Math.floorDiv(mask.maxX(), 16);
        int minChunkZ = Math.floorDiv(mask.minZ(), 16);
        int maxChunkZ = Math.floorDiv(mask.maxZ(), 16);
        for (int chunkZ = minChunkZ; chunkZ <= maxChunkZ; chunkZ++) {
            for (int chunkX = minChunkX; chunkX <= maxChunkX; chunkX++) {
                world.getChunkAt(chunkX, chunkZ);
            }
        }
    }

    private static void writeRoot(DataOutputStream out, List<String> palette, int[] blockData,
                                  int width, int height, int length, int totalNonAirBlocks,
                                  String category, String description) throws IOException {
        NbtWriter.writeRoot(out, root -> {
            root.intTag("MinecraftDataVersion", MINECRAFT_DATA_VERSION);
            root.intTag("Version", LITEMATIC_VERSION);
            root.compound("Metadata", metadata -> {
                long now = Instant.now().toEpochMilli();
                metadata.string("Name", category + "_" + now);
                metadata.longTag("TimeCreated", now);
                metadata.longTag("TimeModified", now);
                metadata.string("Author", "MCwiz Labeler");
                metadata.string("Description", description == null ? "" : description);
                metadata.string("MCwizCategory", category);
                if (description != null && !description.isEmpty()) {
                    metadata.string("MCwizDescription", description);
                }
                metadata.compound("EnclosingSize", size -> {
                    size.intTag("x", width);
                    size.intTag("y", height);
                    size.intTag("z", length);
                });
                metadata.intTag("RegionCount", 1);
                metadata.intTag("TotalBlocks", totalNonAirBlocks);
                metadata.intTag("TotalVolume", width * height * length);
            });
            root.compound("Regions", regions -> regions.compound("Main", region -> {
                region.compound("Size", size -> {
                    size.intTag("x", width);
                    size.intTag("y", height);
                    size.intTag("z", length);
                });
                region.compound("Position", position -> {
                    position.intTag("x", 0);
                    position.intTag("y", 0);
                    position.intTag("z", 0);
                });
                region.compoundList("BlockStatePalette", palette, ServerLitematicExporter::writePaletteEntry);
                region.longArray("BlockStates", packBlockData(blockData, palette.size()));
                region.emptyCompoundList("TileEntities");
                region.emptyCompoundList("Entities");
                region.emptyCompoundList("PendingBlockTicks");
                region.emptyCompoundList("PendingFluidTicks");
            }));
        });
    }

    private static void writePaletteEntry(NbtWriter writer, String state) throws IOException {
        ParsedState parsed = parseState(state);
        writer.string("Name", parsed.name());
        if (!parsed.properties().isEmpty()) {
            writer.compound("Properties", props -> {
                for (Map.Entry<String, String> entry : parsed.properties().entrySet()) {
                    props.string(entry.getKey(), entry.getValue());
                }
            });
        }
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

    private static String buildColumnMaskJson(boolean[] columns, int width, int length) {
        StringBuilder runs = new StringBuilder();
        boolean firstRun = true;
        for (int z = 0; z < length; z++) {
            int runStart = -1;
            for (int x = 0; x < width; x++) {
                boolean included = columns[z * width + x];
                if (included && runStart < 0) {
                    runStart = x;
                } else if (!included && runStart >= 0) {
                    if (!firstRun) runs.append(',');
                    runs.append('[').append(z).append(',').append(runStart).append(',').append(x - 1).append(']');
                    firstRun = false;
                    runStart = -1;
                }
            }
            if (runStart >= 0) {
                if (!firstRun) runs.append(',');
                runs.append('[').append(z).append(',').append(runStart).append(',').append(width - 1).append(']');
                firstRun = false;
            }
        }
        return "{\"encoding\":\"xz_runs_v1\",\"width\":" + width + ",\"length\":" + length + ",\"runs\":[" + runs + "]}";
    }

    private static String normalizeBlockState(String state) {
        if (state == null || state.isBlank()) {
            return AIR;
        }
        return state;
    }

    private static ParsedState parseState(String state) {
        int bracket = state.indexOf('[');
        if (bracket < 0 || !state.endsWith("]")) {
            return new ParsedState(state, Map.of());
        }

        String name = state.substring(0, bracket);
        String rawProperties = state.substring(bracket + 1, state.length() - 1);
        Map<String, String> properties = new LinkedHashMap<>();
        if (!rawProperties.isBlank()) {
            for (String property : rawProperties.split(",")) {
                int equals = property.indexOf('=');
                if (equals <= 0 || equals == property.length() - 1) continue;
                properties.put(property.substring(0, equals), property.substring(equals + 1));
            }
        }
        return new ParsedState(name, properties);
    }

    record Result(int totalNonAirBlocks, int paletteSize, String columnMaskJson) {
    }

    private record ParsedState(String name, Map<String, String> properties) {
    }

    private static final class NbtWriter {
        private static final int TAG_END = 0;
        private static final int TAG_INT = 3;
        private static final int TAG_LONG = 4;
        private static final int TAG_STRING = 8;
        private static final int TAG_LIST = 9;
        private static final int TAG_COMPOUND = 10;
        private static final int TAG_LONG_ARRAY = 12;

        private final DataOutputStream out;

        private NbtWriter(DataOutputStream out) {
            this.out = out;
        }

        static void writeRoot(DataOutputStream out, CompoundWriter writer) throws IOException {
            out.writeByte(TAG_COMPOUND);
            out.writeUTF("");
            NbtWriter root = new NbtWriter(out);
            writer.write(root);
            out.writeByte(TAG_END);
        }

        void intTag(String name, int value) throws IOException {
            named(TAG_INT, name);
            out.writeInt(value);
        }

        void longTag(String name, long value) throws IOException {
            named(TAG_LONG, name);
            out.writeLong(value);
        }

        void string(String name, String value) throws IOException {
            named(TAG_STRING, name);
            out.writeUTF(value == null ? "" : value);
        }

        void longArray(String name, long[] values) throws IOException {
            named(TAG_LONG_ARRAY, name);
            out.writeInt(values.length);
            for (long value : values) {
                out.writeLong(value);
            }
        }

        void compound(String name, CompoundWriter writer) throws IOException {
            named(TAG_COMPOUND, name);
            writer.write(this);
            out.writeByte(TAG_END);
        }

        <T> void compoundList(String name, List<T> entries, ListEntryWriter<T> writer) throws IOException {
            named(TAG_LIST, name);
            out.writeByte(TAG_COMPOUND);
            out.writeInt(entries.size());
            for (T entry : entries) {
                writer.write(this, entry);
                out.writeByte(TAG_END);
            }
        }

        void emptyCompoundList(String name) throws IOException {
            named(TAG_LIST, name);
            out.writeByte(TAG_COMPOUND);
            out.writeInt(0);
        }

        private void named(int type, String name) throws IOException {
            out.writeByte(type);
            out.writeUTF(name);
        }

        private interface CompoundWriter {
            void write(NbtWriter writer) throws IOException;
        }

        private interface ListEntryWriter<T> {
            void write(NbtWriter writer, T entry) throws IOException;
        }
    }

    private ServerLitematicExporter() {
    }
}
