package com.mcwiz.labeler.paper;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.logging.Logger;

final class RawMaskCache {
    private static final String FORMAT = "mcwiz_raw_mask_cache_v1";
    private static final String STORAGE = "region-bundle";
    private static final byte[] REGION_MAGIC = new byte[]{'M', 'C', 'R', 'M', 'R', 'G', '1', 0};
    private static final int REGION_VERSION = 1;
    private static final int CHUNKS_PER_REGION = 32;
    private static final int REGION_HEADER_BYTES = 88;
    private static final int REGION_INDEX_ENTRY_BYTES = 36;
    private static final int REGION_INDEX_ENTRIES = CHUNKS_PER_REGION * CHUNKS_PER_REGION;
    private static final int MAX_COMPRESSED_TILE_BYTES = 1_048_576;

    private final Path cacheDir;
    private final int maxCachedTiles;
    private final int maxCachedRegionIndexes;
    private final Logger logger;
    private final Map<TileKey, RawMaskTile> tileCache;
    private final Map<RegionKey, RegionIndex> regionIndexCache;
    private Manifest manifest;

    RawMaskCache(Path cacheDir, int maxCachedTiles, Logger logger) {
        this.cacheDir = cacheDir;
        this.maxCachedTiles = Math.max(0, maxCachedTiles);
        this.maxCachedRegionIndexes = Math.max(64, Math.max(1, this.maxCachedTiles / 8));
        this.logger = logger;
        this.tileCache = new LinkedHashMap<>(64, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<TileKey, RawMaskTile> eldest) {
                return RawMaskCache.this.maxCachedTiles > 0 && size() > RawMaskCache.this.maxCachedTiles;
            }
        };
        this.regionIndexCache = new LinkedHashMap<>(64, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<RegionKey, RegionIndex> eldest) {
                return size() > RawMaskCache.this.maxCachedRegionIndexes;
            }
        };
        loadManifest();
    }

    boolean available() {
        return manifest != null;
    }

    String cacheVersion() {
        return manifest == null ? "" : manifest.cacheVersion();
    }

    String mode() {
        return manifest == null ? "" : manifest.mode();
    }

    int yMin() {
        return manifest == null ? 0 : manifest.yMin();
    }

    int yCount() {
        return manifest == null ? 0 : manifest.yCount();
    }

    RawMaskTile loadTile(int chunkX, int chunkZ) throws IOException {
        if (manifest == null) {
            return RawMaskTile.missing("", "", chunkX, chunkZ, 0, 0);
        }

        TileKey key = new TileKey(chunkX, chunkZ);
        synchronized (tileCache) {
            RawMaskTile cached = tileCache.get(key);
            if (cached != null) {
                return cached;
            }
        }

        RawMaskTile tile;
        int regionX = Math.floorDiv(chunkX, CHUNKS_PER_REGION);
        int regionZ = Math.floorDiv(chunkZ, CHUNKS_PER_REGION);
        RegionIndex region = loadRegionIndex(regionX, regionZ);
        if (region == null) {
            tile = RawMaskTile.missing(manifest.cacheVersion(), manifest.mode(), chunkX, chunkZ, manifest.yMin(), manifest.yCount());
        } else {
            int localCx = Math.floorMod(chunkX, CHUNKS_PER_REGION);
            int localCz = Math.floorMod(chunkZ, CHUNKS_PER_REGION);
            TileEntry entry = region.entry(localCx, localCz);
            tile = entry.present()
                    ? readTilePayload(region, entry)
                    : RawMaskTile.missing(manifest.cacheVersion(), manifest.mode(), chunkX, chunkZ, manifest.yMin(), manifest.yCount());
        }

        synchronized (tileCache) {
            tileCache.put(key, tile);
        }
        return tile;
    }

    int cachedTileCount() {
        synchronized (tileCache) {
            return tileCache.size();
        }
    }

    Path cacheDir() {
        return cacheDir;
    }

    private void loadManifest() {
        Path manifestPath = cacheDir.resolve("manifest.json");
        if (!Files.isRegularFile(manifestPath)) {
            logger.info("MCwiz raw mask cache disabled; manifest not found at " + manifestPath);
            manifest = null;
            return;
        }

        try {
            JsonObject root = JsonParser.parseString(Files.readString(manifestPath)).getAsJsonObject();
            String format = requireString(root, "format");
            if (!FORMAT.equals(format)) {
                throw new IllegalArgumentException("Unsupported raw mask cache format: " + format);
            }
            String storage = optionalString(root, "storage");
            if (!STORAGE.equals(storage)) {
                throw new IllegalArgumentException("Unsupported raw mask cache storage: " + storage);
            }
            manifest = new Manifest(
                    requireString(root, "cache_version"),
                    requireString(root, "mode"),
                    requireInt(root, "y_min"),
                    requireInt(root, "y_count"));
            logger.info("Loaded MCwiz raw mask cache " + manifest.cacheVersion()
                    + " mode=" + manifest.mode()
                    + " y=" + manifest.yMin() + ".." + (manifest.yMin() + manifest.yCount() - 1)
                    + " from " + cacheDir);
        } catch (Exception e) {
            manifest = null;
            logger.warning("Could not load MCwiz raw mask cache manifest from " + manifestPath + ": " + e.getMessage());
        }
    }

    private RegionIndex loadRegionIndex(int regionX, int regionZ) throws IOException {
        RegionKey key = new RegionKey(regionX, regionZ);
        synchronized (regionIndexCache) {
            RegionIndex cached = regionIndexCache.get(key);
            if (cached != null) {
                return cached;
            }
        }

        Path path = regionPath(regionX, regionZ);
        if (!Files.isRegularFile(path)) {
            return null;
        }
        RegionIndex region = readRegionIndex(path, regionX, regionZ);
        synchronized (regionIndexCache) {
            regionIndexCache.put(key, region);
        }
        return region;
    }

    private Path regionPath(int regionX, int regionZ) {
        return cacheDir
                .resolve("regions")
                .resolve("r." + regionX + "." + regionZ + ".mcrmaskregion");
    }

    private RegionIndex readRegionIndex(Path path, int requestedRegionX, int requestedRegionZ) throws IOException {
        try (RandomAccessFile file = new RandomAccessFile(path.toFile(), "r")) {
            long fileLength = file.length();
            if (fileLength < REGION_HEADER_BYTES + (long) REGION_INDEX_ENTRY_BYTES * REGION_INDEX_ENTRIES) {
                throw new IOException("Raw mask region bundle is truncated");
            }

            byte[] magic = new byte[8];
            file.readFully(magic);
            if (!Arrays.equals(magic, REGION_MAGIC)) {
                throw new IOException("Bad raw mask region magic");
            }

            int version = file.readInt();
            int regionX = file.readInt();
            int regionZ = file.readInt();
            int yMin = file.readInt();
            int yCount = file.readInt();
            int tileCount = file.readInt();
            long includedVoxels = file.readLong();
            long indexOffset = file.readLong();
            long payloadOffset = file.readLong();
            byte[] modeBytes = new byte[32];
            file.readFully(modeBytes);
            String mode = decodePaddedAscii(modeBytes);

            if (version != REGION_VERSION) {
                throw new IOException("Unsupported raw mask region version: " + version);
            }
            if (regionX != requestedRegionX || regionZ != requestedRegionZ) {
                throw new IOException("Raw mask region coordinate mismatch");
            }
            if (yMin != manifest.yMin() || yCount != manifest.yCount() || !mode.equals(manifest.mode())) {
                throw new IOException("Raw mask region metadata mismatch");
            }
            if (tileCount < 0 || includedVoxels < 0) {
                throw new IOException("Invalid raw mask region counts");
            }
            long minPayloadOffset = indexOffset + (long) REGION_INDEX_ENTRY_BYTES * REGION_INDEX_ENTRIES;
            if (indexOffset < REGION_HEADER_BYTES || payloadOffset < minPayloadOffset || payloadOffset > fileLength) {
                throw new IOException("Invalid raw mask region offsets");
            }

            TileEntry[] entries = new TileEntry[REGION_INDEX_ENTRIES];
            file.seek(indexOffset);
            for (int localCx = 0; localCx < CHUNKS_PER_REGION; localCx++) {
                for (int localCz = 0; localCz < CHUNKS_PER_REGION; localCz++) {
                    int index = index(localCx, localCz);
                    boolean present = file.readUnsignedByte() != 0;
                    file.skipBytes(3);
                    int chunkX = file.readInt();
                    int chunkZ = file.readInt();
                    int included = file.readInt();
                    int uncompressedBytes = file.readInt();
                    long offset = file.readLong();
                    long length = file.readLong();
                    int expectedChunkX = regionX * CHUNKS_PER_REGION + localCx;
                    int expectedChunkZ = regionZ * CHUNKS_PER_REGION + localCz;
                    if (chunkX != expectedChunkX || chunkZ != expectedChunkZ) {
                        throw new IOException("Raw mask region index coordinate mismatch");
                    }
                    if (present) {
                        if (included <= 0 || uncompressedBytes <= 0 || length <= 0
                                || length > MAX_COMPRESSED_TILE_BYTES
                                || offset < payloadOffset
                                || offset + length > fileLength) {
                            throw new IOException("Invalid raw mask region tile entry");
                        }
                    }
                    entries[index] = new TileEntry(
                            present,
                            chunkX,
                            chunkZ,
                            included,
                            uncompressedBytes,
                            offset,
                            length);
                }
            }

            return new RegionIndex(path, regionX, regionZ, entries);
        }
    }

    private RawMaskTile readTilePayload(RegionIndex region, TileEntry entry) throws IOException {
        if (entry.length() > Integer.MAX_VALUE || entry.length() > MAX_COMPRESSED_TILE_BYTES) {
            throw new IOException("Raw mask tile payload is too large");
        }

        byte[] compressed = new byte[(int) entry.length()];
        try (RandomAccessFile file = new RandomAccessFile(region.path().toFile(), "r")) {
            file.seek(entry.offset());
            file.readFully(compressed);
        }

        return new RawMaskTile(
                manifest.cacheVersion(),
                manifest.mode(),
                entry.chunkX(),
                entry.chunkZ(),
                manifest.yMin(),
                manifest.yCount(),
                true,
                entry.includedCount(),
                entry.uncompressedBytes(),
                compressed);
    }

    private static int index(int localCx, int localCz) {
        return localCx * CHUNKS_PER_REGION + localCz;
    }

    private static String decodePaddedAscii(byte[] bytes) {
        int length = 0;
        while (length < bytes.length && bytes[length] != 0) {
            length++;
        }
        return new String(bytes, 0, length, StandardCharsets.US_ASCII);
    }

    private static String requireString(JsonObject obj, String key) {
        String value = optionalString(obj, key);
        if (value == null) {
            throw new IllegalArgumentException("Missing string: " + key);
        }
        return value;
    }

    private static String optionalString(JsonObject obj, String key) {
        JsonElement element = obj.get(key);
        if (element == null || element.isJsonNull() || !element.isJsonPrimitive()) {
            return null;
        }
        return element.getAsString();
    }

    private static int requireInt(JsonObject obj, String key) {
        if (!obj.has(key) || !obj.get(key).isJsonPrimitive()) {
            throw new IllegalArgumentException("Missing number: " + key);
        }
        return obj.get(key).getAsInt();
    }

    private record TileKey(int chunkX, int chunkZ) {
    }

    private record RegionKey(int regionX, int regionZ) {
    }

    private record RegionIndex(Path path, int regionX, int regionZ, TileEntry[] entries) {
        TileEntry entry(int localCx, int localCz) {
            return entries[index(localCx, localCz)];
        }
    }

    private record TileEntry(
            boolean present,
            int chunkX,
            int chunkZ,
            int includedCount,
            int uncompressedBytes,
            long offset,
            long length) {
    }

    private record Manifest(String cacheVersion, String mode, int yMin, int yCount) {
    }
}
