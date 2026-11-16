package com.mcwiz.labeler.rawmask;

import com.mcwiz.labeler.collab.CollaborationClient;
import com.mcwiz.labeler.collab.CollaborationProtocol;
import net.minecraft.client.Minecraft;
import net.minecraft.world.entity.player.Player;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.zip.InflaterInputStream;

public final class RawMaskClient {
    private static final int SECTION_SIZE = 16;
    private static final int MAX_CLIENT_TILES = 4096;
    private static final int MAX_TILE_REQUESTS_PER_TICK = 24;
    private static final int MAX_PENDING_REQUESTS = 256;
    private static final int REQUEST_PRUNE_PADDING_CHUNKS = 2;
    private static final long REQUEST_EXPIRE_TICKS = 20L * 20L;
    private static final long FAILED_RETRY_TICKS = 20L * 10L;

    private static boolean enabled;
    private static boolean configReceived;
    private static boolean available;
    private static boolean configRequestWanted = true;
    private static boolean radiusUserSet;
    private static String cacheVersion = "";
    private static String mode = "";
    private static int yMin;
    private static int yCount;
    private static int defaultRadiusChunks = 6;
    private static int maxRadiusChunks = 10;
    private static int radiusChunks = 6;
    private static long tick;
    private static long lastConfigRequestTick = Long.MIN_VALUE;
    private static int revision;
    private static boolean renderLimitReached;

    private static final Map<TileKey, Tile> tiles = new LinkedHashMap<>(256, 0.75f, true);
    private static final Map<TileKey, Long> requestedTiles = new HashMap<>();
    private static final Map<TileKey, Long> failedTiles = new HashMap<>();

    public static void tick(Minecraft client) {
        tick++;
        expireRequests();

        if (client.level == null || client.player == null) {
            renderLimitReached = false;
            return;
        }

        if (configRequestWanted || (enabled && !configReceived && tick - lastConfigRequestTick > 40L)) {
            CollaborationClient.requestRawMaskConfig();
            configRequestWanted = false;
            lastConfigRequestTick = tick;
        }

        if (!enabled || !configReceived || !available || yCount <= 0) {
            return;
        }

        requestNearbyTiles(client.player);
        evictFarTiles(client.player);
    }

    public static void requestConfig() {
        configRequestWanted = true;
    }

    public static void handleConfig(
            boolean newAvailable,
            String newCacheVersion,
            String newMode,
            int newYMin,
            int newYCount,
            int newDefaultRadius,
            int newMaxRadius) {
        boolean changed = !cacheVersion.equals(newCacheVersion)
                || !mode.equals(newMode)
                || yMin != newYMin
                || yCount != newYCount;

        configReceived = true;
        available = newAvailable;
        cacheVersion = newCacheVersion == null ? "" : newCacheVersion;
        mode = newMode == null ? "" : newMode;
        yMin = newYMin;
        yCount = Math.max(0, newYCount);
        defaultRadiusChunks = Math.max(0, newDefaultRadius);
        maxRadiusChunks = Math.max(defaultRadiusChunks, newMaxRadius);
        if (!radiusUserSet) {
            radiusChunks = defaultRadiusChunks;
        } else {
            radiusChunks = clamp(radiusChunks, 0, maxRadiusChunks);
        }

        if (!available || changed) {
            clearCacheInternal();
        }
    }

    public static void handleTile(
            String tileCacheVersion,
            String tileMode,
            int chunkX,
            int chunkZ,
            int tileYMin,
            int tileYCount,
            boolean present,
            int included,
            int uncompressedBytes,
            byte[] compressedBytes) {
        TileKey key = new TileKey(tileCacheVersion, tileMode, chunkX, chunkZ);
        requestedTiles.remove(key);

        if (!configReceived
                || !cacheVersion.equals(tileCacheVersion)
                || !mode.equals(tileMode)
                || tileYMin != yMin
                || tileYCount != yCount) {
            return;
        }

        try {
            if (!present) {
                tiles.put(key, Tile.empty(key, tick, ++revision));
                return;
            }

            int expectedBytes = expectedPackedBytes(yCount);
            if (uncompressedBytes != expectedBytes) {
                throw new IOException("raw mask tile expected " + expectedBytes + " bytes, got " + uncompressedBytes);
            }
            byte[] packed = inflate(compressedBytes, uncompressedBytes);
            BitSet bits = BitSet.valueOf(packed);
            tiles.put(key, Tile.loaded(key, included, bits, tick, ++revision));
        } catch (Exception e) {
            failedTiles.put(key, tick + FAILED_RETRY_TICKS);
            revision++;
        }
    }

    public static boolean isEnabled() {
        return enabled;
    }

    public static void setEnabled(boolean value) {
        if (enabled == value) return;
        enabled = value;
        renderLimitReached = false;
        if (enabled) {
            requestConfig();
        }
    }

    public static void toggle() {
        setEnabled(!enabled);
    }

    public static String statusText() {
        if (!enabled) {
            return "Raw mask hologram off";
        }
        if (!configReceived) {
            return "Raw mask hologram config pending";
        }
        if (!available) {
            return "Raw mask cache unavailable";
        }

        int loaded = 0;
        int empty = 0;
        int included = 0;
        for (Tile tile : tiles.values()) {
            if (!tile.key.cacheVersion().equals(cacheVersion) || !tile.key.mode().equals(mode)) continue;
            if (tile.state() == TileState.LOADED) {
                loaded++;
                included += tile.includedCount();
            } else if (tile.state() == TileState.EMPTY_MISSING) {
                empty++;
            }
        }
        String suffix = renderLimitReached ? " (raw mask render limit reached)" : "";
        return "Raw diff surface " + mode
                + " radius " + radiusChunks
                + " chunks, " + loaded + " tiles, " + empty + " empty, "
                + requestedTiles.size() + " requested, " + included + " voxels" + suffix;
    }

    public static int setRadius(int chunks) {
        radiusUserSet = true;
        radiusChunks = clamp(chunks, 0, maxRadiusChunks);
        return radiusChunks;
    }

    public static int radiusChunks() {
        return radiusChunks;
    }

    public static int yMin() {
        return yMin;
    }

    public static int yCount() {
        return yCount;
    }

    public static int revision() {
        return revision;
    }

    public static List<Tile> loadedTilesSnapshot() {
        List<Tile> out = new ArrayList<>();
        for (Tile tile : tiles.values()) {
            if (tile.state() == TileState.LOADED
                    && tile.key.cacheVersion().equals(cacheVersion)
                    && tile.key.mode().equals(mode)) {
                tile.lastSeenTick = tick;
                out.add(tile);
            }
        }
        return out;
    }

    public static boolean hasBlockAtIndex(int worldX, int yIndex, int worldZ) {
        if (yIndex < 0 || yIndex >= yCount) return false;
        int chunkX = Math.floorDiv(worldX, SECTION_SIZE);
        int chunkZ = Math.floorDiv(worldZ, SECTION_SIZE);
        int localX = Math.floorMod(worldX, SECTION_SIZE);
        int localZ = Math.floorMod(worldZ, SECTION_SIZE);
        Tile tile = tiles.get(currentKey(chunkX, chunkZ));
        return tile != null && tile.has(localX, yIndex, localZ);
    }

    public static int tileRevision(int chunkX, int chunkZ) {
        Tile tile = tiles.get(currentKey(chunkX, chunkZ));
        return tile == null ? 0 : tile.revision();
    }

    public static void setRenderLimitReached(boolean reached) {
        renderLimitReached = reached;
    }

    public static void clearCache() {
        clearCacheInternal();
    }

    public static void resetAll() {
        enabled = false;
        configReceived = false;
        available = false;
        configRequestWanted = true;
        cacheVersion = "";
        mode = "";
        yMin = 0;
        yCount = 0;
        defaultRadiusChunks = 6;
        maxRadiusChunks = 10;
        radiusChunks = 6;
        radiusUserSet = false;
        clearCacheInternal();
    }

    private static void requestNearbyTiles(Player player) {
        int playerChunkX = player.chunkPosition().x;
        int playerChunkZ = player.chunkPosition().z;
        pruneFarRequestState(playerChunkX, playerChunkZ);

        List<RequestCandidate> candidates = new ArrayList<>();

        for (int dz = -radiusChunks; dz <= radiusChunks; dz++) {
            for (int dx = -radiusChunks; dx <= radiusChunks; dx++) {
                int chunkX = playerChunkX + dx;
                int chunkZ = playerChunkZ + dz;
                TileKey key = currentKey(chunkX, chunkZ);
                if (tiles.containsKey(key) || requestedTiles.containsKey(key)) continue;
                Long failedUntil = failedTiles.get(key);
                if (failedUntil != null && failedUntil > tick) continue;
                int dist = dx * dx + dz * dz;
                candidates.add(new RequestCandidate(chunkX, chunkZ, dist));
            }
        }

        if (candidates.isEmpty()) return;
        candidates.sort((a, b) -> Integer.compare(a.distanceSq(), b.distanceSq()));

        int budget = Math.min(MAX_TILE_REQUESTS_PER_TICK, MAX_PENDING_REQUESTS - requestedTiles.size());
        if (budget <= 0) return;

        List<CollaborationProtocol.ChunkCoord> request = new ArrayList<>(budget);
        for (RequestCandidate candidate : candidates) {
            if (request.size() >= budget) break;
            TileKey key = currentKey(candidate.chunkX(), candidate.chunkZ());
            requestedTiles.put(key, tick);
            request.add(new CollaborationProtocol.ChunkCoord(candidate.chunkX(), candidate.chunkZ()));
        }

        CollaborationClient.requestRawMaskTiles(cacheVersion, mode, request);
    }

    private static void pruneFarRequestState(int playerChunkX, int playerChunkZ) {
        int keepRadius = radiusChunks + REQUEST_PRUNE_PADDING_CHUNKS;
        long keepDist = (long) keepRadius * keepRadius;
        requestedTiles.keySet().removeIf(key -> distanceSq(key, playerChunkX, playerChunkZ) > keepDist);
        failedTiles.keySet().removeIf(key -> distanceSq(key, playerChunkX, playerChunkZ) > keepDist);
    }

    private static void evictFarTiles(Player player) {
        if (tiles.size() <= MAX_CLIENT_TILES) return;

        int playerChunkX = player.chunkPosition().x;
        int playerChunkZ = player.chunkPosition().z;
        int keepRadius = radiusChunks + 4;
        long keepDist = (long) keepRadius * keepRadius;
        Iterator<Map.Entry<TileKey, Tile>> iterator = tiles.entrySet().iterator();
        boolean removed = false;
        while (tiles.size() > MAX_CLIENT_TILES && iterator.hasNext()) {
            Map.Entry<TileKey, Tile> entry = iterator.next();
            TileKey key = entry.getKey();
            if (distanceSq(key, playerChunkX, playerChunkZ) > keepDist) {
                iterator.remove();
                removed = true;
            }
        }
        iterator = tiles.entrySet().iterator();
        while (tiles.size() > MAX_CLIENT_TILES && iterator.hasNext()) {
            iterator.next();
            iterator.remove();
            removed = true;
        }
        if (removed) {
            revision++;
        }
    }

    private static long distanceSq(TileKey key, int chunkX, int chunkZ) {
        long dx = (long) key.chunkX() - chunkX;
        long dz = (long) key.chunkZ() - chunkZ;
        return dx * dx + dz * dz;
    }

    private static void expireRequests() {
        requestedTiles.entrySet().removeIf(entry -> tick - entry.getValue() > REQUEST_EXPIRE_TICKS);
        failedTiles.entrySet().removeIf(entry -> entry.getValue() <= tick);
    }

    private static TileKey currentKey(int chunkX, int chunkZ) {
        return new TileKey(cacheVersion, mode, chunkX, chunkZ);
    }

    private static byte[] inflate(byte[] compressed, int expectedBytes) throws IOException {
        try (InflaterInputStream in = new InflaterInputStream(new ByteArrayInputStream(compressed));
             ByteArrayOutputStream out = new ByteArrayOutputStream(expectedBytes)) {
            byte[] buffer = new byte[8192];
            int read;
            while ((read = in.read(buffer)) >= 0) {
                out.write(buffer, 0, read);
                if (out.size() > expectedBytes) {
                    throw new IOException("raw mask tile expanded past expected size");
                }
            }
            byte[] result = out.toByteArray();
            if (result.length != expectedBytes) {
                throw new IOException("raw mask tile decompressed size mismatch");
            }
            return result;
        }
    }

    private static int expectedPackedBytes(int yCount) {
        return (SECTION_SIZE * yCount * SECTION_SIZE + 7) / 8;
    }

    private static void clearCacheInternal() {
        tiles.clear();
        requestedTiles.clear();
        failedTiles.clear();
        renderLimitReached = false;
        revision++;
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }

    public enum TileState {
        LOADED,
        EMPTY_MISSING,
        REQUESTED,
        FAILED_EXPIRED
    }

    public record TileKey(String cacheVersion, String mode, int chunkX, int chunkZ) {
    }

    public static final class Tile {
        private final TileKey key;
        private final TileState state;
        private final BitSet bits;
        private final int includedCount;
        private final int revision;
        private long lastSeenTick;

        private Tile(TileKey key, TileState state, BitSet bits, int includedCount, long lastSeenTick, int revision) {
            this.key = key;
            this.state = state;
            this.bits = bits;
            this.includedCount = includedCount;
            this.lastSeenTick = lastSeenTick;
            this.revision = revision;
        }

        static Tile loaded(TileKey key, int includedCount, BitSet bits, long tick, int revision) {
            return new Tile(key, TileState.LOADED, bits, includedCount, tick, revision);
        }

        static Tile empty(TileKey key, long tick, int revision) {
            return new Tile(key, TileState.EMPTY_MISSING, new BitSet(), 0, tick, revision);
        }

        public TileKey key() {
            return key;
        }

        public TileState state() {
            return state;
        }

        public int includedCount() {
            return includedCount;
        }

        public int revision() {
            return revision;
        }

        public long lastSeenTick() {
            return lastSeenTick;
        }

        public boolean has(int localX, int yIndex, int localZ) {
            if (state != TileState.LOADED) return false;
            if (localX < 0 || localX >= SECTION_SIZE || localZ < 0 || localZ >= SECTION_SIZE || yIndex < 0 || yIndex >= yCount) {
                return false;
            }
            return bits.get(bitIndex(localX, yIndex, localZ));
        }

        public int nextSetBit(int fromIndex) {
            return bits.nextSetBit(fromIndex);
        }

        public int maxBitIndex() {
            return SECTION_SIZE * yCount * SECTION_SIZE;
        }

        public static int bitIndex(int localX, int yIndex, int localZ) {
            return (yIndex * SECTION_SIZE + localZ) * SECTION_SIZE + localX;
        }
    }

    private record RequestCandidate(int chunkX, int chunkZ, int distanceSq) {
    }

    private RawMaskClient() {
    }
}
