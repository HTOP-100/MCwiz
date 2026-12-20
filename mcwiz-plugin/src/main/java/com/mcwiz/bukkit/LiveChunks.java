package com.mcwiz.bukkit;

import com.mcwiz.scan.BlockTable;
import com.mcwiz.scan.ChunkBlocks;
import org.bukkit.Chunk;
import org.bukkit.ChunkSnapshot;
import org.bukkit.World;
import org.bukkit.block.data.BlockData;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.world.ChunkLoadEvent;
import org.bukkit.event.world.ChunkUnloadEvent;
import org.bukkit.event.world.WorldUnloadEvent;

import java.io.IOException;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/**
 * The chunks the server holds in memory, for the scanner.
 *
 * <p>A chunk in memory is newer than its copy in the region file, by up to the autosave interval,
 * so the scanner must read it from the server. It cannot do that from its own thread. What it can
 * do is ask for a snapshot, which the server thread takes, a few per tick, and then read the
 * snapshot at leisure. Which chunks are in memory is tracked from the load and unload events, so
 * that the scanner does not have to ask the server thread about every chunk of the world.
 */
final class LiveChunks implements Listener {
    private final McwizPlugin plugin;
    private final Map<UUID, Set<Long>> loaded = new ConcurrentHashMap<>();
    private final ConcurrentLinkedQueue<Request> requests = new ConcurrentLinkedQueue<>();
    private volatile int perTick = 8;
    private long budgetNanos;
    private long snapshots;

    private static final class Request {
        final UUID world;
        final int cx;
        final int cz;
        final CompletableFuture<ChunkSnapshot> answer = new CompletableFuture<>();

        Request(UUID world, int cx, int cz) {
            this.world = world;
            this.cx = cx;
            this.cz = cz;
        }
    }

    LiveChunks(McwizPlugin plugin) {
        this.plugin = plugin;
    }

    /** Starts tracking; on the server thread. */
    void start(int snapshotsPerTick) {
        perTick = Math.max(snapshotsPerTick, 1);
        budgetNanos = Math.max(1L, (long) (plugin.getConfig().getDouble("scan.snapshot-budget-ms", 1.0) * 1e6));
        for (World world : plugin.getServer().getWorlds()) {
            Set<Long> chunks = loadedIn(world.getUID());
            for (Chunk chunk : world.getLoadedChunks()) {
                chunks.add(key(chunk.getX(), chunk.getZ()));
            }
        }
        plugin.getServer().getPluginManager().registerEvents(this, plugin);
        plugin.getServer().getScheduler().runTaskTimer(plugin, this::serve, 1L, 1L);
    }

    private static long key(int cx, int cz) {
        return ((long) cx << 32) ^ (cz & 0xFFFFFFFFL);
    }

    private Set<Long> loadedIn(UUID world) {
        return loaded.computeIfAbsent(world, id -> ConcurrentHashMap.newKeySet());
    }

    @EventHandler(priority = EventPriority.MONITOR)
    public void onLoad(ChunkLoadEvent event) {
        loadedIn(event.getWorld().getUID()).add(key(event.getChunk().getX(), event.getChunk().getZ()));
    }

    @EventHandler(priority = EventPriority.MONITOR)
    public void onUnload(ChunkUnloadEvent event) {
        loadedIn(event.getWorld().getUID()).remove(key(event.getChunk().getX(), event.getChunk().getZ()));
    }

    @EventHandler(priority = EventPriority.MONITOR)
    public void onWorldUnload(WorldUnloadEvent event) {
        loaded.remove(event.getWorld().getUID());
    }

    boolean isLoaded(UUID world, int cx, int cz) {
        Set<Long> chunks = loaded.get(world);
        return chunks != null && chunks.contains(key(cx, cz));
    }

    /** On the server thread, every tick: takes the snapshots that were asked for, a few at a time. */
    private void serve() {
        if (requests.isEmpty()) return;
        long start = System.nanoTime();
        for (int served = 0; served < perTick; served++) {
            // A snapshot cannot be preempted. Do at least one, then check elapsed time.
            if (served > 0 && System.nanoTime() - start >= budgetNanos) break;
            Request request = requests.poll();
            if (request == null) {
                return;
            }
            if (request.answer.isCancelled()) continue;
            try {
                World world = plugin.getServer().getWorld(request.world);
                if (world == null || !world.isChunkLoaded(request.cx, request.cz)) {
                    // Unloaded since it was asked for: its file is the newest copy now.
                    request.answer.complete(null);
                } else {
                    request.answer.complete(world.getChunkAt(request.cx, request.cz).getChunkSnapshot(false, false, false));
                    snapshots++;
                }
            } catch (RuntimeException e) {
                request.answer.completeExceptionally(e);
            }
        }
    }

    long snapshots() {
        return snapshots;
    }

    /** Reads chunks of one world for the scanner; an instance belongs to the scanner's thread. */
    final class Reader implements com.mcwiz.scan.RegionSource.Live {
        private final UUID world;
        private final BlockTable table;
        private final int yMin;
        private final int sections;
        private final Map<BlockData, Integer> ids = new HashMap<>();
        private final Map<Long, CompletableFuture<ChunkSnapshot>> asked = new HashMap<>();
        private boolean lazy;

        Reader(UUID world, BlockTable table, int yMin, int yMax) {
            this.world = world;
            this.table = table;
            this.yMin = yMin;
            this.sections = (yMax - yMin) >> 4;
        }

        /** Forgets the snapshots asked for and not used; before a new piece of work. */
        void reset() {
            for (CompletableFuture<ChunkSnapshot> answer : asked.values()) answer.cancel(false);
            asked.clear();
            lazy = false;
        }

        void beginRecheck() {
            reset();
            lazy = true;
        }

        @Override
        public void prefetch(int cx, int cz) {
            long key = key(cx, cz);
            if (asked.containsKey(key) || !isLoaded(world, cx, cz)) return;
            Request request = new Request(world, cx, cz);
            asked.put(key, request.answer);
            requests.add(request);
        }

        @Override
        public ChunkBlocks chunk(int cx, int cz) throws IOException {
            prefetch(cx, cz);
            CompletableFuture<ChunkSnapshot> answer = asked.remove(key(cx, cz));
            if (answer == null) return null;
            ChunkSnapshot snapshot;
            try {
                snapshot = answer.get(30, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                answer.cancel(false);
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while waiting for the server", e);
            } catch (ExecutionException | TimeoutException e) {
                answer.cancel(false);
                throw new IOException("The server did not hand out chunk " + cx + "," + cz, e);
            }
            return snapshot == null ? null : read(snapshot);
        }

        private ChunkBlocks read(ChunkSnapshot snapshot) {
            // A recheck usually needs only 4 to 6 of the 24 sections. A whole-region
            // scan uses all heights, so release its snapshots immediately after decoding.
            if (lazy) return ChunkBlocks.lazy(yMin >> 4, sections, i -> readSection(snapshot, i));
            ChunkBlocks chunk = ChunkBlocks.empty(yMin >> 4, sections);
            for (int section = 0; section < sections; section++) {
                chunk.set(section, readSection(snapshot, section));
            }
            return chunk;
        }

        private char[] readSection(ChunkSnapshot snapshot, int section) {
            char[] blocks = new char[4096];
            int base = yMin + (section << 4);
            for (int y = 0; y < 16; y++) {
                for (int z = 0; z < 16; z++) {
                    for (int x = 0; x < 16; x++) {
                        BlockData data = snapshot.getBlockData(x, base + y, z);
                        Integer id = ids.get(data);
                        if (id == null) {
                            id = idOf(data);
                            ids.put(data, id);
                        }
                        blocks[(y << 8) | (z << 4) | x] = (char) id.intValue();
                    }
                }
            }
            return blocks;
        }

        /** The table's number of a block state, from its text form {@code minecraft:name[key=value,...]}. */
        private int idOf(BlockData data) {
            String text = data.getAsString();
            int bracket = text.indexOf('[');
            if (bracket < 0) {
                return table.id(text, null, false);
            }
            Map<String, String> properties = new HashMap<>();
            for (String pair : text.substring(bracket + 1, text.length() - 1).split(",")) {
                int equals = pair.indexOf('=');
                if (equals > 0) {
                    properties.put(pair.substring(0, equals), pair.substring(equals + 1));
                }
            }
            return table.id(text.substring(0, bracket), properties, false);
        }
    }
}
