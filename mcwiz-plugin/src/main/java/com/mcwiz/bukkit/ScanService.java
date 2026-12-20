package com.mcwiz.bukkit;

import com.mcwiz.index.Grouping;
import com.mcwiz.index.IndexStore;
import com.mcwiz.index.IndexWriter;
import com.mcwiz.scan.BlockTable;
import com.mcwiz.scan.Bundle;
import com.mcwiz.scan.Detector;
import com.mcwiz.scan.CachedInference;
import com.mcwiz.scan.TileResult;
import com.mcwiz.scan.RegionFiles;
import com.mcwiz.scan.RegionSource;
import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.configuration.ConfigurationSection;
import org.bukkit.entity.Player;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.TimeUnit;
import java.util.logging.Level;

/**
 * Keeps the index up to date with the world, on a thread of its own.
 *
 * <p>The scanner is lazy: it reads only what it has a reason to read, the most pressing first.
 * <ol>
 * <li>What somebody asked for ({@code /mcwiz scan here}).</li>
 * <li>Tiles in which blocks changed, once they have been quiet for a while. A change costs the
 * tiles it touches, not the chunk or the region.</li>
 * <li>Column stacks around players that nobody has read yet.</li>
 * <li>The rest of a world, region by region, when a scan of the world was asked for.</li>
 * </ol>
 * The server thread never waits for it. It takes snapshots of loaded chunks for the scanner, a few
 * per tick, and notes changed blocks in memory; everything else happens here. Between two runs of
 * a model the scanner rests in proportion to the work, and it stops while ticks run long.
 */
final class ScanService {
    private static final int TILE = Detector.TILE;

    /** A world the scanner looks after. */
    static final class ScanWorld {
        final String name;
        final UUID uid;
        final int spawnX;
        final int spawnZ;
        final int yMin;
        final int yMax;
        final RegionFiles files;
        int worldId = -1;
        RegionSource source;
        LiveChunks.Reader reader;
        final ChangeBuffer changed = new ChangeBuffer();
        final ConcurrentLinkedQueue<Long> asked = new ConcurrentLinkedQueue<>();
        final Set<Long> askedSet = ConcurrentHashMap.newKeySet();
        final Map<Long, Long> notBefore = new HashMap<>();
        final Set<Long> knownScanned = new HashSet<>();
        final Set<String> regionsDone = new HashSet<>();
        final Deque<int[]> regionsLeft = new ArrayDeque<>();
        volatile boolean wholeWorld;
        volatile boolean listed;
        volatile int regionsTotal;
        volatile int regionsRead;
        volatile int dirtyStacks;
        volatile List<long[]> nearPlayers = List.of();

        ScanWorld(World world) {
            name = world.getName();
            uid = world.getUID();
            Location spawn = world.getSpawnLocation();
            spawnX = spawn.getBlockX();
            spawnZ = spawn.getBlockZ();
            yMin = world.getMinHeight();
            yMax = world.getMaxHeight();
            files = new RegionFiles(RegionFiles.overworldRegionDir(world.getWorldFolder().toPath()));
        }
    }

    private final McwizPlugin plugin;
    private final LiveChunks live;
    private final Map<String, ScanWorld> worlds = new ConcurrentHashMap<>();
    private final List<String> refused = new ArrayList<>();
    private volatile Thread thread;
    private volatile boolean running;
    private volatile boolean paused;
    private volatile String problem;
    private volatile String activity = "starting";
    private volatile String lastError;
    private volatile double tickMillis;
    private boolean paperTickTime = true;
    private long lastTickNanos;
    private double tickInterval = 50;

    private int quiet;
    private int maxWait;
    private int sparseQuiet;
    private int threshold;
    private double recheckShare;
    private double share;
    private double maxTickMillis;
    private int threads;
    private int chunkCache;
    private int playerRadius;
    private Path indexFile;
    private Path bundleDir;

    private volatile Bundle bundle;
    private BlockTable table;
    private CachedInference models;
    private InferenceBudget budget;
    private Detector detector;
    private IndexStore store;
    private IndexWriter writer;
    private volatile long recheckBatches;
    private volatile long recheckedStacks;

    private volatile long tilesJudged;
    private volatile long stacksRead;
    private volatile long regionsRead;
    private volatile long judgeNanos;

    ScanService(McwizPlugin plugin, LiveChunks live) {
        this.plugin = plugin;
        this.live = live;
    }

    /** Starts the scanner; on the server thread. */
    void start(Path indexFile) {
        ConfigurationSection config = plugin.getConfig();
        this.indexFile = indexFile;
        bundleDir = plugin.getDataFolder().toPath().resolve(config.getString("scan.bundle-dir", "bundle"));
        quiet = Math.max(config.getInt("scan.quiet-seconds", 60), 1);
        maxWait = Math.max(config.getInt("scan.max-wait-seconds", 900), quiet);
        share = Math.min(Math.max(config.getDouble("scan.cpu-share", 0.5), 0.05), 1.0);
        sparseQuiet = Math.min(maxWait, Math.max(quiet, config.getInt("scan.small-change-quiet-seconds", 300)));
        threshold = Math.max(1, config.getInt("scan.batch-threshold", 8));
        recheckShare = Math.min(share, Math.max(0.05, config.getDouble("scan.recheck-cpu-share", 0.2)));
        maxTickMillis = config.getDouble("scan.max-tick-millis", 40);
        threads = Math.max(config.getInt("scan.threads", 1), 1);
        chunkCache = Math.max(config.getInt("scan.chunk-cache", 700), 100);
        playerRadius = config.getBoolean("scan.around-players", true) ? Math.max(config.getInt("scan.player-radius", 1), 0) : -1;
        List<String> named = config.getStringList("scan.worlds");
        for (World world : plugin.getServer().getWorlds()) {
            if ((named.isEmpty() || named.contains(world.getName())) && world.getEnvironment() == World.Environment.NORMAL) {
                worlds.put(world.getName(), new ScanWorld(world));
            }
        }
        running = true;
        plugin.getServer().getScheduler().runTaskTimer(plugin, this::onTick, 1L, 1L);
        plugin.getServer().getScheduler().runTaskTimer(plugin, this::findPlayers, 100L, 100L);
        thread = new Thread(this::run, "MCwiz-scan");
        thread.setDaemon(true);
        thread.setPriority(Thread.MIN_PRIORITY);
        thread.start();
    }

    /** Stops the scanner and waits for the piece of work it is in; on the server thread. */
    void stop() {
        running = false;
        Thread scanner = thread;
        if (scanner != null) {
            scanner.interrupt();
            try {
                scanner.join(15_000);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
    }

    // ---- The server thread's side -------------------------------------------------------------

    private void onTick() {
        long now = System.nanoTime();
        if (lastTickNanos != 0) {
            tickInterval += ((now - lastTickNanos) / 1e6 - tickInterval) * 0.05;
        }
        lastTickNanos = now;
        double millis = 0;
        if (paperTickTime) {
            try {
                millis = plugin.getServer().getAverageTickTime();
            } catch (NoSuchMethodError e) {
                paperTickTime = false;
            }
        }
        // A server that cannot keep up shows it in the time between ticks, whatever it is built on.
        tickMillis = Math.max(millis, tickInterval > 55 ? tickInterval : 0);
    }

    private void findPlayers() {
        if (playerRadius < 0) {
            return;
        }
        Map<String, List<long[]>> found = new HashMap<>();
        for (Player player : plugin.getServer().getOnlinePlayers()) {
            Location at = player.getLocation();
            if (at.getWorld() != null && worlds.containsKey(at.getWorld().getName())) {
                found.computeIfAbsent(at.getWorld().getName(), name -> new ArrayList<>())
                        .add(new long[]{Math.floorDiv(at.getBlockX(), TILE), Math.floorDiv(at.getBlockZ(), TILE)});
            }
        }
        for (ScanWorld world : worlds.values()) {
            world.nearPlayers = found.getOrDefault(world.name, List.of());
        }
    }

    /**
     * Notes that a block changed. The tile it lies in has to be read again, and so have the tiles
     * within the margin the second stage reads around a tile, since they see the block too.
     *
     * @param at unix seconds of the change
     */
    void blockChanged(String worldName, int x, int y, int z, long at) {
        ScanWorld world = worlds.get(worldName);
        Bundle current = bundle;
        if (world == null || problem != null) return;
        if (current == null) {
            // While the model is starting, retain a conservative full-stack request.
            areaChanged(worldName, x, z, x, z, at);
            return;
        }
        world.changed.block(x, y, z, at, current.yMin, current.windows, current.margin);
    }

    /**
     * Notes that anything may have changed in a box of blocks, as after a rollback of a block log:
     * every tile of its column stacks is read again once the box has been quiet.
     */
    void areaChanged(String worldName, int minX, int minZ, int maxX, int maxZ, long at) {
        ScanWorld world = worlds.get(worldName);
        Bundle current = bundle;
        if (world == null || problem != null) return;
        int margin = current == null ? TILE : current.margin;
        for (int tx = Math.floorDiv(minX - margin, TILE); tx <= Math.floorDiv(maxX + margin, TILE); tx++) {
            for (int tz = Math.floorDiv(minZ - margin, TILE); tz <= Math.floorDiv(maxZ + margin, TILE); tz++) {
                world.changed.whole(tx, tz, at);
            }
        }
    }

    /** Asks for the column stacks of a box of blocks to be read as soon as possible; returns how many, -1 for a world not looked after. */
    int ask(String worldName, int minX, int minZ, int maxX, int maxZ) {
        ScanWorld world = worlds.get(worldName);
        if (world == null) {
            return -1;
        }
        int count = 0;
        for (int tx = Math.floorDiv(minX, TILE); tx <= Math.floorDiv(maxX, TILE); tx++) {
            for (int tz = Math.floorDiv(minZ, TILE); tz <= Math.floorDiv(maxZ, TILE); tz++) {
                if (world.askedSet.add(stack(tx, tz))) {
                    world.asked.add(stack(tx, tz));
                }
                count++;
            }
        }
        return count;
    }

    /** Turns the scan of a whole world on or off; false when the scanner does not look after that world. */
    boolean wholeWorld(String worldName, boolean on) {
        ScanWorld world = worlds.get(worldName);
        if (world == null) {
            return false;
        }
        world.listed = false;
        world.wholeWorld = on;
        return true;
    }

    void pause(boolean pause) {
        paused = pause;
    }

    /** Why nothing is scanned, or null when the scanner works. */
    String problem() {
        return problem;
    }

    /** When a column stack was last read is in the index; this says whether a world is read at all. */
    boolean looksAfter(String worldName) {
        return worlds.containsKey(worldName);
    }

    /** What the scanner is doing, for {@code /mcwiz scan}. */
    List<String> report() {
        List<String> lines = new ArrayList<>();
        if (problem != null) {
            lines.add("Scanning is off: " + problem);
            return lines;
        }
        Bundle current = bundle;
        lines.add((paused ? "Paused; was " : "Now ") + activity + (current == null ? "" : "  [models " + current.name + "]"));
        lines.add(String.format("Server tick %.1f ms; the scanner rests above %.0f ms and uses up to %.0f%% of %d thread%s",
                tickMillis, maxTickMillis, share * 100, threads, threads == 1 ? "" : "s"));
        if (current != null) {
            lines.add(String.format("Rechecks: %d stacks in %d batches, %.0f%% inference duty, %d snapshots total",
                    recheckedStacks, recheckBatches, recheckShare * 100, live.snapshots()));
            lines.add("3D: " + models.runs() + " calls, " + models.hits() + " cache hits; quiet "
                    + quiet + "s (" + sparseQuiet + "s below " + threshold + " edits), max wait " + maxWait + "s");
        }
        long judged = tilesJudged;
        lines.add(stacksRead + " stacks and " + regionsRead + " regions read since the server started, " + judged
                + " tiles judged" + (judged == 0 ? "" : String.format(" (%.1f s each)", judgeNanos / 1e9 / judged)));
        for (ScanWorld world : worlds.values()) {
            StringBuilder line = new StringBuilder(world.name).append(": ");
            line.append(world.dirtyStacks + world.changed.size()).append(" changed stacks waiting, ")
                    .append(world.asked.size()).append(" asked for");
            if (world.wholeWorld) {
                line.append(", whole world: ").append(world.regionsRead).append(" of ").append(world.regionsTotal)
                        .append(" regions");
            }
            long unsupported = world.files.unsupportedChunks();
            if (unsupported > 0) {
                line.append(" - ").append(unsupported).append(" chunks could not be read (LZ4 compression)");
            }
            lines.add(line.toString());
        }
        lines.addAll(refused);
        if (lastError != null) {
            lines.add("Last error: " + lastError);
        }
        return lines;
    }

    private static long stack(int tx, int tz) {
        return ((long) tx << 32) ^ (tz & 0xFFFFFFFFL);
    }

    // ---- The scanner's thread -------------------------------------------------------------------

    private void run() {
        try {
            load();
        } catch (Throwable e) {
            problem = e.getMessage() == null ? e.toString() : e.getMessage();
            plugin.getLogger().log(Level.WARNING, "The detector cannot run here, so nothing will be scanned;"
                    + " lookups in the index still work", e);
            close();
            return;
        }
        while (running) {
            try {
                flushChanges();
                if (paused || tickMillis > maxTickMillis || budget.remainingNanos() > 0) {
                    if (!paused) activity = tickMillis > maxTickMillis
                            ? "waiting for the server" : "resting between scans";
                    long rest = budget.remainingNanos();
                    TimeUnit.NANOSECONDS.sleep(rest > 0 ? Math.min(rest, 500_000_000L) : 500_000_000L);
                } else if (!step()) {
                    activity = "idle: nothing to read";
                    Thread.sleep(1000);
                }
            } catch (InterruptedException e) {
                break;
            } catch (Throwable e) {
                lastError = e.toString();
                plugin.getLogger().log(Level.WARNING, "A scan step failed; trying again shortly", e);
                try {
                    Thread.sleep(5000);
                } catch (InterruptedException interrupted) {
                    break;
                }
            }
        }
        try {
            flushChanges();
        } catch (Exception e) {
            plugin.getLogger().log(Level.WARNING, "Could not save the list of changed tiles", e);
        }
        close();
    }

    private void load() throws Exception {
        activity = "loading the models";
        if (!Files.isRegularFile(bundleDir.resolve("bundle.json"))) {
            unpackBundle();
        }
        Bundle loaded = Bundle.load(bundleDir);
        table = loaded.blockTable();
        // The class that needs ONNX Runtime is named here and nowhere else, so that a server
        // without the library still loads the plugin.
        budget = new InferenceBudget(new com.mcwiz.scan.OnnxInference(loaded.bevModel, loaded.voxelModel, threads),
                share, recheckShare);
        models = new CachedInference(budget, 128); // at most 4 MiB of packed 64^3 verdicts
        detector = new Detector(loaded, table, models);
        store = IndexStore.open(indexFile);
        writer = new IndexWriter(store, loaded);
        for (ScanWorld world : new ArrayList<>(worlds.values())) {
            if (world.yMin != loaded.yMin || world.yMax != loaded.yMax) {
                worlds.remove(world.name);
                refused.add(world.name + ": not scanned, the models read worlds from Y " + loaded.yMin + " to "
                        + loaded.yMax + " only");
                continue;
            }
            world.worldId = store.worldIdOrCreate(world.name, world.uid.toString(), loaded.yMin, loaded.yMax);
            world.source = new RegionSource(world.files, table, loaded.yMin, loaded.yMax, chunkCache, false);
            world.reader = live.new Reader(world.uid, table, loaded.yMin, loaded.yMax);
            world.source.live(world.reader);
            String done = store.meta(doneKey(loaded, world));
            if (done != null && !done.isEmpty()) {
                world.regionsDone.addAll(List.of(done.split(",")));
            }
            world.wholeWorld = "1".equals(store.meta("whole_world:" + world.name));
            world.dirtyStacks = writer.dirtyCount(world.worldId);
        }
        bundle = loaded;
        plugin.getLogger().info("Detector ready: " + loaded.name + ", " + worlds.size() + " world(s)");
    }

    private static String doneKey(Bundle bundle, ScanWorld world) {
        return "regions_read:" + bundle.name + ":" + world.name;
    }

    /** Copies the bundle the jar carries, if it carries one, to where a server owner can replace it. */
    private void unpackBundle() throws IOException {
        try (InputStream probe = ScanService.class.getResourceAsStream("/mcwiz/bundle/bundle.json")) {
            if (probe == null) {
                throw new IOException("no models: put a bundle (mcwiz-data export-plugin-bundle) into " + bundleDir);
            }
        }
        Files.createDirectories(bundleDir);
        for (String file : new String[]{"bev.onnx", "voxel.onnx", "block_tables.json", "bundle.json"}) {
            try (InputStream in = ScanService.class.getResourceAsStream("/mcwiz/bundle/" + file)) {
                if (in == null) {
                    throw new IOException("the bundle in the jar lacks " + file);
                }
                Files.copy(in, bundleDir.resolve(file), StandardCopyOption.REPLACE_EXISTING);
            }
        }
    }

    private void close() {
        try {
            if (models != null) {
                models.close();
            }
            if (store != null) {
                store.close();
            }
        } catch (Exception e) {
            plugin.getLogger().log(Level.WARNING, "Closing the scanner failed", e);
        }
    }

    /** Moves the changes the server thread noted into the index, where they outlive a restart. */
    private void flushChanges() throws Exception {
        for (ScanWorld world : worlds.values()) {
            if (world.worldId < 0 || world.changed.size() == 0) continue;
            List<IndexWriter.Dirty> batch = world.changed.drain();
            try {
                writer.markDirty(world.worldId, batch);
            } catch (Exception failure) {
                world.changed.restore(batch);
                throw failure;
            }
            world.dirtyStacks = writer.dirtyCount(world.worldId);
        }
    }

    /** One piece of work, the most pressing there is; false when there is none. */
    private boolean step() throws Exception {
        long now = System.currentTimeMillis() / 1000;
        for (ScanWorld world : worlds.values()) {
            Long asked = world.asked.poll();
            if (asked != null) {
                world.askedSet.remove(asked);
                readStack(world, (int) (asked >> 32), (int) (long) asked, 0, "asked for");
                return true;
            }
        }
        ScanWorld oldest = null;
        List<IndexWriter.Dirty> chosen = List.of();
        for (ScanWorld world : worlds.values()) {
            if (world.dirtyStacks == 0) continue;
            List<IndexWriter.Dirty> due = writer.dirty(world.worldId, now - quiet, now - sparseQuiet, threshold,
                    now - maxWait, 32 + world.notBefore.size());
            List<IndexWriter.Dirty> batch = neighbours(due, world.notBefore, now);
            if (!batch.isEmpty() && (oldest == null || batch.get(0).firstAt() < chosen.get(0).firstAt())) {
                oldest = world;
                chosen = batch;
            }
        }
        if (oldest != null) {
            readStacks(oldest, chosen, "changed", true);
            return true;
        }
        for (ScanWorld world : worlds.values()) {
            for (long[] player : world.nearPlayers) {
                for (int dx = -playerRadius; dx <= playerRadius; dx++) {
                    for (int dz = -playerRadius; dz <= playerRadius; dz++) {
                        int tx = (int) player[0] + dx, tz = (int) player[1] + dz;
                        long key = stack(tx, tz);
                        if (world.notBefore.getOrDefault(key, 0L) > now || !world.knownScanned.add(key)) {
                            continue;
                        }
                        if (!writer.stackScanned(world.worldId, tx, tz)) {
                            readStack(world, tx, tz, 0, "near a player");
                            return true;
                        }
                    }
                }
            }
        }
        for (ScanWorld world : worlds.values()) {
            if (world.wholeWorld && readNextRegion(world)) {
                return true;
            }
        }
        return false;
    }

    /** A single edit can touch up to four adjacent stacks. Share one snapshot cache and regroup once. */
    static List<IndexWriter.Dirty> neighbours(List<IndexWriter.Dirty> due, Map<Long, Long> retry, long now) {
        List<IndexWriter.Dirty> batch = new ArrayList<>(4);
        for (IndexWriter.Dirty d : due) {
            if (retry.getOrDefault(stack(d.tx(), d.tz()), 0L) > now) continue;
            if (!batch.isEmpty() && (Math.abs(d.tx() - batch.get(0).tx()) > 1
                    || Math.abs(d.tz() - batch.get(0).tz()) > 1)) continue;
            batch.add(d);
            if (batch.size() == 4) break;
        }
        return batch;
    }

    private void readStack(ScanWorld world, int tx, int tz, long windows, String why) throws Exception {
        readStacks(world, List.of(new IndexWriter.Dirty(tx, tz, windows, 0, 0, 0)), why, false);
    }

    private void readStacks(ScanWorld world, List<IndexWriter.Dirty> batch, String why, boolean changed) throws Exception {
        long scannedAt = System.currentTimeMillis() / 1000;
        world.source.clear();
        if (changed) world.reader.beginRecheck();
        else world.reader.reset();
        world.source.lenient(false);
        Map<Grouping.TileKey, TileResult> updates = new HashMap<>();
        List<int[]> completed = new ArrayList<>();
        Detector.Stored stored = (x, y, z) -> {
            Grouping.TileKey key = new Grouping.TileKey(x, y, z);
            if (updates.containsKey(key)) return updates.get(key);
            return writer.tiles(world.worldId, List.of(key)).get(key);
        };
        budget.rechecking(changed);
        try {
            for (IndexWriter.Dirty request : batch) {
                int tx = request.tx(), tz = request.tz();
                activity = "reading " + world.name + " around " + (tx * TILE + TILE / 2) + ", "
                        + (tz * TILE + TILE / 2) + " (" + why + ")";
                pace();
                // scan_column means the WHOLE stack is current. Never mark a new stack
                // complete after only looking at the Y window of a single edit.
                long windows = request.windows();
                if (windows != 0 && !writer.stackScanned(world.worldId, tx, tz)) windows = 0;
                long started = System.nanoTime();
                Detector.StackScan scan;
                try {
                    scan = detector.scanStack(world.source, tx, tz, windows, stored, this::pace);
                } catch (IOException e) {
                    world.notBefore.put(stack(tx, tz), System.currentTimeMillis() / 1000 + 30);
                    world.knownScanned.remove(stack(tx, tz));
                    lastError = e.getMessage();
                    if (!changed) world.changed.whole(tx, tz, scannedAt);
                    continue;
                }
                for (TileResult tile : scan.tiles) {
                    updates.put(new Grouping.TileKey(tile.tx, tile.ty, tile.tz), tile);
                }
                completed.add(new int[]{tx, tz});
                tilesJudged += scan.judgedTiles;
                if (scan.judgedTiles > 0) judgeNanos += System.nanoTime() - started;
            }
            if (completed.isEmpty()) return;
            writer.writeTiles(world.worldId, updates.values(), completed, scannedAt);
            for (int[] pos : completed) {
                long key = stack(pos[0], pos[1]);
                world.knownScanned.add(key);
                world.notBefore.remove(key);
            }
            stacksRead += completed.size();
            if (changed) {
                recheckBatches++;
                recheckedStacks += completed.size();
            }
            if (world.dirtyStacks > 0) world.dirtyStacks = writer.dirtyCount(world.worldId);
        } finally {
            budget.rechecking(false);
            world.reader.reset();
            world.source.clear();
        }
    }

    /** Reads the next region of a world that has not been read as a whole; false when none is left. */
    private boolean readNextRegion(ScanWorld world) throws Exception {
        if (!world.listed) {
            world.regionsLeft.clear();
            List<int[]> regions = world.files.regions();
            // From the spawn outwards: what most people will look up first is indexed first.
            regions.sort((a, b) -> Long.compare(distance(world, a), distance(world, b)));
            int read = 0;
            for (int[] region : regions) {
                if (world.regionsDone.contains(region[0] + "." + region[1])) {
                    read++;
                } else {
                    world.regionsLeft.add(region);
                }
            }
            world.regionsTotal = regions.size();
            world.regionsRead = read;
            world.listed = true;
            store.setMeta("whole_world:" + world.name, "1");
        }
        int[] region = world.regionsLeft.poll();
        if (region == null) {
            world.wholeWorld = false;
            store.setMeta("whole_world:" + world.name, "0");
            plugin.getLogger().info("The whole of " + world.name + " has been read: " + world.regionsTotal + " regions");
            return false;
        }
        activity = "reading " + world.name + " region " + region[0] + ", " + region[1] + " (" + (world.regionsRead + 1)
                + " of " + world.regionsTotal + ")";
        long scannedAt = System.currentTimeMillis() / 1000;
        world.source.clear();
        world.reader.reset();
        world.source.lenient(true);
        long started = System.nanoTime();
        Detector.RegionScan scan = detector.scanRegion(world.source, region[0], region[1], this::pace);
        writer.writeRegion(world.worldId, scan, scannedAt);
        if (world.dirtyStacks > 0) world.dirtyStacks = writer.dirtyCount(world.worldId);
        world.regionsDone.add(region[0] + "." + region[1]);
        store.setMeta(doneKey(bundle, world), String.join(",", world.regionsDone));
        world.regionsRead++;
        regionsRead++;
        tilesJudged += scan.judgedTiles;
        if (scan.judgedTiles > 0) {
            judgeNanos += System.nanoTime() - started;
        }
        for (int[] stack : scan.stacks) {
            world.knownScanned.add(stack(stack[0], stack[1]));
        }
        return true;
    }

    private static long distance(ScanWorld world, int[] region) {
        long dx = region[0] * 512L + 256 - world.spawnX, dz = region[1] * 512L + 256 - world.spawnZ;
        return dx * dx + dz * dz;
    }

    /**
     * Called before every run of a model: rests in proportion to the work since the last call,
     * and waits while the server is short of time or the scanner is paused.
     */
    private void pace() throws InterruptedException {
        TimeUnit.NANOSECONDS.sleep(budget.remainingNanos());
        String doing = activity;
        while (running && (paused || tickMillis > maxTickMillis)) {
            if (!paused) {
                activity = String.format("waiting for the server (%.0f ms per tick)", tickMillis);
            }
            Thread.sleep(250);
        }
        activity = doing;
        if (!running) {
            throw new InterruptedException("the scanner is stopping");
        }
    }
}
