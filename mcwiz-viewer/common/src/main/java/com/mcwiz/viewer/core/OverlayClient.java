package com.mcwiz.viewer.core;

import java.io.IOException;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * What the viewer knows of the server's index: the parts around the player and the masks it has loaded.
 *
 * <p>It speaks {@link OverlayProtocol} through a {@link Transport} and is driven by three calls: {@link #tick} once
 * a game tick, {@link #onMessage} for every message on the channel, {@link #onDisconnect} when the world is left.
 * Everything runs on the client thread; the renderer reads {@link #loadedParts()} on the same thread or on the
 * render thread of a game that renders on its client thread. The class has no Minecraft dependencies.
 */
public final class OverlayClient {
    /** How the bytes get to the server. */
    public interface Transport {
        /** True once the server has said that it listens on the channel. */
        boolean canSend();

        void send(byte[] message);
    }

    public static final int MIN_RADIUS = 32;
    public static final int MAX_RADIUS = 512;
    public static final int DEFAULT_RADIUS = 256;
    /** Extra prefetch margin in auto mode to cover the server's 32-block snapshot move threshold. */
    public static final int AUTO_PREFETCH_BLOCKS = 32;
    private static final int DEFAULT_Y_MIN = -64;

    /** What the client keeps. When a limit is reached the nearest parts stay ({@link MaskCachePlan}). */
    private static final int MAX_PARTS = 4096;
    private static final long MAX_BYTES = 128L * 1024 * 1024;
    /** A loaded part gives way to a missing one only if that one is nearer by at least this many blocks. */
    private static final double REPLACE_MARGIN_BLOCKS = 32.0;
    private static final int MAX_REQUESTS_PER_TICK = 12;
    private static final int MAX_PENDING_REQUESTS = 128;
    private static final long REQUEST_EXPIRE_TICKS = 20L * 20L;
    private static final long FAILED_RETRY_TICKS = 20L * 10L;
    private static final long HELLO_RETRY_TICKS = 20L * 5L;
    /** A tick long before any real one, for "not yet". */
    private static final long NEVER = -1_000_000L;

    private final Transport transport;
    private final PartColors colors = new PartColors();

    private boolean enabled = true;
    private boolean autoRadius = true;
    private int manualRadius = DEFAULT_RADIUS;
    private int chunkDistanceBlocks = DEFAULT_RADIUS;
    private long tick;
    private int revision;
    private long cachedBytes;

    private boolean greeted;
    private long helloAt = NEVER;
    private int greetedRadius;
    private int yMin = DEFAULT_Y_MIN;
    private int serverMaxRadius = MAX_RADIUS;
    private String bundle = "";
    private String notice = "";
    private boolean demo;

    private Map<OverlayProtocol.PartKey, OverlayProtocol.IndexRow> index = new LinkedHashMap<>();
    private int incomingSequence = -1;
    private Map<OverlayProtocol.PartKey, OverlayProtocol.IndexRow> incoming;
    private final Map<OverlayProtocol.PartKey, OverlayPart> parts = new LinkedHashMap<>();
    private final Map<OverlayProtocol.PartKey, Long> requested = new HashMap<>();
    private final Map<OverlayProtocol.PartKey, Long> failed = new HashMap<>();
    private final Map<OverlayProtocol.PartKey, byte[]> assembling = new HashMap<>();
    private final Map<OverlayProtocol.PartKey, Integer> assembled = new HashMap<>();

    public OverlayClient(Transport transport) {
        this.transport = transport;
    }

    /** Once a game tick while a world is loaded, with the player's position. */
    public void tick(double x, double y, double z) {
        tick(x, y, z, chunkDistanceBlocks);
    }

    /** Once a game tick while a world is loaded, with the player's position and effective chunk render distance. */
    public void tick(double x, double y, double z, int chunkDistanceBlocks) {
        if (chunkDistanceBlocks > 0) {
            this.chunkDistanceBlocks = clampRadius(chunkDistanceBlocks);
        }
        tick++;
        requested.entrySet().removeIf(entry -> {
            if (tick - entry.getValue() <= REQUEST_EXPIRE_TICKS) return false;
            // A partial reply must not keep this tile out of the request queue forever.
            assembling.remove(entry.getKey());
            assembled.remove(entry.getKey());
            return true;
        });
        failed.values().removeIf(until -> until <= tick);
        if (!enabled || demo) return;
        if (!transport.canSend()) return;
        int desired = streamRadius();
        if (!greeted || greetedRadius != desired) {
            if (tick - helloAt < HELLO_RETRY_TICKS && greetedRadius == desired) return;
            helloAt = tick;
            greetedRadius = desired;
            transport.send(OverlayProtocol.hello(desired));
            return;
        }
        requestParts(x, y, z);
    }

    /** A message from the server on the overlay channel. A message that cannot be read is dropped. */
    public void onMessage(byte[] message) {
        // Ignore queued packets after BYE, including snapshots that would replace the local demo.
        if (!enabled || demo || helloAt == NEVER) return;
        try {
            switch (OverlayProtocol.type(message)) {
                case OverlayProtocol.WELCOME -> {
                    OverlayProtocol.Welcome welcome = OverlayProtocol.readWelcome(message);
                    greeted = true;
                    yMin = welcome.yMin();
                    serverMaxRadius = welcome.maxRadius();
                    bundle = welcome.bundle();
                    notice = welcome.version() == OverlayProtocol.VERSION ? ""
                            : "the server speaks protocol " + welcome.version() + ", this viewer "
                            + OverlayProtocol.VERSION;
                }
                case OverlayProtocol.INDEX_BEGIN -> {
                    incomingSequence = OverlayProtocol.readIndexBegin(message)[0];
                    incoming = new LinkedHashMap<>();
                }
                case OverlayProtocol.INDEX_ROWS -> {
                    if (incoming == null || OverlayProtocol.readIndexSequence(message) != incomingSequence) return;
                    for (OverlayProtocol.IndexRow row : OverlayProtocol.readIndexRows(message)) {
                        incoming.put(row.key(), row);
                    }
                }
                case OverlayProtocol.INDEX_END -> {
                    if (incoming == null || OverlayProtocol.readIndexSequence(message) != incomingSequence) return;
                    replaceIndex(incoming);
                    incoming = null;
                }
                case OverlayProtocol.PART -> receive(OverlayProtocol.readPart(message));
                case OverlayProtocol.NOTICE -> notice = OverlayProtocol.readNotice(message);
                default -> {
                }
            }
        } catch (IOException | RuntimeException e) {
            notice = "unreadable message from the server: " + e.getMessage();
        }
    }

    /** The world was left: everything learnt from the server is forgotten. */
    public void onDisconnect() {
        resetWorld(false);
    }

    private void resetWorld(boolean localDemo) {
        greeted = false;
        helloAt = NEVER;
        yMin = DEFAULT_Y_MIN;
        serverMaxRadius = MAX_RADIUS;
        notice = "";
        bundle = "";
        demo = localDemo;
        index = new LinkedHashMap<>();
        incoming = null;
        clear();
        colors.reset();
    }

    public boolean isEnabled() {
        return enabled;
    }

    public void setEnabled(boolean value) {
        if (enabled == value) return;
        enabled = value;
        if (!value && !demo) {
            // BYE discards the server's queue. Keep complete masks, but never wait for an old reply.
            leaveStream();
            incoming = null;
            cancelTransfers();
        }
    }

    private void leaveStream() {
        boolean sendBye = helloAt != NEVER && transport.canSend();
        greeted = false;
        helloAt = NEVER;
        if (sendBye) transport.send(OverlayProtocol.bye());
    }

    public boolean isAutoRadius() {
        return autoRadius;
    }

    /** Switches radius back to automatic mode, following the client's effective chunk render distance. */
    public void setAutoRadius() {
        autoRadius = true;
    }

    /** The requested radius before the server's cap: chunk distance in auto mode, or the fixed manual radius. */
    public int radius() {
        return autoRadius ? chunkDistanceBlocks : manualRadius;
    }

    /** Sets a fixed manual radius in blocks (leaving auto mode) and returns the clamped value. */
    public int setRadius(int blocks) {
        autoRadius = false;
        manualRadius = clampRadius(blocks);
        return manualRadius;
    }

    public int serverMaxRadius() {
        return serverMaxRadius;
    }

    /** The radius asked from the server: in auto mode includes a small prefetch margin for smooth movement. */
    public int streamRadius() {
        return autoRadius ? clampRadius(chunkDistanceBlocks + AUTO_PREFETCH_BLOCKS) : manualRadius;
    }

    /** The radius parts are drawn within: the smaller of what was asked for and what the server allows. */
    public int effectiveRadius() {
        return Math.min(radius(), serverMaxRadius);
    }

    /** The radius parts are streamed and cached within, capped by what the server allows. */
    public int effectiveStreamRadius() {
        return Math.min(streamRadius(), serverMaxRadius);
    }

    private static int clampRadius(int blocks) {
        return Math.max(MIN_RADIUS, Math.min(blocks, MAX_RADIUS));
    }

    /** Changes whenever the set of loaded parts does. */
    public int revision() {
        return revision;
    }

    public PartColors colors() {
        return colors;
    }

    /** The loaded parts that the server still lists. The list is a copy. */
    public List<OverlayPart> loadedParts() {
        return new ArrayList<>(parts.values());
    }

    public int loadedCount() {
        return parts.size();
    }

    public int pendingCount() {
        return requested.size(); // A request stays pending until its last piece arrives.
    }

    /** Drops every loaded mask; they are asked for again. What the server listed stays. */
    public void clear() {
        parts.clear();
        cancelTransfers();
        cachedBytes = 0;
        revision++;
    }

    private void cancelTransfers() {
        requested.clear();
        failed.clear();
        assembling.clear();
        assembled.clear();
    }

    public String statusText() {
        long voxels = 0;
        for (OverlayPart part : parts.values()) {
            voxels += part.voxels();
        }
        String source = demo ? "demo" : !transport.canSend() ? "no MCwiz plugin on this server"
                : !greeted ? "waiting for the server" : "server " + (bundle.isEmpty() ? "?" : bundle);
        int requestedRadius = radius();
        String radiusLabel = autoRadius
                ? "auto (" + requestedRadius
                        + (serverMaxRadius < requestedRadius ? ", server allows " + serverMaxRadius : "") + ")"
                : requestedRadius
                        + (serverMaxRadius < requestedRadius ? " (server allows " + serverMaxRadius + ")" : "");
        return "MCwiz overlay " + (enabled ? "on" : "off")
                + ", radius " + radiusLabel
                + ", " + source
                + ", parts listed " + index.size() + ", loaded " + parts.size()
                + ", asked for " + pendingCount() + ", failed " + failed.size()
                + ", blocks " + voxels + ", cache " + (cachedBytes / 1024 / 1024) + " MiB"
                + (notice.isEmpty() ? "" : " [" + notice + "]");
    }

    /**
     * Shows made-up objects around a point without any server, to check a port: a hollow sphere on the next
     * corner of four tiles to the east, drawn from several parts in one colour, and beside the point three bars
     * of 3, 5, and 7 blocks along x, y, and z from one corner, which tell whether the axes are the right way
     * round.
     */
    public void startDemo(double x, double y, double z) {
        leaveStream();
        resetWorld(true);
        int baseX = (int) Math.floor(x);
        int baseY = (int) Math.floor(y);
        int baseZ = (int) Math.floor(z);
        Map<OverlayProtocol.PartKey, BitSet> voxels = new LinkedHashMap<>();
        // The sphere sits on a corner where four tiles meet, so that it is drawn from several parts.
        int radius = 20;
        int cx = (Math.floorDiv(baseX, OverlayProtocol.TILE) + 1) * OverlayProtocol.TILE;
        int cz = Math.floorDiv(baseZ + OverlayProtocol.TILE / 2, OverlayProtocol.TILE) * OverlayProtocol.TILE;
        int cy = baseY + 24;
        for (int dx = -radius; dx <= radius; dx++) {
            for (int dy = -radius; dy <= radius; dy++) {
                for (int dz = -radius; dz <= radius; dz++) {
                    int distance = dx * dx + dy * dy + dz * dz;
                    if (distance <= radius * radius && distance >= (radius - 2) * (radius - 2)) {
                        demoVoxel(voxels, -1L, cx + dx, cy + dy, cz + dz);
                    }
                }
            }
        }
        int ox = baseX + 4;
        int oy = baseY + 2;
        int oz = baseZ + 4;
        for (int i = 0; i < 3; i++) demoVoxel(voxels, -2L, ox + i, oy, oz);
        for (int i = 0; i < 5; i++) demoVoxel(voxels, -2L, ox, oy + i, oz);
        for (int i = 0; i < 7; i++) demoVoxel(voxels, -2L, ox, oy, oz + i);

        Map<Long, Integer> objectVoxels = new HashMap<>();
        for (Map.Entry<OverlayProtocol.PartKey, BitSet> entry : voxels.entrySet()) {
            objectVoxels.merge(entry.getKey().objectId(), entry.getValue().cardinality(), Integer::sum);
        }
        Map<OverlayProtocol.PartKey, OverlayProtocol.IndexRow> rows = new LinkedHashMap<>();
        for (Map.Entry<OverlayProtocol.PartKey, BitSet> entry : voxels.entrySet()) {
            OverlayProtocol.PartKey key = entry.getKey();
            rows.put(key, new OverlayProtocol.IndexRow(
                    key, entry.getValue().cardinality(), objectVoxels.get(key.objectId())));
        }
        replaceIndex(rows);
        for (Map.Entry<OverlayProtocol.PartKey, BitSet> entry : voxels.entrySet()) {
            store(entry.getKey(), entry.getValue());
        }
    }

    public boolean isDemo() {
        return demo;
    }

    public void stopDemo() {
        if (demo) resetWorld(false);
    }

    private void demoVoxel(Map<OverlayProtocol.PartKey, BitSet> voxels, long objectId, int x, int y, int z) {
        int tx = Math.floorDiv(x, OverlayProtocol.TILE);
        int ty = Math.floorDiv(y - yMin, OverlayProtocol.TILE);
        int tz = Math.floorDiv(z, OverlayProtocol.TILE);
        OverlayProtocol.PartKey key = new OverlayProtocol.PartKey(objectId, tx, ty, tz, 1L);
        voxels.computeIfAbsent(key, k -> new BitSet(OverlayProtocol.TILE_BITS)).set(OverlayPart.bitIndex(
                Math.floorMod(x, OverlayProtocol.TILE),
                Math.floorMod(y - yMin, OverlayProtocol.TILE),
                Math.floorMod(z, OverlayProtocol.TILE)));
    }

    private void replaceIndex(Map<OverlayProtocol.PartKey, OverlayProtocol.IndexRow> rows) {
        index = rows;
        colors.update(rows.values());
        boolean changed = false;
        for (var iterator = parts.entrySet().iterator(); iterator.hasNext(); ) {
            var entry = iterator.next();
            if (rows.containsKey(entry.getKey())) continue;
            cachedBytes -= entry.getValue().memoryBytes();
            iterator.remove();
            changed = true;
        }
        requested.keySet().retainAll(rows.keySet());
        failed.keySet().retainAll(rows.keySet());
        assembling.keySet().retainAll(rows.keySet());
        assembled.keySet().retainAll(rows.keySet());
        if (changed) revision++;
    }

    private void receive(OverlayProtocol.PartPiece piece) throws IOException {
        OverlayProtocol.PartKey key = piece.key();
        if (!index.containsKey(key) || !requested.containsKey(key)) return;
        if (!piece.present()) {
            fail(key);
            return;
        }
        byte[] buffer = assembling.get(key);
        if (piece.offset() == 0) {
            buffer = new byte[piece.totalBytes()];
            assembling.put(key, buffer);
            assembled.put(key, 0);
        }
        if (buffer == null || buffer.length != piece.totalBytes() || piece.offset() != assembled.get(key)) {
            fail(key);
            return;
        }
        requested.put(key, tick);
        System.arraycopy(piece.bytes(), 0, buffer, piece.offset(), piece.bytes().length);
        int have = assembled.merge(key, piece.bytes().length, Integer::sum);
        if (have < buffer.length) return;
        assembling.remove(key);
        assembled.remove(key);
        requested.remove(key);
        try {
            store(key, OverlayPart.inflate(buffer));
        } catch (IOException e) {
            fail(key);
        }
    }

    private void store(OverlayProtocol.PartKey key, BitSet bits) {
        OverlayProtocol.IndexRow row = index.get(key);
        OverlayPart part = new OverlayPart(key, yMin, row == null ? bits.cardinality() : row.objectVoxels(), bits);
        OverlayPart old = parts.put(key, part);
        if (old != null) cachedBytes -= old.memoryBytes();
        cachedBytes += part.memoryBytes();
        revision++;
    }

    private void fail(OverlayProtocol.PartKey key) {
        assembling.remove(key);
        assembled.remove(key);
        requested.remove(key);
        failed.put(key, tick + FAILED_RETRY_TICKS);
    }

    /**
     * Asks the server for the listed parts that are not here yet, nearest first, and drops loaded ones when the
     * cache is full. Which ones is up to {@link MaskCachePlan}.
     */
    private void requestParts(double x, double y, double z) {
        double reach = effectiveStreamRadius();
        double reachSq = reach * reach;
        List<Wanted> wanted = new ArrayList<>();
        for (OverlayProtocol.PartKey key : index.keySet()) {
            if (parts.containsKey(key) || requested.containsKey(key) || assembling.containsKey(key)
                    || failed.containsKey(key)) {
                continue;
            }
            int ox = key.tx() * OverlayProtocol.TILE, oz = key.tz() * OverlayProtocol.TILE;
            if (OverlayPart.horizontalDistanceSq(ox, oz, x, z) > reachSq) continue;
            // Keep the 3D ordering for bandwidth and cache limits.
            wanted.add(new Wanted(key, OverlayPart.boxDistanceSq(
                    ox, yMin + key.ty() * OverlayProtocol.TILE, oz, x, y, z)));
        }
        int budget = Math.max(0, Math.min(MAX_REQUESTS_PER_TICK, MAX_PENDING_REQUESTS - pendingCount()));
        boolean overfull = parts.size() > MAX_PARTS || cachedBytes > MAX_BYTES;
        if (!overfull && (wanted.isEmpty() || budget == 0)) return;
        wanted.sort(Comparator.comparingDouble(Wanted::distanceSq));

        double[] wantedDistance = new double[wanted.size()];
        long[] wantedBytes = new long[wanted.size()];
        for (int i = 0; i < wantedDistance.length; i++) {
            wantedDistance[i] = Math.sqrt(wanted.get(i).distanceSq());
            wantedBytes[i] = OverlayProtocol.TILE_BYTES;
        }
        List<OverlayPart> loaded = new ArrayList<>(parts.values());
        double[] loadedDistance = new double[loaded.size()];
        long[] loadedBytes = new long[loaded.size()];
        for (int i = 0; i < loadedDistance.length; i++) {
            loadedDistance[i] = Math.sqrt(loaded.get(i).distanceSq(x, y, z));
            loadedBytes[i] = loaded.get(i).memoryBytes();
        }
        MaskCachePlan.Plan plan = MaskCachePlan.plan(
                wantedDistance, wantedBytes, loadedDistance, loadedBytes,
                pendingCount(), (long) pendingCount() * OverlayProtocol.TILE_BYTES,
                MAX_PARTS, MAX_BYTES, budget, REPLACE_MARGIN_BLOCKS);
        for (int i : plan.evict()) {
            OverlayPart part = loaded.get(i);
            parts.remove(part.key());
            cachedBytes -= part.memoryBytes();
            revision++;
        }
        if (plan.requests() == 0) return;
        List<OverlayProtocol.PartKey> keys = new ArrayList<>(plan.requests());
        for (Wanted want : wanted.subList(0, plan.requests())) {
            requested.put(want.key(), tick);
            keys.add(want.key());
        }
        transport.send(OverlayProtocol.request(keys));
    }

    private record Wanted(OverlayProtocol.PartKey key, double distanceSq) {
    }
}
