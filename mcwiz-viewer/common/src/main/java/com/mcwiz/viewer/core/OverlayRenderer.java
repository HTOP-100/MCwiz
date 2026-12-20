package com.mcwiz.viewer.core;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Decides what the overlay draws in a frame, and keeps the meshes.
 *
 * <p>A part is meshed once, off the render thread: its faces are merged into rectangles ({@link MaskMesher}) and
 * baked into vertices, which the game-specific side ({@link Gpu}) puts on the graphics card. Drawing a part is
 * then one draw call. The faces of one part share a colour and do not write depth, so nothing is sorted per face;
 * the parts are handed back from the farthest to the nearest, which is the order to blend them in.
 *
 * <p>The class has no Minecraft dependencies. {@code H} is whatever the game side keeps for a mesh on the card.
 * {@link #frame} and {@link #releaseAll} must be called on the thread that may talk to the card.
 */
public final class OverlayRenderer<H> {
    /** The game-specific half: vertex buffers on the graphics card. */
    public interface Gpu<H> {
        /**
         * Puts a mesh on the card. The vertices are {@code quadCount * 4} of 16 bytes each: three floats of
         * position in the part's own coordinates (0..64, exactly on the voxel grid), then four
         * bytes of white colour, in native byte order. Every four are one quad, counter-clockwise seen from
         * outside, like the game's block faces.
         */
        H upload(ByteBuffer vertices, int quadCount);

        void release(H handle);
    }

    /**
     * One draw call. The offset is the part's origin relative to the camera, taken in doubles before it became
     * floats; the colour applies to every vertex.
     */
    public record Draw<H>(H handle, int quadCount, float offsetX, float offsetY, float offsetZ,
                          float red, float green, float blue, float alpha) {
    }

    // A normal offset separates perpendicular faces. Each version biases only the depth test.
    public static final float FACE_OFFSET = 0.0f;
    /** Safety cap for a single part. A part that hits it is drawn incomplete. */
    private static final int MAX_QUADS_PER_PART = 500_000;
    /** Quads kept on the graphics card, 64 bytes each. Beyond it the farthest parts are not drawn. */
    private static final long MAX_RESIDENT_QUADS = 4_000_000L;
    private static final int MAX_BAKES_IN_FLIGHT = 8;
    /** Finished meshes are handed to the graphics card at most this much per frame, and at least one. */
    private static final int MAX_UPLOAD_BYTES_PER_FRAME = 4 << 20;
    /** A part keeps its mesh this far beyond the distance it is drawn to, so a step back does not mesh it again. */
    private static final int KEEP_MARGIN_BLOCKS = 64;

    private final ExecutorService bakers = Executors.newFixedThreadPool(2, runnable -> {
        Thread thread = new Thread(runnable, "MCwiz mask mesher");
        thread.setDaemon(true);
        thread.setPriority(Thread.NORM_PRIORITY - 1);
        return thread;
    });
    private final Map<OverlayProtocol.PartKey, Entry<H>> entries = new HashMap<>();
    private long frame;
    private int baking;
    private boolean limited;
    private String stats = "";

    /**
     * The draw calls of this frame, farthest first. Parts without a mesh yet are meshed in the background and
     * show up a few frames later.
     *
     * @param renderDistanceBlocks the client's effective chunk render distance in blocks
     */
    public List<Draw<H>> frame(OverlayClient client, Gpu<H> gpu, double camX, double camY, double camZ,
                               float lookX, float lookY, float lookZ, int renderDistanceBlocks) {
        return frame(client, gpu, camX, camY, camZ, lookX, lookY, lookZ, renderDistanceBlocks, null);
    }

    /**
     * The draw calls of this frame, farthest first. In automatic radius mode ({@link OverlayClient#isAutoRadius}),
     * a part is drawn as soon as at least one 16x16 chunk containing its voxels is loaded (when {@code loadedChunks}
     * is non-null) and lies within the client's effective render distance; in manual radius mode, parts are drawn up
     * to the configured radius (capped by the server) even beyond loaded chunks.
     *
     * @param renderDistanceBlocks the client's effective chunk render distance in blocks
     * @param loadedChunks         optional check for whether a chunk is loaded on the client
     */
    public List<Draw<H>> frame(OverlayClient client, Gpu<H> gpu, double camX, double camY, double camZ,
                               float lookX, float lookY, float lookZ, int renderDistanceBlocks,
                               OverlayPart.ChunkCheck loadedChunks) {
        if (!client.isEnabled()) {
            releaseAll(gpu);
            return List.of();
        }
        boolean chunkLimited = client.isAutoRadius() && !client.isDemo();
        int reach;
        OverlayPart.ChunkCheck visibleChunks = null;
        if (chunkLimited) {
            int chunkReach = Math.max(OverlayClient.MIN_RADIUS, renderDistanceBlocks);
            reach = Math.min(client.effectiveRadius(), chunkReach);
            // Draw a 64x64 tile whenever at least one of its occupied 16x16 chunks is loaded and touches the
            // client's render-distance circle, so visible builds near the horizon are never left unmasked.
            double reachSqLimit = (double) reach * reach;
            visibleChunks = (cx, cz) -> {
                if (loadedChunks != null && !loadedChunks.isLoaded(cx, cz)) return false;
                double dx = chunkGap(cx * 16.0, camX);
                double dz = chunkGap(cz * 16.0, camZ);
                return dx * dx + dz * dz <= reachSqLimit;
            };
        } else {
            // Manual radius (or local demo) may intentionally exceed chunk distance, up to the server's limit.
            reach = client.effectiveRadius() + 64;
        }
        double reachSq = (double) reach * reach;
        double keep = Math.max(reach, client.effectiveStreamRadius()) + KEEP_MARGIN_BLOCKS;
        double keepSq = keep * keep;

        List<Candidate> nearestFirst = new ArrayList<>();
        for (OverlayPart part : client.loadedParts()) {
            double horizontalSq = OverlayPart.horizontalDistanceSq(part.originX(), part.originZ(), camX, camZ);
            if (horizontalSq <= keepSq) {
                nearestFirst.add(new Candidate(part, part.distanceSq(camX, camY, camZ), horizontalSq));
            }
        }
        // Several parts hold the camera in their boxes, all at distance zero; the key settles their order.
        nearestFirst.sort(Comparator.comparingDouble(Candidate::distanceSq)
                .thenComparingLong(candidate -> candidate.part().objectId())
                .thenComparingInt(candidate -> candidate.part().key().tx())
                .thenComparingInt(candidate -> candidate.part().key().ty())
                .thenComparingInt(candidate -> candidate.part().key().tz()));

        frame++;
        List<Draw<H>> draws = new ArrayList<>();
        long residentQuads = 0;
        long drawnQuads = 0;
        int uploadedBytes = 0;
        limited = false;
        for (Candidate candidate : nearestFirst) {
            OverlayPart part = candidate.part();
            Entry<H> entry = entries.get(part.key());
            if (residentQuads >= MAX_RESIDENT_QUADS) {
                // Out of budget: whatever lies farther gives its memory back.
                limited = true;
                if (entry != null) {
                    release(entry, gpu);
                    entries.remove(part.key());
                }
                continue;
            }
            if (entry == null) {
                if (baking >= MAX_BAKES_IN_FLIGHT) continue;
                entry = new Entry<>();
                entry.baking = bakers.submit(() -> bake(part));
                baking++;
                entries.put(part.key(), entry);
            }
            entry.seenFrame = frame;
            if (entry.baking != null) {
                if (!entry.baking.isDone()) continue;
                if (uploadedBytes >= MAX_UPLOAD_BYTES_PER_FRAME) continue;
                uploadedBytes += upload(entry, gpu);
            }
            limited |= entry.truncated;
            residentQuads += entry.quadCount;
            if (entry.handle == null) continue;
            if (candidate.horizontalSq() > reachSq || isBehindCamera(part, camX, camY, camZ, lookX, lookY, lookZ)) {
                continue;
            }
            if (visibleChunks != null && !part.anyOccupiedChunkLoaded(visibleChunks)) {
                continue;
            }
            PartColors.Color color = client.colors().of(part.objectId());
            draws.add(new Draw<>(entry.handle, entry.quadCount,
                    (float) (part.originX() - camX), (float) (part.originY() - camY),
                    (float) (part.originZ() - camZ),
                    color.r(), color.g(), color.b(), color.a()));
            drawnQuads += entry.quadCount;
        }
        Iterator<Entry<H>> iterator = entries.values().iterator();
        while (iterator.hasNext()) {
            Entry<H> entry = iterator.next();
            if (entry.seenFrame == frame) continue;
            release(entry, gpu);
            iterator.remove();
        }
        stats = "drawn " + draws.size() + " parts, " + drawnQuads + " quads; on the card " + residentQuads
                + " quads; meshing " + baking + (limited ? "; render limit reached" : "");
        // Collected nearest first; blending wants the farthest first.
        java.util.Collections.reverse(draws);
        return draws;
    }

    /** Drops every mesh, so that each part is meshed again. */
    public void releaseAll(Gpu<H> gpu) {
        if (entries.isEmpty()) return;
        for (Entry<H> entry : entries.values()) {
            release(entry, gpu);
        }
        entries.clear();
        stats = "";
    }

    /** What the last frame did, for the status line. */
    public String stats() {
        return stats;
    }

    /** Runs on a mesher thread. A part never changes once it is loaded, so reading it there is safe. */
    private static Baked bake(OverlayPart part) {
        MaskMesher.Mesh mesh = MaskMesher.build(
                OverlayProtocol.TILE, OverlayProtocol.TILE, OverlayProtocol.TILE, part::hasLocal, MAX_QUADS_PER_PART);
        return new Baked(MaskMesher.bake(mesh, FACE_OFFSET), mesh.quadCount(), mesh.truncated());
    }

    /** Moves a finished mesh to the graphics card. Returns the bytes sent. */
    private int upload(Entry<H> entry, Gpu<H> gpu) {
        Baked baked = null;
        try {
            baked = entry.baking.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } catch (ExecutionException | CancellationException e) {
            // Counted below as a part that is drawn incomplete.
        }
        entry.baking = null;
        baking--;
        if (baked == null) {
            entry.truncated = true;
            return 0;
        }
        entry.quadCount = baked.quadCount();
        entry.truncated = baked.truncated();
        if (baked.quadCount() == 0) return 0;
        int bytes = baked.vertices().remaining();
        entry.handle = gpu.upload(baked.vertices(), baked.quadCount());
        return bytes;
    }

    private void release(Entry<H> entry, Gpu<H> gpu) {
        if (entry.baking != null) {
            entry.baking.cancel(false);
            entry.baking = null;
            baking--;
        }
        if (entry.handle != null) {
            gpu.release(entry.handle);
            entry.handle = null;
        }
    }

    private static double chunkGap(double min, double value) {
        if (value < min) return min - value;
        double max = min + 16.0;
        return value > max ? value - max : 0.0;
    }

    /** True when all eight corners of the part's box lie behind the camera plane. */
    private static boolean isBehindCamera(OverlayPart part, double camX, double camY, double camZ,
                                          float lookX, float lookY, float lookZ) {
        double x0 = part.originX() - camX;
        double y0 = part.originY() - camY;
        double z0 = part.originZ() - camZ;
        double x1 = x0 + OverlayProtocol.TILE;
        double y1 = y0 + OverlayProtocol.TILE;
        double z1 = z0 + OverlayProtocol.TILE;
        // The corner farthest along the look direction decides.
        double farthest = lookX * (lookX >= 0 ? x1 : x0) + lookY * (lookY >= 0 ? y1 : y0)
                + lookZ * (lookZ >= 0 ? z1 : z0);
        return farthest < 0.0;
    }

    /** The mesh of one part: being made, on the graphics card, or empty. */
    private static final class Entry<H> {
        private Future<Baked> baking;
        private H handle;
        private int quadCount;
        private boolean truncated;
        private long seenFrame;
    }

    private record Baked(ByteBuffer vertices, int quadCount, boolean truncated) {
    }

    private record Candidate(OverlayPart part, double distanceSq, double horizontalSq) {
    }
}
