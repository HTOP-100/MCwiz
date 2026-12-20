package com.mcwiz.labeler.proposals;

import com.mcwiz.labeler.MCwizLabelerClient;
import com.mojang.blaze3d.buffers.GpuBuffer;
import com.mojang.blaze3d.buffers.GpuBufferSlice;
import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.systems.RenderPass;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.textures.GpuTextureView;
import com.mojang.blaze3d.vertex.VertexFormat;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderContext;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.DynamicUniforms;
import net.minecraft.client.renderer.RenderPipelines;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.phys.Vec3;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.joml.Vector4f;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.OptionalDouble;
import java.util.OptionalInt;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Draws proposal masks as translucent shells.
 *
 * <p>A mask is meshed once, off the render thread: its faces are merged into rectangles ({@link MaskMesher}) and
 * written into a vertex buffer that stays on the graphics card. Drawing a mask is then one draw call whatever its
 * size, and the card itself drops the faces turned away from the camera. Nothing is sorted per face. The faces of
 * one mask share a colour and do not write depth, so the order in which they blend does not matter; the masks are
 * drawn from the farthest to the nearest.
 */
public final class ProposalMaskHologramRenderer {
    /** Safety cap for a single mask, 32 MB of vertices. A mask that hits it is drawn incomplete. */
    private static final int MAX_QUADS_PER_MASK = 500_000;
    /** Quads kept on the graphics card, 64 bytes each. Beyond it the farthest masks are not drawn. */
    private static final long MAX_RESIDENT_QUADS = 4_000_000L;
    private static final int MAX_BAKES_IN_FLIGHT = 8;
    /** Finished meshes are handed to the graphics card on the render thread, at least one per frame. */
    private static final int MAX_UPLOAD_BYTES_PER_FRAME = 4 << 20;
    /** A mask keeps its mesh this far beyond the distance it is drawn to, so a step back does not mesh it again. */
    private static final int KEEP_MARGIN_BLOCKS = 64;
    private static final int INDICES_PER_QUAD = 6;

    /** The game's translucent position-colour quads, with back faces culled and without writing depth. */
    private static final RenderPipeline PIPELINE = RenderPipeline.builder(RenderPipelines.DEBUG_FILLED_SNIPPET)
            .withLocation(ResourceLocation.fromNamespaceAndPath("mcwiz_labeler", "pipeline/proposal_mask"))
            .withCull(true)
            // Pull fragments towards the camera in depth only. Moving faces along their normals
            // opens cracks at convex steps and blends the overlay twice at concave steps.
            // The slope term covers depth interpolation differences between merged mask quads and 1x1 block faces
            // at close range where non-reversed depth ULPs shrink quadratically.
            .withDepthBias(-0.1f, -1.0f)
            .withDepthWrite(false)
            .build();

    private static final ExecutorService BAKERS = Executors.newFixedThreadPool(2, runnable -> {
        Thread thread = new Thread(runnable, "MCwiz mask mesher");
        thread.setDaemon(true);
        thread.setPriority(Thread.NORM_PRIORITY - 1);
        return thread;
    });
    private static final Vector3f NO_OFFSET = new Vector3f();
    private static final Matrix4f IDENTITY = new Matrix4f();

    private static final Map<ProposalMaskClient.MaskKey, Entry> entries = new HashMap<>();
    private static final List<Draw> draws = new ArrayList<>();
    private static long frame;
    private static int baking;
    private static boolean failed;
    private static long lastRenderNanos;
    private static boolean syncMeshing;

    public static void setSyncMeshing(boolean enabled) {
        syncMeshing = enabled;
    }

    public static void render(WorldRenderContext context) {
        long started = System.nanoTime();
        renderMasks(context);
        lastRenderNanos = System.nanoTime() - started;
    }

    /** Time the render thread spent on the overlay in the last frame, without what the graphics card does later. */
    public static long lastRenderNanos() {
        return lastRenderNanos;
    }

    private static void renderMasks(WorldRenderContext context) {
        boolean replay = ReplayOverlay.active();
        if (failed || (!replay && !ProposalMaskClient.shouldRenderMasks())) {
            releaseAll();
            return;
        }
        Minecraft client = Minecraft.getInstance();
        if (client.player == null || client.level == null) return;

        List<ProposalMaskClient.ProposalMask> masks = replay
                ? ReplayOverlay.masks() : ProposalMaskClient.loadedMasksSnapshot();
        Camera camera = client.gameRenderer.getMainCamera();
        Vec3 cam = camera.getPosition();
        Vector3f look = camera.getLookVector();
        int viewDistanceBlocks = client.options.renderDistance().get() * 16;
        int renderDistanceBlocks = (replay
                ? viewDistanceBlocks
                : Math.min(ProposalMaskClient.radiusBlocks(), viewDistanceBlocks)) + 64;
        double renderDistanceSq = (double) renderDistanceBlocks * renderDistanceBlocks;
        double keepDistance = renderDistanceBlocks + KEEP_MARGIN_BLOCKS;
        double keepDistanceSq = keepDistance * keepDistance;

        List<Candidate> nearestFirst = new ArrayList<>(masks.size());
        for (ProposalMaskClient.ProposalMask mask : masks) {
            double distanceSq = maskDistanceSq(mask, cam);
            // The client keeps masks far behind the player; those need no mesh.
            if (distanceSq > keepDistanceSq) continue;
            if (replay && !hasLoadedChunk(client, mask)) continue;
            nearestFirst.add(new Candidate(mask, distanceSq));
        }
        // Several masks can hold the camera in their boxes, all at distance zero. The name settles their order,
        // so that it does not depend on the order the masks arrived in.
        nearestFirst.sort(Comparator.comparingDouble(Candidate::distanceSq)
                .thenComparing(candidate -> candidate.mask().id()));

        frame++;
        draws.clear();
        long residentQuads = 0;
        long drawnQuads = 0;
        int uploadedBytes = 0;
        boolean limited = false;
        for (Candidate candidate : nearestFirst) {
            ProposalMaskClient.ProposalMask mask = candidate.mask();
            ProposalMaskClient.MaskKey key = new ProposalMaskClient.MaskKey(mask.id(), mask.revision());
            Entry entry = entries.get(key);
            if (residentQuads >= MAX_RESIDENT_QUADS) {
                // Out of budget: whatever lies farther gives its memory back.
                limited = true;
                if (entry != null) {
                    release(entry);
                    entries.remove(key);
                }
                continue;
            }
            if (entry == null) {
                if (syncMeshing) {
                    entry = new Entry();
                    entries.put(key, entry);
                    uploadBaked(entry, bake(mask));
                } else {
                    if (baking >= MAX_BAKES_IN_FLIGHT) continue;
                    entry = new Entry();
                    entry.baking = BAKERS.submit(() -> bake(mask));
                    baking++;
                    entries.put(key, entry);
                }
            }
            entry.seenFrame = frame;
            if (entry.baking != null) {
                if (!syncMeshing && !entry.baking.isDone()) continue;
                if (!syncMeshing && uploadedBytes >= MAX_UPLOAD_BYTES_PER_FRAME) continue;
                uploadedBytes += upload(entry);
            }
            limited |= entry.truncated;
            residentQuads += entry.quadCount;
            if (entry.buffer == null) continue;
            if (candidate.distanceSq() > renderDistanceSq || isBehindCamera(mask, cam, look)) continue;
            draws.add(new Draw(mask, entry));
            drawnQuads += entry.quadCount;
        }
        releaseUnseen();

        // Keep meshes warm during the clean pass so a toggle needs no new uploads.
        if (!draws.isEmpty() && (!replay || ReplayOverlay.visible())) {
            try {
                draw(context, cam, ProposalColorAllocator.colorsFor(masks));
            } catch (RuntimeException e) {
                // A broken overlay must not take the game down with it, frame after frame.
                MCwizLabelerClient.LOGGER.error("Proposal mask rendering failed and is switched off", e);
                failed = true;
            }
        }
        ProposalMaskClient.setRenderLimitReached(limited);
        ProposalMaskClient.setRenderStats(failed
                ? "rendering failed, see the log; clear-cache tries again"
                : "drawn " + draws.size() + " masks, " + drawnQuads + " quads; on the card " + residentQuads
                + " quads; meshing " + baking);
        draws.clear();
    }

    /** Drops every mesh, so that each mask is meshed again. Also lets a renderer that failed try once more. */
    public static void invalidate() {
        failed = false;
        releaseAll();
    }

    private static void draw(WorldRenderContext context, Vec3 cam, ProposalColorAllocator.Colors colors) {
        int count = draws.size();
        int maxQuads = 0;
        Matrix4f view = new Matrix4f(RenderSystem.getModelViewMatrix()).mul(context.matrices().last().pose());
        DynamicUniforms.Transform[] transforms = new DynamicUniforms.Transform[count];
        for (int i = 0; i < count; i++) {
            Draw draw = draws.get(i);
            ProposalMaskClient.ProposalMask mask = draw.mask();
            maxQuads = Math.max(maxQuads, draw.entry().quadCount);
            // Vertices are in mask coordinates; the offset to the camera is taken in doubles first.
            Matrix4f modelView = new Matrix4f(view).translate(
                    (float) (mask.originX() - cam.x),
                    (float) (mask.originY() - cam.y),
                    (float) (mask.originZ() - cam.z));
            ProposalColorAllocator.Color color = colors.of(mask, ReplayOverlay.paletteShift());
            transforms[i] = new DynamicUniforms.Transform(
                    modelView, new Vector4f(color.r(), color.g(), color.b(), color.a()), NO_OFFSET, IDENTITY, 0.0f);
        }
        GpuBufferSlice[] slices = RenderSystem.getDynamicUniforms().writeTransforms(transforms);

        RenderSystem.AutoStorageIndexBuffer quadIndices = RenderSystem.getSequentialBuffer(VertexFormat.Mode.QUADS);
        GpuBuffer indexBuffer = quadIndices.getBuffer(maxQuads * INDICES_PER_QUAD);
        VertexFormat.IndexType indexType = quadIndices.type();

        RenderTarget target = Minecraft.getInstance().getMainRenderTarget();
        GpuTextureView colorView = RenderSystem.outputColorTextureOverride != null
                ? RenderSystem.outputColorTextureOverride
                : target.getColorTextureView();
        GpuTextureView depthView = !target.useDepth ? null
                : RenderSystem.outputDepthTextureOverride != null
                ? RenderSystem.outputDepthTextureOverride
                : target.getDepthTextureView();

        try (RenderPass pass = RenderSystem.getDevice().createCommandEncoder().createRenderPass(
                () -> "MCwiz proposal masks", colorView, OptionalInt.empty(), depthView, OptionalDouble.empty())) {
            pass.setPipeline(PIPELINE);
            RenderSystem.bindDefaultUniforms(pass);
            pass.setIndexBuffer(indexBuffer, indexType);
            // The list is nearest first; blending wants the farthest first.
            for (int i = count - 1; i >= 0; i--) {
                Entry entry = draws.get(i).entry();
                pass.setUniform("DynamicTransforms", slices[i]);
                pass.setVertexBuffer(0, entry.buffer);
                pass.drawIndexed(0, 0, entry.quadCount * INDICES_PER_QUAD, 1);
            }
        }
    }

    /** Runs on a mesher thread. A mask never changes once it is loaded, so reading it there is safe. */
    private static Baked bake(ProposalMaskClient.ProposalMask mask) {
        MaskMesher.Mesh mesh = MaskMesher.build(
                mask.width(), mask.height(), mask.length(), mask::hasLocal, MAX_QUADS_PER_MASK);
        return new Baked(MaskMesher.bake(mesh, 0.0f), mesh.quadCount(), mesh.truncated());
    }

    /** Moves a finished mesh to the graphics card. Returns the bytes sent. */
    private static int upload(Entry entry) {
        Baked baked = null;
        try {
            baked = entry.baking.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } catch (ExecutionException | CancellationException e) {
            MCwizLabelerClient.LOGGER.error("Meshing a proposal mask failed", e);
        }
        entry.baking = null;
        baking--;
        return uploadBaked(entry, baked);
    }

    private static int uploadBaked(Entry entry, Baked baked) {
        if (baked == null) {
            // Counts as a mask that is drawn incomplete, and is not tried again every frame.
            entry.truncated = true;
            return 0;
        }
        entry.quadCount = baked.quadCount();
        entry.truncated = baked.truncated();
        if (baked.quadCount() == 0) return 0;
        ByteBuffer vertices = baked.vertices();
        int bytes = vertices.remaining();
        entry.buffer = RenderSystem.getDevice().createBuffer(
                () -> "MCwiz proposal mask", GpuBuffer.USAGE_VERTEX, vertices);
        return bytes;
    }

    private static void releaseUnseen() {
        Iterator<Entry> iterator = entries.values().iterator();
        while (iterator.hasNext()) {
            Entry entry = iterator.next();
            if (entry.seenFrame == frame) continue;
            release(entry);
            iterator.remove();
        }
    }

    private static void releaseAll() {
        if (entries.isEmpty()) return;
        for (Entry entry : entries.values()) {
            release(entry);
        }
        entries.clear();
        if (!failed) {
            ProposalMaskClient.setRenderStats("");
        }
    }

    private static void release(Entry entry) {
        if (entry.baking != null) {
            entry.baking.cancel(false);
            entry.baking = null;
            baking--;
        }
        if (entry.buffer != null) {
            entry.buffer.close();
            entry.buffer = null;
        }
    }

    /** True when all eight corners of the mask's box lie behind the camera plane. */
    private static boolean isBehindCamera(ProposalMaskClient.ProposalMask mask, Vec3 cam, Vector3f look) {
        double x0 = mask.originX() - cam.x;
        double y0 = mask.originY() - cam.y;
        double z0 = mask.originZ() - cam.z;
        double x1 = x0 + mask.width();
        double y1 = y0 + mask.height();
        double z1 = z0 + mask.length();
        // The corner farthest along the look direction decides.
        double farthest = look.x() * (look.x() >= 0 ? x1 : x0)
                + look.y() * (look.y() >= 0 ? y1 : y0)
                + look.z() * (look.z() >= 0 ? z1 : z0);
        return farthest < 0.0;
    }

    private static double maskDistanceSq(ProposalMaskClient.ProposalMask mask, Vec3 camera) {
        double minX = mask.originX();
        double minY = mask.originY();
        double minZ = mask.originZ();
        double maxX = minX + mask.width();
        double maxY = minY + mask.height();
        double maxZ = minZ + mask.length();
        double closestX = clamp(camera.x, minX, maxX);
        double closestY = clamp(camera.y, minY, maxY);
        double closestZ = clamp(camera.z, minZ, maxZ);
        double dx = camera.x - closestX;
        double dy = camera.y - closestY;
        double dz = camera.z - closestZ;
        return dx * dx + dy * dy + dz * dz;
    }

    /** True when at least one chunk overlapping the mask is currently loaded on the client. */
    private static boolean hasLoadedChunk(Minecraft client, ProposalMaskClient.ProposalMask mask) {
        int minCx = Math.floorDiv(mask.originX(), 16);
        int maxCx = Math.floorDiv(mask.originX() + Math.max(0, mask.width() - 1), 16);
        int minCz = Math.floorDiv(mask.originZ(), 16);
        int maxCz = Math.floorDiv(mask.originZ() + Math.max(0, mask.length() - 1), 16);
        int midCx = (minCx + maxCx) >> 1;
        int midCz = (minCz + maxCz) >> 1;
        if (client.level.hasChunk(midCx, midCz)) return true;
        return client.level.hasChunk(minCx, minCz)
                || client.level.hasChunk(maxCx, maxCz)
                || client.level.hasChunk(minCx, maxCz)
                || client.level.hasChunk(maxCx, minCz);
    }

    private static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }

    /** The mesh of one mask: being made, on the graphics card, or empty. */
    private static final class Entry {
        private Future<Baked> baking;
        private GpuBuffer buffer;
        private int quadCount;
        private boolean truncated;
        private long seenFrame;
    }

    private record Baked(ByteBuffer vertices, int quadCount, boolean truncated) {
    }

    private record Candidate(ProposalMaskClient.ProposalMask mask, double distanceSq) {
    }

    private record Draw(ProposalMaskClient.ProposalMask mask, Entry entry) {
    }

    private ProposalMaskHologramRenderer() {
    }
}
