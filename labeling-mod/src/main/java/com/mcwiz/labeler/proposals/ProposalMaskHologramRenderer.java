package com.mcwiz.labeler.proposals;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderContext;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.LightTexture;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.world.phys.Vec3;
import org.joml.Vector3f;

import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Draws proposal masks as translucent shells.
 *
 * <p>Dense regions need far more faces than can be submitted every frame, so the renderer spends its budget only
 * on what can be seen: faces are merged into rectangles once per mask ({@link MaskMesher}), faces pointing away
 * from the camera are skipped, and masks entirely behind the camera are skipped. Nearer masks are drawn first.
 */
public final class ProposalMaskHologramRenderer {
    /** Quads submitted per frame after culling. Farther masks are dropped first when this runs out. */
    private static final int MAX_QUADS_PER_FRAME = 200_000;
    /** Safety cap for a single mask; the largest PepeLand 9 proposal needs about 60,000 merged quads. */
    private static final int MAX_QUADS_PER_MASK = 200_000;
    /** Meshes are built on the render thread; anything beyond this per frame waits for the next frame. */
    private static final long MESH_BUILD_BUDGET_NANOS = 8_000_000L;
    private static final float FACE_OFFSET = 0.022f;

    private static final Map<ProposalMaskClient.MaskKey, MaskMesher.Mesh> meshCache = new LinkedHashMap<>(256, 0.75f, true);
    private static final float[] CORNERS = new float[12];
    private static int lastClientRevision = Integer.MIN_VALUE;

    public static void render(WorldRenderContext context) {
        if (!ProposalMaskClient.shouldRenderMasks()) return;

        Minecraft client = Minecraft.getInstance();
        if (client.player == null || client.level == null) return;

        List<ProposalMaskClient.ProposalMask> masks = ProposalMaskClient.loadedMasksSnapshot();
        if (masks.isEmpty()) {
            ProposalMaskClient.setRenderLimitReached(false);
            return;
        }

        int clientRevision = ProposalMaskClient.revision();
        if (lastClientRevision != clientRevision) {
            pruneMeshes(masks);
            lastClientRevision = clientRevision;
        }

        Camera camera = client.gameRenderer.getMainCamera();
        Vec3 cam = camera.getPosition();
        Vector3f look = camera.getLookVector();
        int renderDistanceBlocks = Math.min(
                ProposalMaskClient.radiusBlocks() + 64,
                client.options.renderDistance().get() * 16 + 64);
        double renderDistanceSq = (double) renderDistanceBlocks * renderDistanceBlocks;
        masks.sort((a, b) -> Double.compare(maskDistanceSq(a, cam), maskDistanceSq(b, cam)));

        PoseStack poseStack = context.matrices();
        poseStack.pushPose();
        poseStack.translate(-cam.x, -cam.y, -cam.z);
        PoseStack.Pose pose = poseStack.last();
        VertexConsumer buffer = context.consumers().getBuffer(RenderType.debugQuads());

        int budget = MAX_QUADS_PER_FRAME;
        boolean truncated = false;
        boolean builtMesh = false;
        long buildDeadline = System.nanoTime() + MESH_BUILD_BUDGET_NANOS;

        for (ProposalMaskClient.ProposalMask mask : masks) {
            if (maskDistanceSq(mask, cam) > renderDistanceSq) continue;
            if (isBehindCamera(mask, cam, look)) continue;

            ProposalMaskClient.MaskKey key = new ProposalMaskClient.MaskKey(mask.id(), mask.revision());
            MaskMesher.Mesh mesh = meshCache.get(key);
            if (mesh == null) {
                // Always build at least one mesh per frame so loading cannot stall.
                if (builtMesh && System.nanoTime() > buildDeadline) continue;
                mesh = MaskMesher.build(mask.width(), mask.height(), mask.length(), mask::hasLocal, MAX_QUADS_PER_MASK);
                meshCache.put(key, mesh);
                builtMesh = true;
            }
            if (mesh.truncated()) {
                truncated = true;
            }

            ProposalColorAllocator.Color color = ProposalColorAllocator.colorFor(mask, masks);
            int emitted = emit(pose, buffer, mask, mesh, cam, color, budget);
            budget -= emitted;
            if (budget <= 0) {
                truncated = true;
                break;
            }
        }

        poseStack.popPose();
        ProposalMaskClient.setRenderLimitReached(truncated);
    }

    public static void invalidate() {
        meshCache.clear();
        lastClientRevision = Integer.MIN_VALUE;
    }

    private static void pruneMeshes(List<ProposalMaskClient.ProposalMask> masks) {
        Set<ProposalMaskClient.MaskKey> keys = new HashSet<>();
        for (ProposalMaskClient.ProposalMask mask : masks) {
            keys.add(new ProposalMaskClient.MaskKey(mask.id(), mask.revision()));
        }
        meshCache.keySet().removeIf(key -> !keys.contains(key));
    }

    /** Submits the quads of one mask that face the camera. Returns how many were submitted, at most {@code budget}. */
    private static int emit(
            PoseStack.Pose pose,
            VertexConsumer buffer,
            ProposalMaskClient.ProposalMask mask,
            MaskMesher.Mesh mesh,
            Vec3 cam,
            ProposalColorAllocator.Color color,
            int budget) {
        int red = toByte(color.r());
        int green = toByte(color.g());
        int blue = toByte(color.b());
        int alpha = toByte(color.a());
        int originX = mask.originX();
        int originY = mask.originY();
        int originZ = mask.originZ();
        int emitted = 0;

        for (int direction = 0; direction < MaskMesher.DIRECTIONS; direction++) {
            int[] quads = mesh.quads()[direction];
            if (quads.length == 0) continue;

            boolean positive = (direction & 1) == 1;
            float nx = 0.0f;
            float ny = 0.0f;
            float nz = 0.0f;
            double camAlongNormal;
            switch (direction) {
                case MaskMesher.DOWN, MaskMesher.UP -> {
                    ny = positive ? 1.0f : -1.0f;
                    camAlongNormal = cam.y - originY;
                }
                case MaskMesher.NORTH, MaskMesher.SOUTH -> {
                    nz = positive ? 1.0f : -1.0f;
                    camAlongNormal = cam.z - originZ;
                }
                default -> {
                    nx = positive ? 1.0f : -1.0f;
                    camAlongNormal = cam.x - originX;
                }
            }

            for (int i = 0; i < quads.length; i += MaskMesher.STRIDE) {
                int layer = quads[i];
                // A face can only be seen from the side its normal points to.
                if (positive ? camAlongNormal <= layer + 1 : camAlongNormal >= layer) continue;
                if (emitted >= budget) return emitted;

                MaskMesher.corners(direction, layer, quads[i + 1], quads[i + 2], quads[i + 3], quads[i + 4],
                        FACE_OFFSET, CORNERS);
                for (int corner = 0; corner < 12; corner += 3) {
                    buffer.addVertex(pose,
                                    originX + CORNERS[corner],
                                    originY + CORNERS[corner + 1],
                                    originZ + CORNERS[corner + 2])
                            .setColor(red, green, blue, alpha)
                            .setLight(LightTexture.FULL_BRIGHT)
                            .setNormal(pose, nx, ny, nz);
                }
                emitted++;
            }
        }
        return emitted;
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

    private static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }

    private static int toByte(float value) {
        return Math.max(0, Math.min(255, Math.round(value * 255.0f)));
    }

    private ProposalMaskHologramRenderer() {
    }
}
