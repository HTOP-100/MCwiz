package com.mcwiz.labeler.proposals;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderContext;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.LightTexture;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.core.Direction;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

public final class ProposalMaskHologramRenderer {
    private static final int MAX_FACES_PER_FRAME = 100_000;
    private static final int MAX_FACES_PER_MASK = 35_000;
    private static final float FACE_OFFSET = 0.022f;

    private static final Map<ProposalMaskClient.MaskKey, MaskMesh> meshCache = new LinkedHashMap<>(256, 0.75f, true);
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

        int renderedFaces = 0;
        boolean truncated = false;

        for (ProposalMaskClient.ProposalMask mask : masks) {
            if (maskDistanceSq(mask, cam) > renderDistanceSq) continue;
            MaskMesh mesh = meshFor(mask);
            ProposalColorAllocator.Color color = ProposalColorAllocator.colorFor(mask, masks);
            if (mesh.truncated()) {
                truncated = true;
            }
            for (FaceQuad face : mesh.faces()) {
                if (renderedFaces >= MAX_FACES_PER_FRAME) {
                    truncated = true;
                    break;
                }
                face.render(pose, buffer, color);
                renderedFaces++;
            }
            if (renderedFaces >= MAX_FACES_PER_FRAME) {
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

    private static MaskMesh meshFor(ProposalMaskClient.ProposalMask mask) {
        ProposalMaskClient.MaskKey key = new ProposalMaskClient.MaskKey(mask.id(), mask.revision());
        MaskMesh cached = meshCache.get(key);
        if (cached != null) {
            return cached;
        }
        MaskMesh mesh = buildMesh(mask);
        meshCache.put(key, mesh);
        return mesh;
    }

    private static MaskMesh buildMesh(ProposalMaskClient.ProposalMask mask) {
        List<FaceQuad> faces = new ArrayList<>();
        boolean truncated = false;

        for (int bit = mask.nextSetBit(0); bit >= 0 && bit < mask.maxBitIndex(); bit = mask.nextSetBit(bit + 1)) {
            int localX = bit % mask.width();
            int yz = bit / mask.width();
            int localZ = yz % mask.length();
            int localY = yz / mask.length();
            int worldX = mask.originX() + localX;
            int worldY = mask.originY() + localY;
            int worldZ = mask.originZ() + localZ;

            for (Direction direction : Direction.values()) {
                int nx = localX + direction.getStepX();
                int ny = localY + direction.getStepY();
                int nz = localZ + direction.getStepZ();
                if (mask.hasLocal(nx, ny, nz)) {
                    continue;
                }
                faces.add(FaceQuad.of(worldX, worldY, worldZ, direction));
                if (faces.size() >= MAX_FACES_PER_MASK) {
                    truncated = true;
                    return new MaskMesh(faces, truncated);
                }
            }
        }

        return new MaskMesh(faces, truncated);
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

    private record MaskMesh(List<FaceQuad> faces, boolean truncated) {
    }

    private record FaceQuad(
            float x0, float y0, float z0,
            float x1, float y1, float z1,
            float x2, float y2, float z2,
            float x3, float y3, float z3,
            float nx, float ny, float nz) {

        static FaceQuad of(int x, int y, int z, Direction direction) {
            float minX = x;
            float minY = y;
            float minZ = z;
            float maxX = x + 1.0f;
            float maxY = y + 1.0f;
            float maxZ = z + 1.0f;

            return switch (direction) {
                case DOWN -> new FaceQuad(
                        minX, minY - FACE_OFFSET, maxZ,
                        maxX, minY - FACE_OFFSET, maxZ,
                        maxX, minY - FACE_OFFSET, minZ,
                        minX, minY - FACE_OFFSET, minZ,
                        0.0f, -1.0f, 0.0f);
                case UP -> new FaceQuad(
                        minX, maxY + FACE_OFFSET, minZ,
                        maxX, maxY + FACE_OFFSET, minZ,
                        maxX, maxY + FACE_OFFSET, maxZ,
                        minX, maxY + FACE_OFFSET, maxZ,
                        0.0f, 1.0f, 0.0f);
                case NORTH -> new FaceQuad(
                        maxX, minY, minZ - FACE_OFFSET,
                        maxX, maxY, minZ - FACE_OFFSET,
                        minX, maxY, minZ - FACE_OFFSET,
                        minX, minY, minZ - FACE_OFFSET,
                        0.0f, 0.0f, -1.0f);
                case SOUTH -> new FaceQuad(
                        minX, minY, maxZ + FACE_OFFSET,
                        minX, maxY, maxZ + FACE_OFFSET,
                        maxX, maxY, maxZ + FACE_OFFSET,
                        maxX, minY, maxZ + FACE_OFFSET,
                        0.0f, 0.0f, 1.0f);
                case WEST -> new FaceQuad(
                        minX - FACE_OFFSET, minY, minZ,
                        minX - FACE_OFFSET, maxY, minZ,
                        minX - FACE_OFFSET, maxY, maxZ,
                        minX - FACE_OFFSET, minY, maxZ,
                        -1.0f, 0.0f, 0.0f);
                case EAST -> new FaceQuad(
                        maxX + FACE_OFFSET, minY, maxZ,
                        maxX + FACE_OFFSET, maxY, maxZ,
                        maxX + FACE_OFFSET, maxY, minZ,
                        maxX + FACE_OFFSET, minY, minZ,
                        1.0f, 0.0f, 0.0f);
            };
        }

        void render(PoseStack.Pose pose, VertexConsumer buffer, ProposalColorAllocator.Color color) {
            vertex(pose, buffer, color, x0, y0, z0);
            vertex(pose, buffer, color, x1, y1, z1);
            vertex(pose, buffer, color, x2, y2, z2);
            vertex(pose, buffer, color, x3, y3, z3);
        }

        private void vertex(PoseStack.Pose pose, VertexConsumer buffer, ProposalColorAllocator.Color color,
                            float x, float y, float z) {
            buffer.addVertex(pose, x, y, z)
                    .setColor(toByte(color.r()), toByte(color.g()), toByte(color.b()), toByte(color.a()))
                    .setLight(LightTexture.FULL_BRIGHT)
                    .setNormal(pose, nx, ny, nz);
        }

        private static int toByte(float value) {
            return Math.max(0, Math.min(255, Math.round(value * 255.0f)));
        }
    }

    private ProposalMaskHologramRenderer() {
    }
}
