package com.mcwiz.labeler.rawmask;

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

public final class RawMaskHologramRenderer {
    private static final int MAX_FACES_PER_FRAME = 80_000;
    private static final float FACE_OFFSET = 0.018f;
    private static final int TINT_R = 95;
    private static final int TINT_G = 245;
    private static final int TINT_B = 255;
    private static final int SURFACE_ALPHA = 96;
    private static final int SECTION_SIZE = 16;

    private static final Map<RawMaskClient.TileKey, TileMesh> meshCache = new LinkedHashMap<>(256, 0.75f, true);
    private static int lastClientRevision = Integer.MIN_VALUE;

    public static void render(WorldRenderContext context) {
        if (!RawMaskClient.isEnabled()) return;

        Minecraft client = Minecraft.getInstance();
        if (client.player == null || client.level == null) return;

        List<RawMaskClient.Tile> tiles = RawMaskClient.loadedTilesSnapshot();
        if (tiles.isEmpty()) {
            RawMaskClient.setRenderLimitReached(false);
            return;
        }

        int clientRevision = RawMaskClient.revision();
        if (lastClientRevision != clientRevision) {
            pruneMeshes(tiles);
            lastClientRevision = clientRevision;
        }

        Camera camera = client.gameRenderer.getMainCamera();
        Vec3 cam = camera.getPosition();
        int renderDistanceBlocks = client.options.renderDistance().get() * 16 + 32;
        double renderDistanceSq = (double) renderDistanceBlocks * renderDistanceBlocks;
        tiles.sort((a, b) -> Double.compare(tileDistanceSq(a, cam), tileDistanceSq(b, cam)));

        PoseStack poseStack = context.matrices();
        poseStack.pushPose();
        poseStack.translate(-cam.x, -cam.y, -cam.z);
        PoseStack.Pose pose = poseStack.last();
        VertexConsumer buffer = context.consumers().getBuffer(RenderType.debugQuads());

        int renderedFaces = 0;
        boolean truncated = false;

        for (RawMaskClient.Tile tile : tiles) {
            if (!isTileNearCamera(tile, cam, renderDistanceSq)) continue;

            TileMesh mesh = meshFor(tile);
            if (mesh.truncated()) {
                truncated = true;
            }
            for (FaceQuad face : mesh.faces()) {
                if (renderedFaces >= MAX_FACES_PER_FRAME) {
                    truncated = true;
                    break;
                }
                face.render(pose, buffer);
                renderedFaces++;
            }
            if (renderedFaces >= MAX_FACES_PER_FRAME) {
                break;
            }
        }

        poseStack.popPose();
        RawMaskClient.setRenderLimitReached(truncated);
    }

    public static void invalidate() {
        meshCache.clear();
        lastClientRevision = Integer.MIN_VALUE;
    }

    private static void pruneMeshes(List<RawMaskClient.Tile> tiles) {
        Set<RawMaskClient.TileKey> keys = new HashSet<>();
        for (RawMaskClient.Tile tile : tiles) {
            keys.add(tile.key());
        }
        meshCache.keySet().removeIf(key -> !keys.contains(key));
    }

    private static TileMesh meshFor(RawMaskClient.Tile tile) {
        long signature = signature(tile);
        TileMesh cached = meshCache.get(tile.key());
        if (cached != null && cached.signature() == signature) {
            return cached;
        }
        TileMesh mesh = buildMesh(tile, signature);
        meshCache.put(tile.key(), mesh);
        return mesh;
    }

    private static long signature(RawMaskClient.Tile tile) {
        int chunkX = tile.key().chunkX();
        int chunkZ = tile.key().chunkZ();
        long value = tile.revision();
        value = value * 31L + RawMaskClient.tileRevision(chunkX - 1, chunkZ);
        value = value * 31L + RawMaskClient.tileRevision(chunkX + 1, chunkZ);
        value = value * 31L + RawMaskClient.tileRevision(chunkX, chunkZ - 1);
        value = value * 31L + RawMaskClient.tileRevision(chunkX, chunkZ + 1);
        return value;
    }

    private static TileMesh buildMesh(RawMaskClient.Tile tile, long signature) {
        List<FaceQuad> faces = new ArrayList<>();
        int chunkX = tile.key().chunkX();
        int chunkZ = tile.key().chunkZ();
        int baseX = chunkX * SECTION_SIZE;
        int baseZ = chunkZ * SECTION_SIZE;
        int yMin = RawMaskClient.yMin();

        for (int bit = tile.nextSetBit(0); bit >= 0 && bit < tile.maxBitIndex(); bit = tile.nextSetBit(bit + 1)) {
            int localX = bit % SECTION_SIZE;
            int yz = bit / SECTION_SIZE;
            int localZ = yz % SECTION_SIZE;
            int yIndex = yz / SECTION_SIZE;
            int worldX = baseX + localX;
            int worldY = yMin + yIndex;
            int worldZ = baseZ + localZ;

            for (Direction direction : Direction.values()) {
                int nx = worldX + direction.getStepX();
                int nyIndex = yIndex + direction.getStepY();
                int nz = worldZ + direction.getStepZ();
                if (RawMaskClient.hasBlockAtIndex(nx, nyIndex, nz)) {
                    continue;
                }
                faces.add(FaceQuad.of(worldX, worldY, worldZ, direction));
            }
        }

        return new TileMesh(signature, faces, false);
    }

    private static boolean isTileNearCamera(RawMaskClient.Tile tile, Vec3 camera, double maxDistanceSq) {
        return tileDistanceSq(tile, camera) <= maxDistanceSq;
    }

    private static double tileDistanceSq(RawMaskClient.Tile tile, Vec3 camera) {
        double minX = tile.key().chunkX() * SECTION_SIZE;
        double minY = RawMaskClient.yMin();
        double minZ = tile.key().chunkZ() * SECTION_SIZE;
        double maxX = minX + SECTION_SIZE;
        double maxY = minY + RawMaskClient.yCount();
        double maxZ = minZ + SECTION_SIZE;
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

    private record TileMesh(long signature, List<FaceQuad> faces, boolean truncated) {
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

        void render(PoseStack.Pose pose, VertexConsumer buffer) {
            vertex(pose, buffer, x0, y0, z0);
            vertex(pose, buffer, x1, y1, z1);
            vertex(pose, buffer, x2, y2, z2);
            vertex(pose, buffer, x3, y3, z3);
        }

        private void vertex(PoseStack.Pose pose, VertexConsumer buffer, float x, float y, float z) {
            buffer.addVertex(pose, x, y, z)
                    .setColor(TINT_R, TINT_G, TINT_B, SURFACE_ALPHA)
                    .setLight(LightTexture.FULL_BRIGHT)
                    .setNormal(pose, nx, ny, nz);
        }
    }

    private RawMaskHologramRenderer() {
    }
}
