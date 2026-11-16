package com.mcwiz.labeler.selection;

import com.mcwiz.labeler.MCwizLabelerClient;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderContext;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.color.block.BlockColors;
import net.minecraft.client.renderer.LightTexture;
import net.minecraft.client.renderer.MultiBufferSource;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.client.renderer.block.BlockRenderDispatcher;
import net.minecraft.client.renderer.block.model.BakedQuad;
import net.minecraft.client.renderer.block.model.BlockModelPart;
import net.minecraft.client.renderer.block.model.BlockStateModel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

public class MaskHologramRenderer {
    private static final int MAX_RENDERED_FACES = 60_000;
    private static final int MAX_XRAY_FACES = 30_000;
    private static final float FACE_OFFSET = 0.018f;
    private static final int TINT_R = 95;
    private static final int TINT_G = 245;
    private static final int TINT_B = 255;
    private static final int SURFACE_ALPHA = 96;
    private static final float XRAY_ALPHA = 0.55f;
    private static final float XRAY_FACE_OFFSET = 0.002f;
    private static final double MAX_RENDER_DISTANCE = 192.0;
    private static final double MAX_RENDER_DISTANCE_SQ = MAX_RENDER_DISTANCE * MAX_RENDER_DISTANCE;

    private enum Mode {
        OFF,
        SURFACE,
        TEXTURED_XRAY
    }

    private static Mode mode = Mode.OFF;
    private static long cachedRevision = Long.MIN_VALUE;
    private static int cachedLevelHash = 0;
    private static final List<FaceQuad> cachedFaces = new ArrayList<>();
    private static final List<TexturedBoundary> cachedTexturedBoundaries = new ArrayList<>();
    private static int cachedBlockCount = 0;
    private static boolean truncated = false;

    private record TexturedFace(BlockPos pos, BlockState state, Direction dir) {}
    private record TexturedBoundary(TexturedFace first, TexturedFace second) {
        TexturedFace selectFace(Vec3 cameraPosition) {
            if (second == null || signedDistanceToFace(cameraPosition, first) >= 0.0) {
                return first;
            }
            return second;
        }

        boolean needsInsideEdgePass(Vec3 cameraPosition) {
            return second == null && signedDistanceToFace(cameraPosition, first) < 0.0;
        }
    }

    public static void toggle() {
        mode = switch (mode) {
            case OFF -> Mode.SURFACE;
            case SURFACE -> Mode.TEXTURED_XRAY;
            case TEXTURED_XRAY -> Mode.OFF;
        };
        invalidate();
    }

    public static boolean cycleEditableMode() {
        mode = switch (mode) {
            case OFF -> Mode.SURFACE;
            case SURFACE -> Mode.TEXTURED_XRAY;
            case TEXTURED_XRAY -> Mode.OFF;
        };
        invalidate();
        return mode != Mode.OFF;
    }

    public static void turnOff() {
        if (mode == Mode.OFF) return;
        mode = Mode.OFF;
        invalidate();
    }

    public static boolean isEnabled() {
        return mode != Mode.OFF;
    }

    public static String statusText() {
        if (mode == Mode.OFF) return "Mask hologram off";
        Minecraft client = Minecraft.getInstance();
        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (client.player != null && selection.hasPreviewVolume()
                && !isPreviewWithinRenderRange(selection, client.gameRenderer.getMainCamera().getPosition())) {
            String modeName = mode == Mode.TEXTURED_XRAY ? "textured xray" : "surface";
            return "Mask hologram " + modeName + " (hidden beyond " + (int) MAX_RENDER_DISTANCE + " blocks)";
        }
        rebuildCache(client);
        String suffix = truncated ? " (render limit reached)" : "";
        String modeName = mode == Mode.TEXTURED_XRAY ? "textured xray" : "surface";
        int faceCount = mode == Mode.TEXTURED_XRAY ? cachedTexturedBoundaries.size() : cachedFaces.size();
        return "Mask hologram " + modeName + " (" + cachedBlockCount + " blocks, " + faceCount + " faces" + suffix + ")";
    }

    public static void invalidate() {
        cachedRevision = Long.MIN_VALUE;
        cachedLevelHash = 0;
        cachedFaces.clear();
        cachedTexturedBoundaries.clear();
        cachedBlockCount = 0;
        truncated = false;
    }

    public static void render(WorldRenderContext context) {
        if (mode == Mode.OFF) return;

        Minecraft client = Minecraft.getInstance();
        if (client.player == null || client.level == null) return;

        Camera camera = client.gameRenderer.getMainCamera();
        Vec3 cam = camera.getPosition();
        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (selection.hasPreviewVolume() && !isPreviewWithinRenderRange(selection, cam)) {
            return;
        }

        rebuildCache(client);

        PoseStack poseStack = context.matrices();
        poseStack.pushPose();
        poseStack.translate(-cam.x, -cam.y, -cam.z);

        if (mode == Mode.TEXTURED_XRAY) {
            if (!cachedTexturedBoundaries.isEmpty()) {
                renderTexturedXray(poseStack, client, context.consumers(), cam);
            }
        } else {
            if (!cachedFaces.isEmpty()) {
                PoseStack.Pose pose = poseStack.last();
                renderFaces(pose, context.consumers().getBuffer(RenderType.debugQuads()), SURFACE_ALPHA, false);
            }
        }

        poseStack.popPose();
    }

    private static void renderFaces(PoseStack.Pose pose, VertexConsumer buffer, int alpha, boolean lightmapped) {
        for (FaceQuad face : cachedFaces) {
            face.render(pose, buffer, alpha, lightmapped);
        }
    }

    private static void rebuildCache(Minecraft client) {
        SelectionManager selection = MCwizLabelerClient.SELECTION;
        Level level = client.level;
        if (level == null || !selection.hasPreviewVolume()) {
            cachedFaces.clear();
            cachedTexturedBoundaries.clear();
            cachedBlockCount = 0;
            truncated = false;
            cachedRevision = selection.getRevision();
            cachedLevelHash = 0;
            return;
        }

        int levelHash = System.identityHashCode(level);
        if (cachedRevision == selection.getRevision() && cachedLevelHash == levelHash) {
            return;
        }

        cachedFaces.clear();
        cachedTexturedBoundaries.clear();
        cachedBlockCount = 0;
        truncated = false;
        cachedRevision = selection.getRevision();
        cachedLevelHash = levelHash;

        BlockPos min = selection.getPreviewMin();
        int width = selection.getPreviewWidth();
        int height = selection.getPreviewHeight();
        int length = selection.getPreviewLength();
        boolean masked = selection.hasMask();
        boolean[] occupied = new boolean[width * height * length];
        BlockState[] states = new BlockState[width * height * length];

        for (int y = 0; y < height; y++) {
            for (int z = 0; z < length; z++) {
                for (int x = 0; x < width; x++) {
                    if (masked && !selection.isMaskIncluded(x, y, z)) continue;
                    BlockPos worldPos = new BlockPos(min.getX() + x, min.getY() + y, min.getZ() + z);
                    BlockState state = level.getBlockState(worldPos);
                    if (state.isAir()) continue;
                    int idx = index(x, y, z, width, length);
                    occupied[idx] = true;
                    states[idx] = state;
                    cachedBlockCount++;
                }
            }
        }

        for (int y = 0; y < height; y++) {
            for (int z = 0; z < length; z++) {
                for (int x = 0; x < width; x++) {
                    int idx = index(x, y, z, width, length);
                    if (!occupied[idx]) continue;

                    int worldX = min.getX() + x;
                    int worldY = min.getY() + y;
                    int worldZ = min.getZ() + z;

                    for (Direction dir : Direction.values()) {
                        int nx = x + dir.getStepX();
                        int ny = y + dir.getStepY();
                        int nz = z + dir.getStepZ();

                        if (mode == Mode.TEXTURED_XRAY) {
                            if (isSameBlock(states, occupied, width, height, length, nx, ny, nz, states[idx])) {
                                continue;
                            }

                            TexturedFace first = new TexturedFace(
                                    new BlockPos(worldX, worldY, worldZ), states[idx], dir);
                            TexturedFace second = null;
                            if (isInside(width, height, length, nx, ny, nz)
                                    && occupied[index(nx, ny, nz, width, length)]) {
                                int neighborIdx = index(nx, ny, nz, width, length);
                                if (idx > neighborIdx) continue;
                                second = new TexturedFace(
                                        new BlockPos(min.getX() + nx, min.getY() + ny, min.getZ() + nz),
                                        states[neighborIdx],
                                        dir.getOpposite());
                            }

                            cachedTexturedBoundaries.add(new TexturedBoundary(first, second));
                            if (cachedTexturedBoundaries.size() >= MAX_XRAY_FACES) { truncated = true; return; }
                        } else {
                            if (isOccupied(occupied, width, height, length, nx, ny, nz)) continue;
                            cachedFaces.add(FaceQuad.of(worldX, worldY, worldZ, dir));
                            if (cachedFaces.size() >= MAX_RENDERED_FACES) { truncated = true; return; }
                        }
                    }
                }
            }
        }
    }

    private static boolean isPreviewWithinRenderRange(SelectionManager selection, Vec3 cameraPosition) {
        BlockPos min = selection.getPreviewMin();
        int width = selection.getPreviewWidth();
        int height = selection.getPreviewHeight();
        int length = selection.getPreviewLength();

        double maxX = min.getX() + width;
        double maxY = min.getY() + height;
        double maxZ = min.getZ() + length;
        double closestX = clamp(cameraPosition.x, min.getX(), maxX);
        double closestY = clamp(cameraPosition.y, min.getY(), maxY);
        double closestZ = clamp(cameraPosition.z, min.getZ(), maxZ);
        double dx = cameraPosition.x - closestX;
        double dy = cameraPosition.y - closestY;
        double dz = cameraPosition.z - closestZ;
        return dx * dx + dy * dy + dz * dz <= MAX_RENDER_DISTANCE_SQ;
    }

    private static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }

    private static final Set<Block> DIRT_FAMILY = Set.of(
            Blocks.DIRT, Blocks.GRASS_BLOCK, Blocks.MYCELIUM, Blocks.PODZOL,
            Blocks.COARSE_DIRT, Blocks.DIRT_PATH, Blocks.FARMLAND, Blocks.ROOTED_DIRT,
            Blocks.MUD, Blocks.MUDDY_MANGROVE_ROOTS
    );

    private static boolean isSameBlock(BlockState[] states, boolean[] occupied, int width, int height, int length, int x, int y, int z, BlockState current) {
        if (!isInside(width, height, length, x, y, z)) return false;
        int idx = index(x, y, z, width, length);
        if (!occupied[idx]) return false;
        Block a = current.getBlock();
        Block b = states[idx].getBlock();
        if (a == b) return true;
        return DIRT_FAMILY.contains(a) && DIRT_FAMILY.contains(b);
    }

    private static void renderTexturedXray(PoseStack poseStack, Minecraft client, MultiBufferSource consumers, Vec3 cameraPosition) {
        BlockRenderDispatcher dispatcher = client.getBlockRenderer();
        BlockColors blockColors = client.getBlockColors();
        VertexConsumer buffer = TexturedXrayRenderType.getBuffer(consumers);
        VertexConsumer insideEdgeBuffer = null;

        for (TexturedBoundary boundary : cachedTexturedBoundaries) {
            TexturedFace face = boundary.selectFace(cameraPosition);
            boolean insideEdgePass = boundary.needsInsideEdgePass(cameraPosition);
            VertexConsumer activeBuffer = buffer;
            float alpha = XRAY_ALPHA;
            if (insideEdgePass) {
                if (insideEdgeBuffer == null) {
                    insideEdgeBuffer = TexturedXrayRenderType.getInsideEdgeBuffer(consumers);
                }
                activeBuffer = insideEdgeBuffer;
            }

            BlockStateModel model = dispatcher.getBlockModel(face.state());
            RandomSource random = RandomSource.create(face.state().getSeed(face.pos()));
            List<BlockModelPart> parts = model.collectParts(random);

            poseStack.pushPose();
            poseStack.translate(
                    face.pos().getX() + face.dir().getStepX() * XRAY_FACE_OFFSET,
                    face.pos().getY() + face.dir().getStepY() * XRAY_FACE_OFFSET,
                    face.pos().getZ() + face.dir().getStepZ() * XRAY_FACE_OFFSET);
            PoseStack.Pose facePose = poseStack.last();

            for (BlockModelPart part : parts) {
                List<BakedQuad> quads = part.getQuads(face.dir());
                for (BakedQuad quad : quads) {
                    float r = 1.0f, g = 1.0f, b = 1.0f;
                    if (quad.isTinted()) {
                        int color = blockColors.getColor(face.state(), client.level, face.pos(), quad.tintIndex());
                        r = ((color >> 16) & 0xFF) / 255.0f;
                        g = ((color >> 8) & 0xFF) / 255.0f;
                        b = (color & 0xFF) / 255.0f;
                    }
                    activeBuffer.putBulkData(facePose, quad, r, g, b, alpha,
                            LightTexture.FULL_BRIGHT, 0);
                }
            }

            poseStack.popPose();
        }
    }

    private static boolean isOccupied(boolean[] occupied, int width, int height, int length, int x, int y, int z) {
        if (!isInside(width, height, length, x, y, z)) {
            return false;
        }
        return occupied[index(x, y, z, width, length)];
    }

    private static boolean isInside(int width, int height, int length, int x, int y, int z) {
        return x >= 0 && x < width && y >= 0 && y < height && z >= 0 && z < length;
    }

    private static double signedDistanceToFace(Vec3 position, TexturedFace face) {
        BlockPos pos = face.pos();
        return switch (face.dir()) {
            case DOWN -> pos.getY() - position.y;
            case UP -> position.y - (pos.getY() + 1.0);
            case NORTH -> pos.getZ() - position.z;
            case SOUTH -> position.z - (pos.getZ() + 1.0);
            case WEST -> pos.getX() - position.x;
            case EAST -> position.x - (pos.getX() + 1.0);
        };
    }

    private static int index(int x, int y, int z, int width, int length) {
        return (y * length + z) * width + x;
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

        void render(PoseStack.Pose pose, VertexConsumer buffer, int alpha, boolean lightmapped) {
            vertex(pose, buffer, x0, y0, z0, alpha, lightmapped);
            vertex(pose, buffer, x1, y1, z1, alpha, lightmapped);
            vertex(pose, buffer, x2, y2, z2, alpha, lightmapped);
            vertex(pose, buffer, x3, y3, z3, alpha, lightmapped);
        }

        private void vertex(
                PoseStack.Pose pose,
                VertexConsumer buffer,
                float x,
                float y,
                float z,
                int alpha,
                boolean lightmapped) {
            VertexConsumer vertex = buffer.addVertex(pose, x, y, z)
                    .setColor(TINT_R, TINT_G, TINT_B, alpha);
            if (lightmapped) {
                vertex.setLight(LightTexture.FULL_BRIGHT);
            } else {
                vertex.setNormal(pose, nx, ny, nz);
            }
        }
    }
}
