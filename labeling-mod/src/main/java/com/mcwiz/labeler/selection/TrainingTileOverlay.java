package com.mcwiz.labeler.selection;

import com.mcwiz.labeler.MCwizLabelerClient;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderContext;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.core.BlockPos;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

public class TrainingTileOverlay {
    public static final int TILE_X = 64;
    public static final int TILE_Y = 64;
    public static final int TILE_Z = 64;
    public static final int STRIDE_X = 32;
    public static final int STRIDE_Y = 32;
    public static final int STRIDE_Z = 32;

    private static final int MAX_RENDERED_TILES = 96;
    private static boolean enabled = false;

    public static void toggle() {
        enabled = !enabled;
    }

    public static boolean isEnabled() {
        return enabled;
    }

    public static int countOverlappingTiles() {
        SelectionManager sel = MCwizLabelerClient.SELECTION;
        if (!enabled || !sel.hasExportVolume()) return 0;

        BlockPos min = sel.getExportMin();
        BlockPos max = sel.getExportMax();
        int count = 0;
        for (int x = firstStart(min.getX(), TILE_X, STRIDE_X); x <= max.getX(); x += STRIDE_X) {
            if (!overlaps(x, TILE_X, min.getX(), max.getX())) continue;
            for (int y = firstStart(min.getY(), TILE_Y, STRIDE_Y); y <= max.getY(); y += STRIDE_Y) {
                if (!overlaps(y, TILE_Y, min.getY(), max.getY())) continue;
                for (int z = firstStart(min.getZ(), TILE_Z, STRIDE_Z); z <= max.getZ(); z += STRIDE_Z) {
                    if (overlaps(z, TILE_Z, min.getZ(), max.getZ())) count++;
                }
            }
        }
        return count;
    }

    public static void render(WorldRenderContext context) {
        if (!enabled) return;

        SelectionManager sel = MCwizLabelerClient.SELECTION;
        if (!sel.hasExportVolume()) return;

        Minecraft client = Minecraft.getInstance();
        if (client.player == null) return;

        Camera camera = client.gameRenderer.getMainCamera();
        Vec3 cam = camera.getPosition();
        BlockPos min = sel.getExportMin();
        BlockPos max = sel.getExportMax();

        PoseStack poseStack = context.matrices();
        poseStack.pushPose();
        poseStack.translate(-cam.x, -cam.y, -cam.z);

        VertexConsumer buffer = context.consumers().getBuffer(RenderType.lines());

        int rendered = 0;
        for (int x = firstStart(min.getX(), TILE_X, STRIDE_X); x <= max.getX(); x += STRIDE_X) {
            if (!overlaps(x, TILE_X, min.getX(), max.getX())) continue;
            for (int y = firstStart(min.getY(), TILE_Y, STRIDE_Y); y <= max.getY(); y += STRIDE_Y) {
                if (!overlaps(y, TILE_Y, min.getY(), max.getY())) continue;
                for (int z = firstStart(min.getZ(), TILE_Z, STRIDE_Z); z <= max.getZ(); z += STRIDE_Z) {
                    if (!overlaps(z, TILE_Z, min.getZ(), max.getZ())) continue;
                    if (rendered >= MAX_RENDERED_TILES) {
                        poseStack.popPose();
                        return;
                    }

                    AABB tile = new AABB(
                            x, y, z,
                            x + TILE_X, y + TILE_Y, z + TILE_Z
                    );
                    BoundingBoxRenderer.renderBoxOutline(
                            poseStack, buffer, tile,
                            0.25f, 0.55f, 1.0f, 0.55f
                    );
                    rendered++;
                }
            }
        }

        poseStack.popPose();
    }

    private static int firstStart(int min, int tileSize, int stride) {
        return floorDiv(min - tileSize + 1, stride) * stride;
    }

    private static boolean overlaps(int start, int tileSize, int min, int max) {
        return start <= max && start + tileSize - 1 >= min;
    }

    private static int floorDiv(int a, int b) {
        int result = a / b;
        if ((a ^ b) < 0 && result * b != a) result--;
        return result;
    }
}
