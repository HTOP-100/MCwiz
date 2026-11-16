package com.mcwiz.labeler.selection;

import com.mcwiz.labeler.MCwizLabelerClient;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderContext;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.MultiBufferSource;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.core.BlockPos;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

public class BoundingBoxRenderer {

    public static void render(WorldRenderContext context) {
        SelectionManager sel = MCwizLabelerClient.SELECTION;
        if (!sel.hasPreviewVolume()) return;

        Minecraft client = Minecraft.getInstance();
        if (client.player == null) return;

        Camera camera = client.gameRenderer.getMainCamera();
        Vec3 cam = camera.getPosition();

        PoseStack poseStack = context.matrices();
        poseStack.pushPose();
        poseStack.translate(-cam.x, -cam.y, -cam.z);

        VertexConsumer buffer = context.consumers().getBuffer(RenderType.lines());

        if (sel.hasMask()) {
            BlockPos maskMin = sel.getExportMin();
            BlockPos maskMax = sel.getExportMax();
            AABB maskBox = new AABB(
                    maskMin.getX(), maskMin.getY(), maskMin.getZ(),
                    maskMax.getX() + 1.0, maskMax.getY() + 1.0, maskMax.getZ() + 1.0
            );
            renderBoxOutline(poseStack, buffer, maskBox, 1.0f, 0.78f, 0.15f, 1.0f);
        }

        if (sel.isComplete()) {
            BlockPos min = sel.getMin();
            BlockPos max = sel.getMax();
            AABB box = new AABB(
                    min.getX(), min.getY(), min.getZ(),
                    max.getX() + 1.0, max.getY() + 1.0, max.getZ() + 1.0
            );
            renderBoxOutline(poseStack, buffer, box, 0.0f, 1.0f, 0.5f, 1.0f);
        }

        BlockPos pos1 = sel.getPos1();
        if (pos1 != null) {
            AABB pos1Box = new AABB(
                    pos1.getX(), pos1.getY(), pos1.getZ(),
                    pos1.getX() + 1.0, pos1.getY() + 1.0, pos1.getZ() + 1.0
            );
            renderBoxOutline(poseStack, buffer, pos1Box, 1.0f, 0.15f, 0.15f, 1.0f);
        }

        BlockPos pos2 = sel.getPos2();
        if (pos2 != null) {
            AABB pos2Box = new AABB(
                    pos2.getX(), pos2.getY(), pos2.getZ(),
                    pos2.getX() + 1.0, pos2.getY() + 1.0, pos2.getZ() + 1.0
            );
            renderBoxOutline(poseStack, buffer, pos2Box, 0.2f, 0.45f, 1.0f, 1.0f);
        }

        poseStack.popPose();
    }

    public static void renderBoxOutline(
            PoseStack poseStack, VertexConsumer buffer, AABB box,
            float r, float g, float b, float a) {
        float x0 = (float) box.minX, y0 = (float) box.minY, z0 = (float) box.minZ;
        float x1 = (float) box.maxX, y1 = (float) box.maxY, z1 = (float) box.maxZ;

        var matrix = poseStack.last();

        // Bottom face edges
        line(buffer, matrix, x0, y0, z0, x1, y0, z0, r, g, b, a);
        line(buffer, matrix, x1, y0, z0, x1, y0, z1, r, g, b, a);
        line(buffer, matrix, x1, y0, z1, x0, y0, z1, r, g, b, a);
        line(buffer, matrix, x0, y0, z1, x0, y0, z0, r, g, b, a);

        // Top face edges
        line(buffer, matrix, x0, y1, z0, x1, y1, z0, r, g, b, a);
        line(buffer, matrix, x1, y1, z0, x1, y1, z1, r, g, b, a);
        line(buffer, matrix, x1, y1, z1, x0, y1, z1, r, g, b, a);
        line(buffer, matrix, x0, y1, z1, x0, y1, z0, r, g, b, a);

        // Vertical edges
        line(buffer, matrix, x0, y0, z0, x0, y1, z0, r, g, b, a);
        line(buffer, matrix, x1, y0, z0, x1, y1, z0, r, g, b, a);
        line(buffer, matrix, x1, y0, z1, x1, y1, z1, r, g, b, a);
        line(buffer, matrix, x0, y0, z1, x0, y1, z1, r, g, b, a);
    }

    private static void line(
            VertexConsumer buffer, PoseStack.Pose matrix,
            float x0, float y0, float z0, float x1, float y1, float z1,
            float r, float g, float b, float a) {
        float dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
        float len = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
        dx /= len; dy /= len; dz /= len;

        buffer.addVertex(matrix, x0, y0, z0).setColor(r, g, b, a).setNormal(matrix, dx, dy, dz);
        buffer.addVertex(matrix, x1, y1, z1).setColor(r, g, b, a).setNormal(matrix, dx, dy, dz);
    }
}
