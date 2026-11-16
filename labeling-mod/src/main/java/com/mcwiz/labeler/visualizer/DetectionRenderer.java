package com.mcwiz.labeler.visualizer;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderContext;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.List;

public class DetectionRenderer {

    private static final float RENDER_DISTANCE = 256.0f;

    public static void render(WorldRenderContext context) {
        List<DetectionLoader.Detection> detections = DetectionLoader.getDetections();
        if (detections.isEmpty()) return;

        Minecraft client = Minecraft.getInstance();
        if (client.player == null) return;

        Camera camera = client.gameRenderer.getMainCamera();
        Vec3 cam = camera.getPosition();
        PoseStack poseStack = context.matrices();
        poseStack.pushPose();
        poseStack.translate(-cam.x, -cam.y, -cam.z);

        VertexConsumer buffer = context.consumers().getBuffer(RenderType.lines());

        float maxScore = DetectionLoader.getMaxObservedScore();

        for (DetectionLoader.Detection d : detections) {
            double centerX = (d.minX() + d.maxX()) / 2.0;
            double centerZ = (d.minZ() + d.maxZ()) / 2.0;
            double dist = Math.sqrt(
                    (cam.x - centerX) * (cam.x - centerX) +
                    (cam.z - centerZ) * (cam.z - centerZ)
            );
            if (dist > RENDER_DISTANCE) continue;

            float t = d.normalizedScore(maxScore);
            // Color gradient: green (low anomaly) → yellow → red (high anomaly)
            float r = Math.min(1.0f, t * 2.0f);
            float g = Math.min(1.0f, (1.0f - t) * 2.0f);
            float b = 0.0f;
            float a = 0.8f;

            AABB box = new AABB(d.minX(), d.minY(), d.minZ(),
                    d.maxX() + 1.0, d.maxY() + 1.0, d.maxZ() + 1.0);
            renderBox(poseStack, buffer, box, r, g, b, a);
        }

        poseStack.popPose();
    }

    private static void renderBox(PoseStack poseStack, VertexConsumer buffer, AABB box,
                                  float r, float g, float b, float a) {
        float x0 = (float) box.minX, y0 = (float) box.minY, z0 = (float) box.minZ;
        float x1 = (float) box.maxX, y1 = (float) box.maxY, z1 = (float) box.maxZ;
        var matrix = poseStack.last();

        line(buffer, matrix, x0, y0, z0, x1, y0, z0, r, g, b, a);
        line(buffer, matrix, x1, y0, z0, x1, y0, z1, r, g, b, a);
        line(buffer, matrix, x1, y0, z1, x0, y0, z1, r, g, b, a);
        line(buffer, matrix, x0, y0, z1, x0, y0, z0, r, g, b, a);
        line(buffer, matrix, x0, y1, z0, x1, y1, z0, r, g, b, a);
        line(buffer, matrix, x1, y1, z0, x1, y1, z1, r, g, b, a);
        line(buffer, matrix, x1, y1, z1, x0, y1, z1, r, g, b, a);
        line(buffer, matrix, x0, y1, z1, x0, y1, z0, r, g, b, a);
        line(buffer, matrix, x0, y0, z0, x0, y1, z0, r, g, b, a);
        line(buffer, matrix, x1, y0, z0, x1, y1, z0, r, g, b, a);
        line(buffer, matrix, x1, y0, z1, x1, y1, z1, r, g, b, a);
        line(buffer, matrix, x0, y0, z1, x0, y1, z1, r, g, b, a);
    }

    private static void line(VertexConsumer buffer, PoseStack.Pose matrix,
                             float x0, float y0, float z0, float x1, float y1, float z1,
                             float r, float g, float b, float a) {
        float dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
        float len = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (len == 0) return;
        dx /= len; dy /= len; dz /= len;
        buffer.addVertex(matrix, x0, y0, z0).setColor(r, g, b, a).setNormal(matrix, dx, dy, dz);
        buffer.addVertex(matrix, x1, y1, z1).setColor(r, g, b, a).setNormal(matrix, dx, dy, dz);
    }
}