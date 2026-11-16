package com.mcwiz.labeler.region;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderContext;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.phys.Vec3;

public final class RegionBorderOverlay {
    public static final int REGION_SIZE = 512;
    public static final int DEFAULT_RADIUS = 1;
    public static final int MAX_RADIUS = 4;

    private static boolean enabled = false;
    private static int radius = DEFAULT_RADIUS;

    public static void render(WorldRenderContext context) {
        if (!enabled) return;

        Minecraft client = Minecraft.getInstance();
        if (client.player == null || client.level == null) return;

        Player player = client.player;
        int regionX = regionCoord(player.getBlockX());
        int regionZ = regionCoord(player.getBlockZ());

        int xStartBoundary = (regionX - radius) * REGION_SIZE;
        int xEndBoundary = (regionX + radius + 1) * REGION_SIZE;
        int zStartBoundary = (regionZ - radius) * REGION_SIZE;
        int zEndBoundary = (regionZ + radius + 1) * REGION_SIZE;

        int yMin = client.level.getMinY();
        int yMax = client.level.getMaxY();
        int yMid = Math.max(yMin, Math.min(yMax, player.getBlockY()));

        Camera camera = client.gameRenderer.getMainCamera();
        Vec3 cam = camera.getPosition();

        PoseStack poseStack = context.matrices();
        poseStack.pushPose();
        poseStack.translate(-cam.x, -cam.y, -cam.z);

        VertexConsumer buffer = context.consumers().getBuffer(RenderType.lines());
        PoseStack.Pose pose = poseStack.last();

        for (int x = xStartBoundary; x <= xEndBoundary; x += REGION_SIZE) {
            boolean currentEdge = x == regionX * REGION_SIZE || x == (regionX + 1) * REGION_SIZE;
            float r = currentEdge ? 1.0f : 0.25f;
            float g = currentEdge ? 0.88f : 0.75f;
            float b = currentEdge ? 0.25f : 1.0f;
            float a = currentEdge ? 0.95f : 0.55f;
            line(buffer, pose, x, yMin, zStartBoundary, x, yMin, zEndBoundary, r, g, b, a);
            line(buffer, pose, x, yMid, zStartBoundary, x, yMid, zEndBoundary, r, g, b, a);
            line(buffer, pose, x, yMax, zStartBoundary, x, yMax, zEndBoundary, r, g, b, a);
            for (int z = zStartBoundary; z <= zEndBoundary; z += REGION_SIZE) {
                line(buffer, pose, x, yMin, z, x, yMax, z, r, g, b, a);
            }
        }

        for (int z = zStartBoundary; z <= zEndBoundary; z += REGION_SIZE) {
            boolean currentEdge = z == regionZ * REGION_SIZE || z == (regionZ + 1) * REGION_SIZE;
            float r = currentEdge ? 1.0f : 1.0f;
            float g = currentEdge ? 0.88f : 0.45f;
            float b = currentEdge ? 0.25f : 0.85f;
            float a = currentEdge ? 0.95f : 0.50f;
            line(buffer, pose, xStartBoundary, yMin, z, xEndBoundary, yMin, z, r, g, b, a);
            line(buffer, pose, xStartBoundary, yMid, z, xEndBoundary, yMid, z, r, g, b, a);
            line(buffer, pose, xStartBoundary, yMax, z, xEndBoundary, yMax, z, r, g, b, a);
        }

        poseStack.popPose();
    }

    public static boolean toggle() {
        enabled = !enabled;
        return enabled;
    }

    public static void setEnabled(boolean value) {
        enabled = value;
    }

    public static boolean isEnabled() {
        return enabled;
    }

    public static int setRadius(int value) {
        radius = Math.max(0, Math.min(MAX_RADIUS, value));
        return radius;
    }

    public static int radius() {
        return radius;
    }

    public static String statusText() {
        Minecraft client = Minecraft.getInstance();
        if (client.player == null) {
            return "Region overlay " + (enabled ? "on" : "off") + ": no player";
        }
        int regionX = regionCoord(client.player.getBlockX());
        int regionZ = regionCoord(client.player.getBlockZ());
        return "Region overlay " + (enabled ? "on" : "off") + ": r." + regionX + "." + regionZ
                + ", radius " + radius;
    }

    public static int regionCoord(int blockCoord) {
        return Math.floorDiv(blockCoord, REGION_SIZE);
    }

    private static void line(
            VertexConsumer buffer,
            PoseStack.Pose pose,
            float x0,
            float y0,
            float z0,
            float x1,
            float y1,
            float z1,
            float r,
            float g,
            float b,
            float a
    ) {
        float dx = x1 - x0;
        float dy = y1 - y0;
        float dz = z1 - z0;
        float len = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (len == 0.0f) return;
        dx /= len;
        dy /= len;
        dz /= len;

        buffer.addVertex(pose, x0, y0, z0).setColor(r, g, b, a).setNormal(pose, dx, dy, dz);
        buffer.addVertex(pose, x1, y1, z1).setColor(r, g, b, a).setNormal(pose, dx, dy, dz);
    }

    private RegionBorderOverlay() {
    }
}
