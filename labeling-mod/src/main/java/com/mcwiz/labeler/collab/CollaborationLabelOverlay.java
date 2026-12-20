package com.mcwiz.labeler.collab;

import com.mcwiz.labeler.selection.BoundingBoxRenderer;
import com.mcwiz.labeler.proposals.ProposalMaskClient;
import com.mcwiz.labeler.proposals.ReplayOverlay;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderContext;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.List;

public final class CollaborationLabelOverlay {
    private static final int MAX_RENDERED_LABELS = 512;
    private static final double MAX_DISTANCE = 256.0;
    private static final double MAX_DISTANCE_SQ = MAX_DISTANCE * MAX_DISTANCE;

    private static List<RemoteLabel> labels = List.of();

    public static void replaceLabels(List<RemoteLabel> newLabels) {
        labels = List.copyOf(newLabels);
    }

    public static void clear() {
        labels = List.of();
    }

    public static List<RemoteLabel> labels() {
        return labels;
    }

    public static RemoteLabel findById(String id) {
        for (RemoteLabel label : labels) {
            if (label.id().equals(id)) return label;
        }
        return null;
    }

    public static boolean containsId(String id) {
        return findById(id) != null;
    }

    public static void render(WorldRenderContext context) {
        if (ReplayOverlay.active() || labels.isEmpty()) return;

        Minecraft client = Minecraft.getInstance();
        if (client.player == null) return;

        Camera camera = client.gameRenderer.getMainCamera();
        Vec3 cam = camera.getPosition();
        PoseStack poseStack = context.matrices();
        poseStack.pushPose();
        poseStack.translate(-cam.x, -cam.y, -cam.z);
        VertexConsumer buffer = context.consumers().getBuffer(RenderType.lines());

        int rendered = 0;
        for (RemoteLabel label : labels) {
            if (!label.hasMask() || !isNear(label, cam)) continue;
            if (!ProposalMaskClient.shouldRenderBox(label)) continue;
            if (rendered >= MAX_RENDERED_LABELS) break;

            float[] color = colorFor(label);
            BoundingBoxRenderer.renderBoxOutline(poseStack, buffer, label.box(), color[0], color[1], color[2], 0.65f);
            rendered++;
        }
        poseStack.popPose();
    }

    private static boolean isNear(RemoteLabel label, Vec3 cam) {
        AABB box = label.box();
        double closestX = clamp(cam.x, box.minX, box.maxX);
        double closestY = clamp(cam.y, box.minY, box.maxY);
        double closestZ = clamp(cam.z, box.minZ, box.maxZ);
        double dx = cam.x - closestX;
        double dy = cam.y - closestY;
        double dz = cam.z - closestZ;
        return dx * dx + dy * dy + dz * dz <= MAX_DISTANCE_SQ;
    }

    private static float[] colorFor(RemoteLabel label) {
        String review = label.reviewStatus() == null ? "" : label.reviewStatus();
        if ("pending".equals(review)) return new float[]{0.3f, 0.65f, 1.0f};
        if ("accepted".equals(review)) return new float[]{0.2f, 0.9f, 0.35f};
        if ("rejected_hard".equals(review)) return new float[]{1.0f, 0.25f, 0.2f};
        if ("rejected_ignore".equals(review)) return new float[]{0.55f, 0.55f, 0.55f};

        String category = label.category();
        int hash = category == null ? 0 : category.hashCode();
        float r = 0.35f + ((hash >>> 16) & 0x7F) / 255.0f;
        float g = 0.35f + ((hash >>> 8) & 0x7F) / 255.0f;
        float b = 0.35f + (hash & 0x7F) / 255.0f;
        return new float[]{Math.min(r, 0.9f), Math.min(g, 0.9f), Math.min(b, 0.9f)};
    }

    private static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }

    public record RemoteLabel(
            String id,
            String category,
            String sourceType,
            String reviewStatus,
            String tags,
            String visualLayer,
            long revision,
            boolean hasMask,
            int x,
            int y,
            int z,
            int width,
            int height,
            int length,
            int includedCount) {

        public AABB box() {
            return new AABB(x, y, z, x + width, y + height, z + length);
        }

        public int maxXInclusive() {
            return x + width - 1;
        }

        public int maxYInclusive() {
            return y + height - 1;
        }

        public int maxZInclusive() {
            return z + length - 1;
        }
    }

    private CollaborationLabelOverlay() {
    }
}
