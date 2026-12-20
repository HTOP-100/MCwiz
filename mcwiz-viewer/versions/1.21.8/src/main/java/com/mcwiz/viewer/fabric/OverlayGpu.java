package com.mcwiz.viewer.fabric;

import com.mcwiz.viewer.core.OverlayRenderer;
import com.mcwiz.viewer.core.ViewerCore;
import com.mojang.blaze3d.buffers.GpuBuffer;
import com.mojang.blaze3d.buffers.GpuBufferSlice;
import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.systems.RenderPass;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.textures.GpuTextureView;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexFormat;
import net.fabricmc.fabric.api.client.rendering.v1.WorldRenderContext;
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
import java.util.List;
import java.util.OptionalDouble;
import java.util.OptionalInt;

/**
 * The game-specific half of the overlay for Minecraft 1.21.6 to 1.21.8: vertex buffers on the graphics card and one
 * render pass that draws them. What is drawn and in which order is decided by the core.
 */
final class OverlayGpu implements OverlayRenderer.Gpu<GpuBuffer> {
    static final OverlayGpu INSTANCE = new OverlayGpu();
    private static final int INDICES_PER_QUAD = 6;

    /** The game's translucent position-colour quads, with back faces culled and without writing depth. */
    private static final RenderPipeline PIPELINE = RenderPipeline.builder(RenderPipelines.DEBUG_FILLED_SNIPPET)
            .withLocation(ResourceLocation.fromNamespaceAndPath("mcwiz_viewer", "pipeline/overlay"))
            .withCull(true)
            // Pull fragments towards the camera in depth only. Moving faces along their normals
            // opens cracks at convex steps and blends the overlay twice at concave steps.
            // The slope term covers depth interpolation differences between merged mask quads and 1x1 block faces
            // at close range where non-reversed depth ULPs shrink quadratically.
            .withDepthBias(-0.1f, -1.0f)
            .withDepthWrite(false)
            .build();
    private static final Vector3f NO_OFFSET = new Vector3f();
    private static final Matrix4f IDENTITY = new Matrix4f();

    @Override
    public GpuBuffer upload(ByteBuffer vertices, int quadCount) {
        return RenderSystem.getDevice().createBuffer(() -> "MCwiz overlay part", GpuBuffer.USAGE_VERTEX, vertices);
    }

    @Override
    public void release(GpuBuffer handle) {
        handle.close();
    }

    void render(ViewerCore<GpuBuffer> core, WorldRenderContext context) {
        if (core.renderingSuspended()) return;
        Minecraft client = Minecraft.getInstance();
        if (client.player == null || client.level == null) return;
        Camera camera = client.gameRenderer.getMainCamera();
        Vec3 cam = camera.getPosition();
        Vector3f look = camera.getLookVector();
        try {
            List<OverlayRenderer.Draw<GpuBuffer>> draws = core.frame(this, cam.x, cam.y, cam.z,
                    look.x(), look.y(), look.z(),
                    client.options.getEffectiveRenderDistance() * 16, client.level::hasChunk);
            if (draws.isEmpty()) return;
            draw(context, draws);
        } catch (RuntimeException e) {
            // A broken overlay must not take the game down with it, frame after frame.
            ViewerMod.LOGGER.error("The MCwiz overlay failed to draw and is switched off; "
                    + "/mcwizview clear tries again", e);
            core.suspendRendering();
        }
    }

    private static void draw(WorldRenderContext context, List<OverlayRenderer.Draw<GpuBuffer>> draws) {
        int count = draws.size();
        int maxQuads = 0;
        // LevelRenderer.renderLevel has put the camera's rotation on the model-view stack for the whole frame graph.
        // The pose stack of the main pass is still at its root here; it is multiplied in as the reference does.
        Matrix4f view = new Matrix4f(RenderSystem.getModelViewMatrix());
        PoseStack poses = context.matrixStack();
        if (poses != null) view.mul(poses.last().pose());
        DynamicUniforms.Transform[] transforms = new DynamicUniforms.Transform[count];
        for (int i = 0; i < count; i++) {
            OverlayRenderer.Draw<GpuBuffer> draw = draws.get(i);
            maxQuads = Math.max(maxQuads, draw.quadCount());
            // Vertices are in the part's own coordinates; the core took the offset to the camera in doubles.
            Matrix4f modelView = new Matrix4f(view).translate(draw.offsetX(), draw.offsetY(), draw.offsetZ());
            transforms[i] = new DynamicUniforms.Transform(modelView,
                    new Vector4f(draw.red(), draw.green(), draw.blue(), draw.alpha()), NO_OFFSET, IDENTITY, 0.0f);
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
                () -> "MCwiz overlay", colorView, OptionalInt.empty(), depthView, OptionalDouble.empty())) {
            pass.setPipeline(PIPELINE);
            RenderSystem.bindDefaultUniforms(pass);
            pass.setIndexBuffer(indexBuffer, indexType);
            // The core hands the parts over farthest first, which is the order to blend them in.
            for (int i = 0; i < count; i++) {
                OverlayRenderer.Draw<GpuBuffer> draw = draws.get(i);
                pass.setUniform("DynamicTransforms", slices[i]);
                pass.setVertexBuffer(0, draw.handle());
                pass.drawIndexed(0, 0, draw.quadCount() * INDICES_PER_QUAD, 1);
            }
        }
    }

    private OverlayGpu() {
    }
}
