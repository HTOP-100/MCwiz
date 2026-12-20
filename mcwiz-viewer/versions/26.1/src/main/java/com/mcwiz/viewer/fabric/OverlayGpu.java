package com.mcwiz.viewer.fabric;

import com.mcwiz.viewer.core.OverlayRenderer;
import com.mcwiz.viewer.core.ViewerCore;
import com.mojang.blaze3d.buffers.GpuBuffer;
import com.mojang.blaze3d.buffers.GpuBufferSlice;
import com.mojang.blaze3d.pipeline.BlendFunction;
import com.mojang.blaze3d.pipeline.ColorTargetState;
import com.mojang.blaze3d.pipeline.DepthStencilState;
import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.platform.CompareOp;
import com.mojang.blaze3d.shaders.UniformType;
import com.mojang.blaze3d.systems.RenderPass;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.textures.GpuTextureView;
import com.mojang.blaze3d.vertex.DefaultVertexFormat;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexFormat;
import net.fabricmc.fabric.api.client.rendering.v1.level.LevelRenderContext;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.DynamicUniforms;
import net.minecraft.resources.Identifier;
import net.minecraft.world.phys.Vec3;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.joml.Vector3fc;
import org.joml.Vector4f;

import java.nio.ByteBuffer;
import java.util.List;
import java.util.OptionalDouble;
import java.util.OptionalInt;

/**
 * The game-specific half of the overlay for Minecraft 26.1: vertex buffers on the graphics card and one render pass
 * that draws them. What is drawn and in which order is decided by the core.
 *
 * <p>26.1 still renders the way 1.21.9 to 1.21.11 do, so this is the reference layer of 1.21.10 with the names of
 * 26.1: one render pass per draw on the main render target (or the output textures the game overrides it with, as
 * {@code PreparedRenderType} does), the camera's view rotation on the model-view stack times the event's pose.
 */
final class OverlayGpu implements OverlayRenderer.Gpu<GpuBuffer> {
    static final OverlayGpu INSTANCE = new OverlayGpu();
    private static final int INDICES_PER_QUAD = 6;

    /**
     * The game's translucent position-colour quads ({@code RenderPipelines.DEBUG_FILLED_SNIPPET}, private in 26.1, so
     * its parts are repeated here), with back faces culled. The snippet already tests depth without writing it; in
     * 26.1 depth is not reversed yet, hence less-or-equal. Negative slope and constant depth bias pull fragments
     * towards the camera without moving vertices, covering depth interpolation differences between merged mask quads
     * and 1x1 block faces at close range (slope -0.1, constant -1, as in the labeling mod).
     */
    private static final RenderPipeline PIPELINE = RenderPipeline.builder()
            .withLocation(Identifier.fromNamespaceAndPath("mcwiz_viewer", "pipeline/overlay"))
            .withUniform("DynamicTransforms", UniformType.UNIFORM_BUFFER)
            .withUniform("Projection", UniformType.UNIFORM_BUFFER)
            .withVertexShader("core/position_color")
            .withFragmentShader("core/position_color")
            .withColorTargetState(new ColorTargetState(BlendFunction.TRANSLUCENT))
            .withVertexFormat(DefaultVertexFormat.POSITION_COLOR, VertexFormat.Mode.QUADS)
            .withDepthStencilState(new DepthStencilState(CompareOp.LESS_THAN_OR_EQUAL, false, -0.1f, -1.0f))
            .withCull(true)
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

    void render(ViewerCore<GpuBuffer> core, LevelRenderContext context) {
        if (core.renderingSuspended()) return;
        Minecraft client = Minecraft.getInstance();
        if (client.player == null || client.level == null) return;
        // The position the frame is drawn from, as extracted into the render state (Camera.position() of this frame).
        Vec3 cam = context.levelState().cameraRenderState.pos;
        Vector3fc look = client.gameRenderer.getMainCamera().forwardVector();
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

    private static void draw(LevelRenderContext context, List<OverlayRenderer.Draw<GpuBuffer>> draws) {
        int count = draws.size();
        int maxQuads = 0;
        Matrix4f view = new Matrix4f(RenderSystem.getModelViewMatrix());
        // The pose stack the main pass made; back at identity by the end of it, kept as the reference does.
        PoseStack poseStack = context.poseStack();
        if (poseStack != null) view.mul(poseStack.last().pose());
        DynamicUniforms.Transform[] transforms = new DynamicUniforms.Transform[count];
        for (int i = 0; i < count; i++) {
            OverlayRenderer.Draw<GpuBuffer> draw = draws.get(i);
            maxQuads = Math.max(maxQuads, draw.quadCount());
            // Vertices are in the part's own coordinates; the core took the offset to the camera in doubles.
            Matrix4f modelView = new Matrix4f(view).translate(draw.offsetX(), draw.offsetY(), draw.offsetZ());
            transforms[i] = new DynamicUniforms.Transform(modelView,
                    new Vector4f(draw.red(), draw.green(), draw.blue(), draw.alpha()), NO_OFFSET, IDENTITY);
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
