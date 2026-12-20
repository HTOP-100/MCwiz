package com.mcwiz.viewer.fabric;

import com.mcwiz.viewer.core.MaskMesher;
import com.mcwiz.viewer.core.OverlayRenderer;
import com.mcwiz.viewer.core.ViewerCore;
import com.mojang.blaze3d.platform.GlStateManager;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.BufferBuilder;
import com.mojang.blaze3d.vertex.DefaultVertexFormat;
import com.mojang.blaze3d.vertex.VertexBuffer;
import com.mojang.blaze3d.vertex.VertexFormat;
import net.fabricmc.fabric.api.client.rendering.v1.WorldRenderContext;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.GameRenderer;
import net.minecraft.client.renderer.ShaderInstance;
import net.minecraft.world.phys.Vec3;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL14;
import org.lwjgl.opengl.GL15;
import org.lwjgl.opengl.GL20;
import org.lwjgl.opengl.GL30;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

/**
 * The game-specific half of the overlay for Minecraft 1.20 and 1.20.1: one {@link VertexBuffer} per part on the
 * graphics card, drawn with the game's position-colour shader. What is drawn and in which order is decided by the
 * core.
 *
 * <p>The draw follows the stars of {@code LevelRenderer.renderSky}: shader colour through
 * {@link RenderSystem#setShaderColor}, {@code bind}, {@code drawWithShader(model-view, projection, shader)},
 * {@link VertexBuffer#unbind}. The upload follows the clouds of {@code LevelRenderer.renderClouds}: a
 * {@link BufferBuilder} filled once, {@code new VertexBuffer(STATIC)}, {@code bind}, {@code upload}, {@code unbind}.
 *
 * <p>Rendering in this version is a state machine. The overlay reads every piece of state it is about to change from
 * OpenGL before its first change in a frame and puts it back through {@link RenderSystem} (so that the cache in
 * {@code GlStateManager} agrees with OpenGL afterwards) when the frame's work is done, also when it failed.
 */
final class OverlayGpu implements OverlayRenderer.Gpu<VertexBuffer> {
    static final OverlayGpu INSTANCE = new OverlayGpu();
    /** What the builder starts with. It grows in steps of 2 MB to the largest mesh and keeps that memory. */
    private static final int INITIAL_BUILDER_BYTES = 2 << 20;

    /** One builder for every upload; the game's builders cannot give memory back, so a new one each time would leak. */
    private BufferBuilder builder;
    /** The state as found at the first change of this frame, or null while nothing has been changed. */
    private SavedState saved;

    @Override
    public VertexBuffer upload(ByteBuffer vertices, int quadCount) {
        save();
        VertexBuffer buffer = new VertexBuffer(VertexBuffer.Usage.STATIC);
        boolean uploaded = false;
        try {
            buffer.bind();
            // The batch goes straight from the builder into upload, which puts the vertices on the card, points the
            // buffer's vertex array at the game's shared quad index buffer, and releases the batch, also when it
            // throws; a batch that is never released would make the builder grow with every later mesh.
            buffer.upload(bake(vertices, quadCount));
            uploaded = true;
        } finally {
            VertexBuffer.unbind();
            if (!uploaded) buffer.close();
        }
        return buffer;
    }

    @Override
    public void release(VertexBuffer handle) {
        handle.close();
    }

    /** Called from {@code WorldRenderEvents.AFTER_TRANSLUCENT} on the render thread, once per frame. */
    void render(ViewerCore<VertexBuffer> core, WorldRenderContext context) {
        if (core.renderingSuspended()) return;
        Minecraft client = Minecraft.getInstance();
        if (client.player == null || client.level == null) return;
        Camera camera = context.camera();
        Vec3 cam = camera.getPosition();
        Vector3f look = camera.getLookVector();
        try {
            // Uploads happen in here, so the frame is inside the try as well as the draw.
            List<OverlayRenderer.Draw<VertexBuffer>> draws = core.frame(this, cam.x, cam.y, cam.z,
                    look.x(), look.y(), look.z(),
                    client.options.getEffectiveRenderDistance() * 16, client.level::hasChunk);
            if (!draws.isEmpty()) draw(context, draws);
        } catch (RuntimeException e) {
            fail(core, e);
        } finally {
            if (saved != null) {
                SavedState found = saved;
                saved = null;
                try {
                    found.restore();
                } catch (RuntimeException e) {
                    fail(core, e);
                }
            }
        }
    }

    private void fail(ViewerCore<VertexBuffer> core, RuntimeException e) {
        if (core.renderingSuspended()) return;
        // A broken overlay must not take the game down with it, frame after frame.
        ViewerMod.LOGGER.error("The MCwiz overlay failed to draw and is switched off; /mcwizview clear tries again", e);
        core.suspendRendering();
    }

    private void draw(WorldRenderContext context, List<OverlayRenderer.Draw<VertexBuffer>> draws) {
        ShaderInstance shader = GameRenderer.getPositionColorShader();
        if (shader == null) return; // only while the game's shaders are being loaded
        save();
        // The matrices translucent terrain was just drawn with (LevelRenderer.renderChunkLayer): the camera's
        // rotation from the level's pose stack, and the projection, view bobbing included.
        Matrix4f view = context.matrixStack().last().pose();
        Matrix4f projection = context.projectionMatrix();

        // The translucent blend of the game's TRANSLUCENT_TRANSPARENCY and of the clouds. The shader's own blend node
        // (position_color.json: srcalpha, 1-srcalpha, add) may be applied on top of it in ShaderInstance.apply; that
        // changes only the alpha written into the target, not the colour.
        RenderSystem.enableBlend();
        RenderSystem.blendFuncSeparate(GlStateManager.SourceFactor.SRC_ALPHA, GlStateManager.DestFactor.ONE_MINUS_SRC_ALPHA,
                GlStateManager.SourceFactor.ONE, GlStateManager.DestFactor.ONE_MINUS_SRC_ALPHA);
        RenderSystem.enableDepthTest();
        RenderSystem.depthFunc(GL11.GL_LEQUAL);
        RenderSystem.depthMask(false);
        // Pull fragments towards the camera in depth only, as the labeling mod does on newer versions:
        // moving faces along their normals would open cracks at convex steps and blend twice at concave ones.
        // The slope term covers depth interpolation differences between merged mask quads and 1x1 block faces,
        // especially at close range where non-reversed depth ULPs shrink quadratically.
        RenderSystem.enablePolygonOffset();
        RenderSystem.polygonOffset(-0.1f, -1.0f);
        RenderSystem.enableCull();

        Matrix4f modelView = new Matrix4f();
        // The core hands the parts over farthest first, which is the order to blend them in.
        for (OverlayRenderer.Draw<VertexBuffer> draw : draws) {
            // Vertices are in the part's own coordinates; the core took the offset to the camera in doubles.
            modelView.set(view).translate(draw.offsetX(), draw.offsetY(), draw.offsetZ());
            // The colour modulator: drawWithShader passes RenderSystem's shader colour as ColorModulator.
            RenderSystem.setShaderColor(draw.red(), draw.green(), draw.blue(), draw.alpha());
            VertexBuffer buffer = draw.handle();
            buffer.bind();
            // One glDrawElements of all of the buffer's quads (draw.quadCount() of them; the buffer holds no more).
            buffer.drawWithShader(modelView, projection, shader);
        }
        VertexBuffer.unbind();
    }

    /** Lays the core's baked vertices out in the game's builder: position and colour, four vertices a quad. */
    private BufferBuilder.RenderedBuffer bake(ByteBuffer vertices, int quadCount) {
        if (builder == null) builder = new BufferBuilder(INITIAL_BUILDER_BYTES);
        BufferBuilder out = builder;
        // Native byte order is the contract of Gpu.upload; a duplicate keeps the core's buffer untouched.
        ByteBuffer in = vertices.duplicate().order(ByteOrder.nativeOrder());
        int base = in.position();
        int count = quadCount * 4;
        out.begin(VertexFormat.Mode.QUADS, DefaultVertexFormat.POSITION_COLOR);
        try {
            for (int i = 0; i < count; i++) {
                int at = base + i * MaskMesher.VERTEX_BYTES;
                // The colour bytes go over as they lie in memory, red first, as the reference uploads them raw.
                out.vertex(in.getFloat(at), in.getFloat(at + 4), in.getFloat(at + 8))
                        .color(in.get(at + 12) & 0xFF, in.get(at + 13) & 0xFF,
                                in.get(at + 14) & 0xFF, in.get(at + 15) & 0xFF)
                        .endVertex();
            }
        } catch (RuntimeException e) {
            // Close the batch and give it back, so that the builder can begin again.
            try {
                out.end().release();
            } catch (RuntimeException suppressed) {
                e.addSuppressed(suppressed);
            }
            throw e;
        }
        return out.end();
    }

    private void save() {
        if (saved == null) saved = SavedState.read();
    }

    /**
     * The OpenGL state the overlay changes. Read with glGet before the first change of a frame; that costs one
     * round trip to the driver in a frame in which the overlay uploads or draws, and none in the others.
     *
     * <p>Not saved, because the overlay leaves it as every draw of the game with a {@code VertexBuffer} leaves it: the
     * caches of {@code ShaderInstance} (cleared by {@code ShaderInstance.clear}), of {@code BufferUploader}
     * (invalidated by {@code VertexBuffer.bind} and {@code unbind}), and of {@code BlendMode}.
     */
    private static final class SavedState {
        private boolean blend;
        private int blendSrcRgb;
        private int blendDstRgb;
        private int blendSrcAlpha;
        private int blendDstAlpha;
        private int blendEquationRgb;
        private int blendEquationAlpha;
        private boolean depthTest;
        private int depthFunc;
        private boolean depthMask;
        private boolean polygonOffsetFill;
        private float polygonOffsetFactor;
        private float polygonOffsetUnits;
        private boolean cull;
        private float[] shaderColor;
        private int program;
        private int vertexArray;
        private int arrayBuffer;

        static SavedState read() {
            RenderSystem.assertOnRenderThread();
            SavedState state = new SavedState();
            state.blend = GL11.glIsEnabled(GL11.GL_BLEND);
            state.blendSrcRgb = GL11.glGetInteger(GL14.GL_BLEND_SRC_RGB);
            state.blendDstRgb = GL11.glGetInteger(GL14.GL_BLEND_DST_RGB);
            state.blendSrcAlpha = GL11.glGetInteger(GL14.GL_BLEND_SRC_ALPHA);
            state.blendDstAlpha = GL11.glGetInteger(GL14.GL_BLEND_DST_ALPHA);
            state.blendEquationRgb = GL11.glGetInteger(GL20.GL_BLEND_EQUATION_RGB);
            state.blendEquationAlpha = GL11.glGetInteger(GL20.GL_BLEND_EQUATION_ALPHA);
            state.depthTest = GL11.glIsEnabled(GL11.GL_DEPTH_TEST);
            state.depthFunc = GL11.glGetInteger(GL11.GL_DEPTH_FUNC);
            state.depthMask = GL11.glGetBoolean(GL11.GL_DEPTH_WRITEMASK);
            state.polygonOffsetFill = GL11.glIsEnabled(GL11.GL_POLYGON_OFFSET_FILL);
            state.polygonOffsetFactor = GL11.glGetFloat(GL11.GL_POLYGON_OFFSET_FACTOR);
            state.polygonOffsetUnits = GL11.glGetFloat(GL11.GL_POLYGON_OFFSET_UNITS);
            state.cull = GL11.glIsEnabled(GL11.GL_CULL_FACE);
            // RenderSystem keeps the shader colour itself; getShaderColor returns its live array.
            state.shaderColor = RenderSystem.getShaderColor().clone();
            state.program = GL11.glGetInteger(GL20.GL_CURRENT_PROGRAM);
            state.vertexArray = GL11.glGetInteger(GL30.GL_VERTEX_ARRAY_BINDING);
            state.arrayBuffer = GL11.glGetInteger(GL15.GL_ARRAY_BUFFER_BINDING);
            return state;
        }

        void restore() {
            if (blend) RenderSystem.enableBlend(); else RenderSystem.disableBlend();
            RenderSystem.blendFuncSeparate(blendSrcRgb, blendDstRgb, blendSrcAlpha, blendDstAlpha);
            // Not cached by GlStateManager (RenderSystem.blendEquation calls OpenGL directly), so set it directly.
            GL20.glBlendEquationSeparate(blendEquationRgb, blendEquationAlpha);
            if (depthTest) RenderSystem.enableDepthTest(); else RenderSystem.disableDepthTest();
            RenderSystem.depthFunc(depthFunc);
            RenderSystem.depthMask(depthMask);
            if (polygonOffsetFill) RenderSystem.enablePolygonOffset(); else RenderSystem.disablePolygonOffset();
            RenderSystem.polygonOffset(polygonOffsetFactor, polygonOffsetUnits);
            if (cull) RenderSystem.enableCull(); else RenderSystem.disableCull();
            RenderSystem.setShaderColor(shaderColor[0], shaderColor[1], shaderColor[2], shaderColor[3]);
            GlStateManager._glUseProgram(program);
            GlStateManager._glBindVertexArray(vertexArray);
            GlStateManager._glBindBuffer(GL15.GL_ARRAY_BUFFER, arrayBuffer);
        }
    }

    private OverlayGpu() {
    }
}
