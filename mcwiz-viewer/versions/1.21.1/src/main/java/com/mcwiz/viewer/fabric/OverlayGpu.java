package com.mcwiz.viewer.fabric;

import com.mcwiz.viewer.core.MaskMesher;
import com.mcwiz.viewer.core.OverlayRenderer;
import com.mcwiz.viewer.core.ViewerCore;
import com.mojang.blaze3d.platform.GlStateManager;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.BufferBuilder;
import com.mojang.blaze3d.vertex.ByteBufferBuilder;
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

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

/**
 * The game-specific half of the overlay for Minecraft 1.21.1: a {@link VertexBuffer} on the graphics card per mesh,
 * drawn with the game's position-colour shader. What is drawn and in which order is decided by the core.
 *
 * <p>This version renders through OpenGL state that {@link RenderSystem} tracks, so the draw sets what it needs
 * and puts back what it found. It is modelled on the stars in {@code LevelRenderer.renderSky} and
 * {@code createStars}: a static {@code VertexBuffer} of quads built once, then per frame {@code bind},
 * {@code drawWithShader(modelView, projection, shader)} with the colour in {@code RenderSystem.setShaderColor},
 * and {@code VertexBuffer.unbind()}.
 */
final class OverlayGpu implements OverlayRenderer.Gpu<VertexBuffer> {
    static final OverlayGpu INSTANCE = new OverlayGpu();

    /** One vertex of the core's mesh and of {@code POSITION_COLOR}: three floats, then red, green, blue, alpha. */
    private static final int VERTEX_BYTES = MaskMesher.VERTEX_BYTES;
    private static final int COLOR_OFFSET = 12;

    /** Reused for every part: the uniform copies it when it is set. */
    private final Matrix4f modelView = new Matrix4f();

    @Override
    public VertexBuffer upload(ByteBuffer vertices, int quadCount) {
        int vertexCount = quadCount * 4;
        if (vertices.remaining() != vertexCount * VERTEX_BYTES
                || DefaultVertexFormat.POSITION_COLOR.getVertexSize() != VERTEX_BYTES) {
            throw new IllegalArgumentException("MCwiz overlay: " + vertices.remaining() + " bytes for "
                    + quadCount + " quads, vertex size " + DefaultVertexFormat.POSITION_COLOR.getVertexSize());
        }
        // duplicate() starts big-endian whatever the source is; the core writes native order.
        ByteBuffer source = vertices.duplicate().order(ByteOrder.nativeOrder());
        int base = source.position();
        VertexBuffer buffer = new VertexBuffer(VertexBuffer.Usage.STATIC);
        boolean uploaded = false;
        // A builder of its own rather than the Tesselator's shared one: a part is up to 32 MB, which would stay
        // allocated in the shared builder for the rest of the session. This one is freed when the mesh is on the card.
        try (ByteBufferBuilder bytes = new ByteBufferBuilder(vertexCount * VERTEX_BYTES)) {
            BufferBuilder builder = new BufferBuilder(bytes, VertexFormat.Mode.QUADS, DefaultVertexFormat.POSITION_COLOR);
            for (int i = 0, at = base; i < vertexCount; i++, at += VERTEX_BYTES) {
                builder.addVertex(source.getFloat(at), source.getFloat(at + 4), source.getFloat(at + 8))
                        .setColor(source.get(at + COLOR_OFFSET) & 0xFF, source.get(at + COLOR_OFFSET + 1) & 0xFF,
                                source.get(at + COLOR_OFFSET + 2) & 0xFF, source.get(at + COLOR_OFFSET + 3) & 0xFF);
            }
            // As createStars does: bind first, so the shared quad index buffer is recorded in this vertex array.
            buffer.bind();
            buffer.upload(builder.buildOrThrow()); // closes the mesh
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

    void render(ViewerCore<VertexBuffer> core, WorldRenderContext context) {
        if (core.renderingSuspended()) return;
        Minecraft client = Minecraft.getInstance();
        if (client.player == null || client.level == null) return;
        Camera camera = client.gameRenderer.getMainCamera();
        Vec3 cam = camera.getPosition();
        Vector3f look = camera.getLookVector();
        try {
            // Uploads make GL objects here, so guard them along with drawing.
            List<OverlayRenderer.Draw<VertexBuffer>> draws = core.frame(this, cam.x, cam.y, cam.z,
                    look.x(), look.y(), look.z(),
                    client.options.getEffectiveRenderDistance() * 16, client.level::hasChunk);
            if (!draws.isEmpty()) draw(context, draws);
        } catch (RuntimeException e) {
            // A broken overlay must not take the game down with it, frame after frame.
            ViewerMod.LOGGER.error("The MCwiz overlay failed to draw and is switched off; "
                    + "/mcwizview clear tries again", e);
            core.suspendRendering();
        }
    }

    private void draw(WorldRenderContext context, List<OverlayRenderer.Draw<VertexBuffer>> draws) {
        ShaderInstance shader = GameRenderer.getPositionColorShader();
        if (shader == null) return; // Retry next frame while resources reload.
        // The matrices the terrain is drawn with: renderLevel passes both to renderSectionLayer, which hands them to
        // the shader as ModelViewMat (the camera's rotation, no translation) and ProjMat (with view bobbing).
        Matrix4f view = context.positionMatrix();
        Matrix4f projection = context.projectionMatrix();

        SavedState saved = SavedState.capture();
        try {
            RenderSystem.enableBlend();
            RenderSystem.blendFuncSeparate(GL11.GL_SRC_ALPHA, GL11.GL_ONE_MINUS_SRC_ALPHA,
                    GL11.GL_ONE, GL11.GL_ONE_MINUS_SRC_ALPHA); // the game's TRANSLUCENT_TRANSPARENCY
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
            // The core hands the parts over farthest first, which is the order to blend them in.
            for (OverlayRenderer.Draw<VertexBuffer> draw : draws) {
                // Vertices are in the part's own coordinates; the core took the offset to the camera in doubles.
                modelView.set(view).translate(draw.offsetX(), draw.offsetY(), draw.offsetZ());
                // drawWithShader reads the colour modulator from here (ShaderInstance.setDefaultUniforms).
                RenderSystem.setShaderColor(draw.red(), draw.green(), draw.blue(), draw.alpha());
                VertexBuffer buffer = draw.handle();
                buffer.bind();
                // Draws the whole buffer, which holds exactly draw.quadCount() quads: the core gives a part's
                // handle and its quad count from the same upload.
                buffer.drawWithShader(modelView, projection, shader);
            }
        } finally {
            VertexBuffer.unbind();
            saved.restore();
        }
    }

    /**
     * What the draw changes, as OpenGL has it before the draw. {@code GlStateManager} keeps its own copy of this
     * state but no getters for it, so it is read from OpenGL, once per frame that draws, and put back through
     * {@link RenderSystem}, which keeps that copy in step.
     */
    private record SavedState(boolean blend, int srcRgb, int dstRgb, int srcAlpha, int dstAlpha,
                              boolean depthTest, int depthFunc, boolean depthMask,
                              boolean polygonOffsetFill, float polygonOffsetFactor, float polygonOffsetUnits,
                              boolean cull, float[] color) {
        static SavedState capture() {
            return new SavedState(
                    GL11.glIsEnabled(GL11.GL_BLEND),
                    GlStateManager._getInteger(GL14.GL_BLEND_SRC_RGB),
                    GlStateManager._getInteger(GL14.GL_BLEND_DST_RGB),
                    GlStateManager._getInteger(GL14.GL_BLEND_SRC_ALPHA),
                    GlStateManager._getInteger(GL14.GL_BLEND_DST_ALPHA),
                    GL11.glIsEnabled(GL11.GL_DEPTH_TEST),
                    GlStateManager._getInteger(GL11.GL_DEPTH_FUNC),
                    GL11.glGetBoolean(GL11.GL_DEPTH_WRITEMASK),
                    GL11.glIsEnabled(GL11.GL_POLYGON_OFFSET_FILL),
                    GL11.glGetFloat(GL11.GL_POLYGON_OFFSET_FACTOR),
                    GL11.glGetFloat(GL11.GL_POLYGON_OFFSET_UNITS),
                    GL11.glIsEnabled(GL11.GL_CULL_FACE),
                    RenderSystem.getShaderColor().clone()); // the live array, not a copy
        }

        void restore() {
            RenderSystem.setShaderColor(color[0], color[1], color[2], color[3]);
            if (polygonOffsetFill) RenderSystem.enablePolygonOffset(); else RenderSystem.disablePolygonOffset();
            RenderSystem.polygonOffset(polygonOffsetFactor, polygonOffsetUnits);
            if (cull) RenderSystem.enableCull(); else RenderSystem.disableCull();
            RenderSystem.depthMask(depthMask);
            RenderSystem.depthFunc(depthFunc);
            if (depthTest) RenderSystem.enableDepthTest(); else RenderSystem.disableDepthTest();
            RenderSystem.blendFuncSeparate(srcRgb, dstRgb, srcAlpha, dstAlpha);
            if (blend) RenderSystem.enableBlend(); else RenderSystem.disableBlend();
        }
    }

    private OverlayGpu() {
    }
}
