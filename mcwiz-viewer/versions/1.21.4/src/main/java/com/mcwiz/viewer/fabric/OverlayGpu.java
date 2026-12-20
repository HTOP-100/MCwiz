package com.mcwiz.viewer.fabric;

import com.mcwiz.viewer.core.MaskMesher;
import com.mcwiz.viewer.core.OverlayRenderer;
import com.mcwiz.viewer.core.ViewerCore;
import com.mojang.blaze3d.buffers.BufferUsage;
import com.mojang.blaze3d.platform.GlStateManager;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.BufferBuilder;
import com.mojang.blaze3d.vertex.BufferUploader;
import com.mojang.blaze3d.vertex.ByteBufferBuilder;
import com.mojang.blaze3d.vertex.DefaultVertexFormat;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexBuffer;
import com.mojang.blaze3d.vertex.VertexFormat;
import net.fabricmc.fabric.api.client.rendering.v1.WorldRenderContext;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.CompiledShaderProgram;
import net.minecraft.client.renderer.CoreShaders;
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
 * The game-specific half of the overlay for Minecraft 1.21.4: one {@link VertexBuffer} per part on the graphics card,
 * drawn with the game's {@code position_color} core shader. What is drawn and in which order is decided by the core.
 *
 * <p>1.21.4 renders through OpenGL state that {@link RenderSystem} sets and keeps. A draw here follows the game's own
 * way of drawing a buffer it keeps on the card, {@code SkyRenderer.renderStars} with
 * {@link VertexBuffer#drawWithRenderType}: set the state, {@link VertexBuffer#bind}, then
 * {@link VertexBuffer#drawWithShader} with the model-view and projection matrices. Instead of a render type, whose
 * clean-up puts the game's defaults back rather than what was there, the state is set here directly, and every piece
 * of it that this class changes (blend, depth test and function, depth mask, polygon offset enable and factors,
 * cull, shader colour, vertex array, array buffer, program) is read from OpenGL before the first change of a frame
 * and put back at its end.
 *
 * <p>Called from {@code WorldRenderEvents.LAST}, which Fabric fires when the main pass of the level renderer returns:
 * after solid and translucent terrain, entities, and the block outline, with the main target bound and its depth
 * buffer holding the world.
 */
final class OverlayGpu implements OverlayRenderer.Gpu<VertexBuffer> {
    static final OverlayGpu INSTANCE = new OverlayGpu();

    /** The OpenGL state as it was before this class changed any of it in the current frame; null while unchanged. */
    private GlState saved;

    @Override
    public VertexBuffer upload(ByteBuffer vertices, int quadCount) {
        VertexFormat format = DefaultVertexFormat.POSITION_COLOR;
        if (format.getVertexSize() != MaskMesher.VERTEX_BYTES) {
            throw new IllegalStateException("position-colour vertices are " + format.getVertexSize()
                    + " bytes in this game, the core bakes " + MaskMesher.VERTEX_BYTES);
        }
        int vertexCount = quadCount * 4;
        // A view of its own, in the core's native byte order (a slice starts out big-endian).
        ByteBuffer source = vertices.slice().order(ByteOrder.nativeOrder());
        if (source.remaining() < vertexCount * MaskMesher.VERTEX_BYTES) {
            throw new IllegalArgumentException("MCwiz overlay mesh holds " + source.remaining() + " bytes, not "
                    + vertexCount * MaskMesher.VERTEX_BYTES);
        }
        saveState();
        VertexBuffer buffer = new VertexBuffer(BufferUsage.STATIC_WRITE);
        // Fed once per mesh into a builder of its own, sized to the mesh and freed after the upload.
        try (ByteBufferBuilder bytes = new ByteBufferBuilder(vertexCount * MaskMesher.VERTEX_BYTES)) {
            BufferBuilder builder = new BufferBuilder(bytes, VertexFormat.Mode.QUADS, format);
            for (int i = 0, at = 0; i < vertexCount; i++, at += MaskMesher.VERTEX_BYTES) {
                builder.addVertex(source.getFloat(at), source.getFloat(at + 4), source.getFloat(at + 8))
                        .setColor(source.get(at + 12) & 0xFF, source.get(at + 13) & 0xFF,
                                source.get(at + 14) & 0xFF, source.get(at + 15) & 0xFF);
            }
            buffer.bind();
            // Without index data of its own, the buffer draws with the game's shared sequential quad indices.
            buffer.upload(builder.buildOrThrow());
        } catch (RuntimeException e) {
            buffer.close();
            throw e;
        }
        return buffer;
    }

    @Override
    public void release(VertexBuffer handle) {
        saveState();
        handle.close();
    }

    void render(ViewerCore<VertexBuffer> core, WorldRenderContext context) {
        if (core.renderingSuspended()) return;
        Minecraft client = Minecraft.getInstance();
        if (client.player == null || client.level == null) return;
        Camera camera = context.camera();
        Vec3 cam = camera.getPosition();
        Vector3f look = camera.getLookVector();
        try {
            // Inside the try: frame() uploads and releases meshes through this class, which can throw as well.
            List<OverlayRenderer.Draw<VertexBuffer>> draws = core.frame(this, cam.x, cam.y, cam.z,
                    look.x(), look.y(), look.z(),
                    client.options.getEffectiveRenderDistance() * 16, client.level::hasChunk);
            if (!draws.isEmpty()) draw(context, draws);
        } catch (RuntimeException e) {
            // A broken overlay must not take the game down with it, frame after frame.
            ViewerMod.LOGGER.error("The MCwiz overlay failed to draw and is switched off; "
                    + "/mcwizview clear tries again", e);
            core.suspendRendering();
        } finally {
            GlState state = saved;
            saved = null;
            if (state != null) state.restore();
        }
    }

    private void draw(WorldRenderContext context, List<OverlayRenderer.Draw<VertexBuffer>> draws) {
        CompiledShaderProgram shader = Minecraft.getInstance().getShaderManager().getProgram(CoreShaders.POSITION_COLOR);
        if (shader == null) return; // Retry next frame while resources reload.
        // The camera's rotation, which LevelRenderer.renderLevel put on the model-view stack, times the pose stack of
        // the main pass (the identity at its end); the vertices are relative to the part, the offset to the camera.
        Matrix4f view = new Matrix4f(RenderSystem.getModelViewMatrix());
        PoseStack poses = context.matrixStack();
        if (poses != null) view.mul(poses.last().pose());
        Matrix4f projection = RenderSystem.getProjectionMatrix();
        Matrix4f modelView = new Matrix4f();

        saveState();
        // The game's translucent transparency (RenderStateShard.TRANSLUCENT_TRANSPARENCY).
        RenderSystem.enableBlend();
        RenderSystem.blendFuncSeparate(GlStateManager.SourceFactor.SRC_ALPHA, GlStateManager.DestFactor.ONE_MINUS_SRC_ALPHA,
                GlStateManager.SourceFactor.ONE, GlStateManager.DestFactor.ONE_MINUS_SRC_ALPHA);
        RenderSystem.enableDepthTest();
        RenderSystem.depthFunc(GL11.GL_LEQUAL);
        RenderSystem.depthMask(false);
        // Pull fragments towards the camera in depth only, so overlapping faces do not z-fight.
        // The slope term covers depth interpolation differences between merged mask quads and 1x1 block faces
        // at close range where non-reversed depth ULPs shrink quadratically.
        RenderSystem.enablePolygonOffset();
        RenderSystem.polygonOffset(-0.1f, -1.0f);
        RenderSystem.enableCull();
        // The core hands the parts over farthest first, which is the order to blend them in.
        for (OverlayRenderer.Draw<VertexBuffer> draw : draws) {
            // The uniform copies the matrix, so one instance serves every part.
            modelView.set(view).translate(draw.offsetX(), draw.offsetY(), draw.offsetZ());
            // drawWithShader takes the shader's ColorModulator from here (CompiledShaderProgram.setDefaultUniforms).
            RenderSystem.setShaderColor(draw.red(), draw.green(), draw.blue(), draw.alpha());
            VertexBuffer buffer = draw.handle();
            buffer.bind();
            buffer.drawWithShader(modelView, projection, shader);
        }
    }

    private void saveState() {
        if (saved == null) saved = GlState.capture();
    }

    /**
     * The OpenGL state this class touches, read from OpenGL itself: {@code GlStateManager} keeps its copy private.
     * It is put back through {@link RenderSystem} and {@link GlStateManager}, so their copy matches OpenGL again.
     */
    private record GlState(boolean blend, int blendSrcRgb, int blendDstRgb, int blendSrcAlpha, int blendDstAlpha,
                           boolean depthTest, int depthFunc, boolean depthMask, boolean polygonOffset,
                           float polygonOffsetFactor, float polygonOffsetUnits, boolean cull, float[] shaderColor,
                           int vertexArray, int arrayBuffer, int program) {
        static GlState capture() {
            return new GlState(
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
                    // getShaderColor returns the array RenderSystem keeps.
                    RenderSystem.getShaderColor().clone(),
                    GlStateManager._getInteger(GL30.GL_VERTEX_ARRAY_BINDING),
                    GlStateManager._getInteger(GL15.GL_ARRAY_BUFFER_BINDING),
                    GlStateManager._getInteger(GL20.GL_CURRENT_PROGRAM));
        }

        void restore() {
            if (blend) RenderSystem.enableBlend();
            else RenderSystem.disableBlend();
            RenderSystem.blendFuncSeparate(blendSrcRgb, blendDstRgb, blendSrcAlpha, blendDstAlpha);
            if (depthTest) RenderSystem.enableDepthTest();
            else RenderSystem.disableDepthTest();
            RenderSystem.depthFunc(depthFunc);
            RenderSystem.depthMask(depthMask);
            if (polygonOffset) RenderSystem.enablePolygonOffset();
            else RenderSystem.disablePolygonOffset();
            RenderSystem.polygonOffset(polygonOffsetFactor, polygonOffsetUnits);
            if (cull) RenderSystem.enableCull();
            else RenderSystem.disableCull();
            RenderSystem.setShaderColor(shaderColor[0], shaderColor[1], shaderColor[2], shaderColor[3]);
            // As VertexBuffer.bind and unbind do: the game's immediate drawing binds its own buffer again.
            BufferUploader.invalidate();
            GlStateManager._glBindVertexArray(vertexArray);
            GlStateManager._glBindBuffer(GL15.GL_ARRAY_BUFFER, arrayBuffer);
            GlStateManager._glUseProgram(program);
        }
    }

    private OverlayGpu() {
    }
}
