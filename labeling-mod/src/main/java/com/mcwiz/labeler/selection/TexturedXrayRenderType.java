package com.mcwiz.labeler.selection;

import com.mojang.blaze3d.pipeline.BlendFunction;
import com.mojang.blaze3d.pipeline.RenderPipeline;
import com.mojang.blaze3d.platform.DepthTestFunction;
import com.mojang.blaze3d.shaders.UniformType;
import com.mojang.blaze3d.vertex.DefaultVertexFormat;
import com.mojang.blaze3d.vertex.VertexConsumer;
import com.mojang.blaze3d.vertex.VertexFormat;
import net.minecraft.client.renderer.MultiBufferSource;
import net.minecraft.client.renderer.RenderStateShard;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.resources.ResourceLocation;

public final class TexturedXrayRenderType {

    private static final RenderPipeline PIPELINE = RenderPipeline.builder()
            .withLocation(ResourceLocation.fromNamespaceAndPath("mcwiz_labeler", "pipeline/textured_xray"))
            .withVertexShader("core/terrain")
            .withFragmentShader("core/terrain")
            .withSampler("Sampler0")
            .withSampler("Sampler2")
            .withUniform("DynamicTransforms", UniformType.UNIFORM_BUFFER)
            .withUniform("Projection", UniformType.UNIFORM_BUFFER)
            .withUniform("Fog", UniformType.UNIFORM_BUFFER)
            .withVertexFormat(DefaultVertexFormat.BLOCK, VertexFormat.Mode.QUADS)
            .withDepthTestFunction(DepthTestFunction.NO_DEPTH_TEST)
            .withBlend(BlendFunction.TRANSLUCENT)
            .withDepthWrite(false)
            .build();

    private static final RenderPipeline INSIDE_EDGE_PIPELINE = RenderPipeline.builder()
            .withLocation(ResourceLocation.fromNamespaceAndPath("mcwiz_labeler", "pipeline/textured_xray_inside_edge"))
            .withVertexShader("core/terrain")
            .withFragmentShader("core/terrain")
            .withSampler("Sampler0")
            .withSampler("Sampler2")
            .withUniform("DynamicTransforms", UniformType.UNIFORM_BUFFER)
            .withUniform("Projection", UniformType.UNIFORM_BUFFER)
            .withUniform("Fog", UniformType.UNIFORM_BUFFER)
            .withVertexFormat(DefaultVertexFormat.BLOCK, VertexFormat.Mode.QUADS)
            .withDepthTestFunction(DepthTestFunction.NO_DEPTH_TEST)
            .withBlend(BlendFunction.TRANSLUCENT)
            .withDepthWrite(false)
            .withCull(false)
            .build();

    static final RenderType RENDER_TYPE = RenderType.create(
            "mcwiz_labeler_textured_xray",
            RenderType.TRANSIENT_BUFFER_SIZE,
            PIPELINE,
            RenderType.CompositeState.builder()
                    .setTextureState(RenderStateShard.BLOCK_SHEET_MIPPED)
                    .setLightmapState(RenderStateShard.LIGHTMAP)
                    .setOverlayState(RenderStateShard.NO_OVERLAY)
                    .createCompositeState(false)
    );

    static final RenderType INSIDE_EDGE_RENDER_TYPE = RenderType.create(
            "mcwiz_labeler_textured_xray_inside_edge",
            RenderType.TRANSIENT_BUFFER_SIZE,
            INSIDE_EDGE_PIPELINE,
            RenderType.CompositeState.builder()
                    .setTextureState(RenderStateShard.BLOCK_SHEET_MIPPED)
                    .setLightmapState(RenderStateShard.LIGHTMAP)
                    .setOverlayState(RenderStateShard.NO_OVERLAY)
                    .createCompositeState(false)
    );

    static VertexConsumer getBuffer(MultiBufferSource bufferSource) {
        return bufferSource.getBuffer(RENDER_TYPE);
    }

    static VertexConsumer getInsideEdgeBuffer(MultiBufferSource bufferSource) {
        return bufferSource.getBuffer(INSIDE_EDGE_RENDER_TYPE);
    }

    private TexturedXrayRenderType() {}
}
