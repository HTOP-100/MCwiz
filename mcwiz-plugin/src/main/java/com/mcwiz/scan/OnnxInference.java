package com.mcwiz.scan;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.nio.file.Path;
import java.util.Map;

/** The two models, run by ONNX Runtime on the processor. */
public final class OnnxInference implements Inference {
    private final OrtEnvironment environment;
    private final OrtSession bev;
    private final OrtSession voxel;

    /** @param threads processor threads a model may use at once */
    public OnnxInference(Path bevModel, Path voxelModel, int threads) throws OrtException {
        environment = OrtEnvironment.getEnvironment();
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(Math.max(threads, 1));
            options.setInterOpNumThreads(1);
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            bev = environment.createSession(bevModel.toString(), options);
            voxel = environment.createSession(voxelModel.toString(), options);
        }
    }

    @Override
    public float[] bev(float[] features, int count, int channels) throws OrtException {
        long[] shape = {count, channels, 64, 64};
        try (OnnxTensor input = OnnxTensor.createTensor(environment, FloatBuffer.wrap(features, 0, count * channels * 4096), shape);
             OrtSession.Result result = bev.run(Map.of("features", input))) {
            FloatBuffer out = ((OnnxTensor) result.get(0)).getFloatBuffer();
            float[] probabilities = new float[count * 4096];
            out.get(probabilities);
            return probabilities;
        }
    }

    @Override
    public byte[] voxel(long[] kinds, int side, float worldY) throws OrtException {
        long[] shape = {1, side, side, side};
        try (OnnxTensor input = OnnxTensor.createTensor(environment, LongBuffer.wrap(kinds, 0, side * side * side), shape);
             OnnxTensor height = OnnxTensor.createTensor(environment, FloatBuffer.wrap(new float[]{worldY}), new long[]{1});
             OrtSession.Result result = voxel.run(Map.of("kinds", input, "world_y", height))) {
            ByteBuffer out = ((OnnxTensor) result.get(0)).getByteBuffer();
            byte[] player = new byte[out.remaining()];
            out.get(player);
            return player;
        }
    }

    @Override
    public void close() {
        try {
            bev.close();
            voxel.close();
        } catch (OrtException e) {
            throw new IllegalStateException(e);
        }
    }
}
