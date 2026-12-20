package com.mcwiz.scan;

/** The two models. Kept behind an interface so that only one class needs ONNX Runtime to load. */
public interface Inference extends AutoCloseable {
    /**
     * First stage.
     *
     * @param features {@code count} tiles of {@code channels x 64 x 64} values, X before Z
     * @return {@code count x 64 x 64} probabilities that a column is built on
     */
    float[] bev(float[] features, int count, int channels) throws Exception;

    /**
     * Second stage.
     *
     * @param kinds  block kinds of one tile with its margin, {@code side^3} in X, Y, Z
     * @param worldY height of the lowest layer of {@code kinds}
     * @return 64^3 bytes in X, Y, Z: 1 where the model calls the block of the core a player's
     */
    byte[] voxel(long[] kinds, int side, float worldY) throws Exception;

    @Override
    void close();
}
