package com.mcwiz.scan;

import java.nio.ByteBuffer;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.BitSet;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Scanner-thread cache for the expensive 3D stage. A temporary scaffold, a
 * reverted edit or a second spillover visit can leave exactly the same input.
 * The key includes the whole margin and absolute height. Cache the raw verdict
 * so that air filtering, material lookup and grouping always run on fresh data.
 * A new model session always starts with an empty cache.
 */
public final class CachedInference implements Inference {
    private final Inference models;
    private final MessageDigest digest;
    private final ByteBuffer scratch = ByteBuffer.allocate(8192);
    private final Map<ByteBuffer, BitSet> cache;
    private volatile long hits;
    private volatile long runs;

    public CachedInference(Inference models, int capacity) {
        this.models = models;
        try {
            digest = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
        cache = new LinkedHashMap<>(16, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<ByteBuffer, BitSet> eldest) {
                return size() > capacity;
            }
        };
    }

    @Override
    public float[] bev(float[] features, int count, int channels) throws Exception {
        return models.bev(features, count, channels);
    }

    @Override
    public byte[] voxel(long[] kinds, int side, float worldY) throws Exception {
        scratch.clear().putInt(side).putFloat(worldY);
        for (long kind : kinds) {
            if (!scratch.hasRemaining()) {
                digest.update(scratch.array());
                scratch.clear();
            }
            scratch.putLong(kind);
        }
        digest.update(scratch.array(), 0, scratch.position());
        ByteBuffer key = ByteBuffer.wrap(digest.digest());
        BitSet bits = cache.get(key);
        if (bits != null) {
            hits++;
            byte[] result = new byte[Detector.TILE * Detector.TILE * Detector.TILE];
            for (int i = bits.nextSetBit(0); i >= 0; i = bits.nextSetBit(i + 1)) result[i] = 1;
            return result;
        }
        byte[] answer = models.voxel(kinds, side, worldY);
        runs++;
        bits = new BitSet();
        for (int i = 0; i < answer.length; i++) if (answer[i] != 0) bits.set(i);
        cache.put(key, bits);
        return answer;
    }

    public long hits() { return hits; }
    public long runs() { return runs; }

    @Override
    public void close() {
        cache.clear();
        models.close();
    }
}
