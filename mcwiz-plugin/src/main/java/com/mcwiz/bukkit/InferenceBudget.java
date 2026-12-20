package com.mcwiz.bukkit;

import com.mcwiz.scan.Inference;

/** Duty cycle of the actual inference calls. Waiting for chunks and idle time pay down the rest. */
final class InferenceBudget implements Inference {
    private final Inference delegate;
    private final double normalShare;
    private final double recheckShare;
    private boolean recheck;
    private long readyAt;

    InferenceBudget(Inference delegate, double share, double recheckShare) {
        this.delegate = delegate;
        this.normalShare = share;
        this.recheckShare = Math.min(share, recheckShare);
        readyAt = System.nanoTime();
    }

    void rechecking(boolean enabled) {
        recheck = enabled;
    }

    long remainingNanos() {
        return Math.max(0, readyAt - System.nanoTime());
    }

    static long restNanos(long elapsed, double share) {
        return (long) (elapsed * (1.0 / share - 1.0));
    }

    private void charge(long start) {
        long end = System.nanoTime();
        readyAt = end + restNanos(end - start, recheck ? recheckShare : normalShare);
    }

    @Override
    public float[] bev(float[] features, int count, int channels) throws Exception {
        long start = System.nanoTime();
        try {
            return delegate.bev(features, count, channels);
        } finally {
            charge(start);
        }
    }

    @Override
    public byte[] voxel(long[] kinds, int side, float worldY) throws Exception {
        long start = System.nanoTime();
        try {
            return delegate.voxel(kinds, side, worldY);
        } finally {
            charge(start);
        }
    }

    @Override
    public void close() {
        delegate.close();
    }
}
