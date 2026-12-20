package com.mcwiz.bukkit;

import com.mcwiz.index.IndexWriter.Dirty;
import com.mcwiz.scan.Detector;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;

/**
 * One entry per affected X/Z stack, independent of the number of blocks edited.
 * The event thread and the block log only merge numbers. The scanner owns the
 * removed entries and merges them back on a failed SQLite transaction.
 */
final class ChangeBuffer {
    private static final int TILE = Detector.TILE;
    private final ConcurrentHashMap<Long, Change> pending = new ConcurrentHashMap<>();

    private static final class Change {
        long windows, first = Long.MAX_VALUE, last = Long.MIN_VALUE;
        int count;
    }

    void block(int x, int y, int z, long at, int yMin, int windows, int margin) {
        int bottom = Math.max(0, Math.floorDiv(y - yMin - margin, TILE));
        int top = Math.min(windows - 1, Math.floorDiv(y - yMin + margin, TILE));
        if (top < bottom) return;
        long mask = (-1L << bottom) & (-1L >>> (63 - top));
        for (int tx = Math.floorDiv(x - margin, TILE); tx <= Math.floorDiv(x + margin, TILE); tx++) {
            for (int tz = Math.floorDiv(z - margin, TILE); tz <= Math.floorDiv(z + margin, TILE); tz++) {
                merge(tx, tz, mask, at, at, 1);
            }
        }
    }

    void whole(int tx, int tz, long at) {
        merge(tx, tz, 0, at, at, 1);
    }

    private void merge(int tx, int tz, long windows, long first, long last, int count) {
        pending.compute(((long) tx << 32) | (tz & 0xFFFFFFFFL), (key, c) -> {
            if (c == null) {
                c = new Change();
                c.windows = windows;
            } else {
                // Zero is the persisted "all windows" sentinel.
                c.windows = c.windows == 0 || windows == 0 ? 0 : c.windows | windows;
            }
            c.first = Math.min(first, c.first);
            c.last = Math.max(last, c.last);
            c.count = (int) Math.min(Integer.MAX_VALUE, (long) c.count + count);
            return c;
        });
    }

    int size() {
        return pending.size();
    }

    List<Dirty> drain() {
        List<Dirty> out = new ArrayList<>();
        for (long key : pending.keySet()) {
            Change c = pending.remove(key);
            if (c != null) out.add(new Dirty((int) (key >> 32), (int) key, c.windows, c.first, c.last, c.count));
        }
        return out;
    }

    void restore(List<Dirty> batch) {
        for (Dirty d : batch) merge(d.tx(), d.tz(), d.windows(), d.firstAt(), d.lastAt(), d.changes());
    }
}
