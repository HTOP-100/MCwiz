package com.mcwiz.overlay;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.Iterator;
import java.util.LinkedHashSet;
import java.util.List;

/**
 * The masks one viewer asked for, on their way: waiting to be read, being read, and read and waiting to be sent.
 *
 * <p>The server thread sends at most a few parts per tick from {@link #take} and hands the next batch of keys to
 * the thread that reads the index ({@link #nextBatch}); one batch is read at a time, and no more is read ahead
 * than one tick's worth on top of what is ready. A key asked for again while it still waits is kept once; keys
 * beyond the capacity are dropped, and the viewer asks for them again later. The class is not thread-safe: it
 * belongs to the server thread.
 *
 * @param <T> what a part is once read, for the overlay the messages that carry its mask
 */
public final class PartQueue<T> {
    /** A viewer keeps at most 128 requests open; this is several times that. */
    public static final int DEFAULT_CAPACITY = 1024;

    private final int capacity;
    private final LinkedHashSet<OverlayProtocol.PartKey> waiting = new LinkedHashSet<>();
    private final Deque<T> ready = new ArrayDeque<>();
    private boolean reading;

    public PartQueue(int capacity) {
        this.capacity = Math.max(capacity, 1);
    }

    /** Adds the keys of a request; returns how many were taken (not already waiting, and room for them). */
    public int offer(List<OverlayProtocol.PartKey> keys) {
        int taken = 0;
        for (OverlayProtocol.PartKey key : keys) {
            if (waiting.size() >= capacity) {
                break;
            }
            if (waiting.add(key)) {
                taken++;
            }
        }
        return taken;
    }

    /**
     * The next keys to read, at most {@code max}, or an empty list when a batch is being read, when a tick's worth
     * is ready already, or when nothing waits. A non-empty answer must be followed by {@link #delivered} or
     * {@link #lost}.
     */
    public List<OverlayProtocol.PartKey> nextBatch(int max) {
        if (reading || waiting.isEmpty() || ready.size() >= max) {
            return List.of();
        }
        List<OverlayProtocol.PartKey> batch = new ArrayList<>(Math.min(max, waiting.size()));
        for (Iterator<OverlayProtocol.PartKey> keys = waiting.iterator(); keys.hasNext() && batch.size() < max; ) {
            batch.add(keys.next());
            keys.remove();
        }
        reading = true;
        return batch;
    }

    /** The batch handed out last has been read; its parts are ready to send, in order. */
    public void delivered(List<T> parts) {
        reading = false;
        ready.addAll(parts);
    }

    /** The batch handed out last will not come back. */
    public void lost() {
        reading = false;
    }

    /** Up to {@code max} parts that are ready, the oldest first. */
    public List<T> take(int max) {
        List<T> parts = new ArrayList<>(Math.min(Math.max(max, 0), ready.size()));
        while (parts.size() < max && !ready.isEmpty()) {
            parts.add(ready.poll());
        }
        return parts;
    }

    public int waitingCount() {
        return waiting.size();
    }

    public int readyCount() {
        return ready.size();
    }

    public boolean isReading() {
        return reading;
    }

    public boolean isIdle() {
        return !reading && waiting.isEmpty() && ready.isEmpty();
    }
}
