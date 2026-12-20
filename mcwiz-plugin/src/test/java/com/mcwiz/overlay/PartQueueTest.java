package com.mcwiz.overlay;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PartQueueTest {
    private static OverlayProtocol.PartKey key(int i) {
        return new OverlayProtocol.PartKey(i, i, 0, -i, 100);
    }

    private static List<OverlayProtocol.PartKey> keys(int from, int to) {
        List<OverlayProtocol.PartKey> keys = new ArrayList<>();
        for (int i = from; i < to; i++) {
            keys.add(key(i));
        }
        return keys;
    }

    @Test
    void aKeyAskedForTwiceWaitsOnceAndTheCapacityHolds() {
        PartQueue<String> queue = new PartQueue<>(5);

        assertEquals(3, queue.offer(keys(0, 3)));
        assertEquals(2, queue.offer(keys(1, 5)));    // 1 and 2 wait already, 3 and 4 are new
        assertEquals(0, queue.offer(keys(5, 9)));    // full
        assertEquals(5, queue.waitingCount());
    }

    @Test
    void oneBatchIsReadAtATimeAndNoMoreThanATicksWorthAhead() {
        PartQueue<String> queue = new PartQueue<>(PartQueue.DEFAULT_CAPACITY);
        queue.offer(keys(0, 40));

        List<OverlayProtocol.PartKey> first = queue.nextBatch(16);
        assertEquals(keys(0, 16), first);
        assertTrue(queue.isReading());
        assertTrue(queue.nextBatch(16).isEmpty(), "a second batch while the first is read");

        List<String> read = new ArrayList<>();
        for (OverlayProtocol.PartKey key : first) {
            read.add("part " + key.objectId());
        }
        queue.delivered(read);
        assertTrue(queue.nextBatch(16).isEmpty(), "a tick's worth is ready already");

        assertEquals(read.subList(0, 16), queue.take(16));
        assertEquals(keys(16, 32), queue.nextBatch(16));
        queue.lost();
        assertFalse(queue.isReading());
        assertEquals(keys(32, 40), queue.nextBatch(16));
        queue.delivered(List.of("a", "b"));
        assertEquals(List.of("a"), queue.take(1));
        assertEquals(List.of("b"), queue.take(5));
        assertTrue(queue.isIdle());
    }

    @Test
    void nothingIsHandedOutWhenNothingWaits() {
        PartQueue<String> queue = new PartQueue<>(10);

        assertTrue(queue.nextBatch(16).isEmpty());
        assertFalse(queue.isReading());
        assertTrue(queue.take(16).isEmpty());
    }
}
