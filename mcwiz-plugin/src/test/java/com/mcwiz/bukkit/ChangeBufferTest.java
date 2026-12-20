package com.mcwiz.bukkit;

import com.mcwiz.index.IndexWriter.Dirty;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.*;

class ChangeBufferTest {
    private final ChangeBuffer edits = new ChangeBuffer();

    @Test
    void miningAndReorderedLogEntriesUseOneSlot() {
        for (int i = 0; i < 100_000; i++) edits.block(16 + i % 36, 90, 32, 100 + i / 1000, -64, 6, 8);
        edits.block(32, 151, 32, 90, -64, 6, 8);
        assertEquals(1, edits.size());
        assertEquals(List.of(new Dirty(0, 0, 12, 90, 199, 100_001)), edits.drain());
        assertEquals(0, edits.size());
    }

    @Test
    void cornersAndNegativeCoordinatesShareOneBatch() {
        edits.block(-64, 64, 0, 100, -64, 6, 8);
        List<Dirty> batch = edits.drain();
        assertEquals(4, batch.size());
        assertEquals(Set.of("-2:-1", "-2:0", "-1:-1", "-1:0"),
                batch.stream().map(d -> d.tx() + ":" + d.tz()).collect(Collectors.toSet()));
        assertTrue(batch.stream().allMatch(d -> d.windows() == 6));
        assertEquals(batch, ScanService.neighbours(batch, Map.of(), 100));
    }

    @Test
    void exactMarginAndWorldEdges() {
        edits.block(8, -64, 55, 10, -64, 6, 8);
        edits.block(8, 319, 55, 11, -64, 6, 8);
        assertEquals(List.of(new Dirty(0, 0, 33, 10, 11, 2)), edits.drain());
        edits.block(7, 0, 56, 12, -64, 6, 8);
        assertEquals(4, edits.size());
    }

    @Test
    void restoredBatchIncludesEditsMadeDuringWriteAndWholeStackWins() {
        edits.block(16, 85, 16, 10, -64, 6, 8);
        List<Dirty> writing = edits.drain();
        edits.block(16, 151, 16, 11, -64, 6, 8);
        edits.restore(writing);
        assertEquals(List.of(new Dirty(0, 0, 12, 10, 11, 2)), edits.drain());
        edits.whole(0, 0, 12);
        edits.block(16, 85, 16, 13, -64, 6, 8);
        assertEquals(List.of(new Dirty(0, 0, 0, 12, 13, 2)), edits.drain());
    }

    @Test
    void backoffSkipsFailuresAndBatchesStayLocal() {
        Dirty failing = new Dirty(0, 0, 1, 0, 0, 1);
        Dirty next = new Dirty(1, 0, 1, 0, 0, 1);
        Dirty far = new Dirty(8, 0, 1, 0, 0, 1);
        assertEquals(List.of(next), ScanService.neighbours(List.of(failing, next, far), Map.of(0L, 30L), 29));
        assertEquals(List.of(failing, next), ScanService.neighbours(List.of(failing, next, far), Map.of(0L, 30L), 30));
    }

    @Test
    void recheckBudget() {
        assertEquals(4000, InferenceBudget.restNanos(1000, 0.2));
        assertEquals(1000, InferenceBudget.restNanos(1000, 0.5));
        assertEquals(0, InferenceBudget.restNanos(1000, 1));
    }
}
