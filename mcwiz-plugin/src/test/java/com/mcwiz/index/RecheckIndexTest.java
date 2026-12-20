package com.mcwiz.index;

import com.mcwiz.index.IndexWriter.Dirty;
import com.mcwiz.scan.Bundle;
import com.mcwiz.scan.TileResult;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.BitSet;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class RecheckIndexTest {
    @TempDir Path temp;
    private IndexStore store;
    private IndexWriter writer;
    private int world;

    @BeforeEach
    void open() throws Exception {
        Files.writeString(temp.resolve("bundle.json"), """
                {"format":"mcwiz_bundle_v1","name":"test","y_min":-64,"y_max":320,"tables":"t",
                 "bev":{"source":"b","model":"b","tile":64,"window_height":64,"channels":91,"windows":6,
                  "threshold":0.2,"min_area":4,"overlap":true,"overlap_gate":0.1,"smooth_size":15,
                  "world_min_y":-64,"world_max_y":320},
                 "voxel":{"source":"v","model":"v","core":64,"margin":8,"vocab":["air","stone","glass"],
                  "air_index":0,"other_index":1,"outside_index":1,"rare_kinds":[],
                  "spillover_rounds":1,"min_object_voxels":4}}
                """);
        store = IndexStore.open(temp.resolve("index.db"));
        world = store.worldIdOrCreate("world", null, -64, 320);
        writer = new IndexWriter(store, Bundle.load(temp));
    }

    @AfterEach
    void close() throws Exception {
        if (store != null) store.close();
    }

    private List<Dirty> due(long now) throws Exception {
        return writer.dirty(world, now - 60, now - 300, 8, now - 900, 16);
    }

    @Test
    void isolatedEditSurvivesRestartAndMergesWithLaterWork() throws Exception {
        Dirty first = new Dirty(0, -1, 4, 100, 100, 1);
        writer.markDirty(world, List.of(first));
        store.close();
        open();
        assertTrue(due(399).isEmpty());
        assertEquals(List.of(first), due(400));
        writer.markDirty(world, List.of(new Dirty(0, -1, 8, 350, 360, 7)));
        assertTrue(due(419).isEmpty());
        assertEquals(List.of(new Dirty(0, -1, 12, 100, 360, 8)), due(420));
        writer.markDirty(world, List.of(new Dirty(0, -1, 4, 999, 999, 1)));
        assertTrue(due(999).isEmpty());
        assertEquals(1, due(1000).size());
    }

    @Test
    void rollbackAndSameSecondEditDuringScan() throws Exception {
        writer.markDirty(world, List.of(new Dirty(1, 2, 4, 50, 50, 1), new Dirty(1, 2, 0, 60, 60, 1)));
        assertEquals(0, due(120).get(0).windows());
        writer.writeTiles(world, List.of(), List.of(new int[]{1, 2}), 120);
        writer.markDirty(world, List.of(new Dirty(1, 2, 8, 119, 119, 1)));
        assertEquals(0, writer.dirtyCount(world));
        writer.markDirty(world, List.of(new Dirty(1, 2, 4, 120, 120, 1)));
        assertEquals(1, writer.dirtyCount(world));
        writer.writeTiles(world, List.of(), List.of(new int[]{1, 2}), 120);
        assertEquals(0, writer.dirtyCount(world));
    }

    @Test
    void unchangedContentSkipsRegroupButChangesAndRemovalStillPropagate() throws Exception {
        TileResult tile = new TileResult(0, 2, 0);
        tile.judged = true;
        tile.player = new BitSet();
        tile.player.set(1, 5);
        tile.marked = new BitSet();
        tile.marked.set(1, 5);
        tile.kinds = new int[]{1, 1, 1, 1};
        List<int[]> stack = List.of(new int[]{0, 0});
        assertEquals(1, writer.writeTiles(world, List.of(tile), stack, 10).created());
        writer.markDirty(world, List.of(new Dirty(0, 0, 4, 11, 11, 1)));
        assertEquals(0, writer.writeTiles(world, List.of(tile), stack, 12).tiles());
        assertEquals(0, writer.dirtyCount(world));
        assertEquals(12, store.scannedAt(world, 0, 0));
        tile.kinds[0] = 2;
        assertTrue(writer.writeTiles(world, List.of(tile), stack, 13).tiles() > 0);
        tile.marked = null;
        assertEquals(1, writer.writeTiles(world, List.of(tile), stack, 14).removed());
        tile.rare = new BitSet();
        tile.rare.set(1);
        assertEquals(1, writer.writeTiles(world, List.of(tile), stack, 15).created());
        TileResult empty = new TileResult(0, 2, 0);
        assertEquals(1, writer.writeTiles(world, List.of(empty), stack, 16).removed());
        assertEquals(0, writer.writeTiles(world, List.of(empty), stack, 17).tiles());
    }
}
