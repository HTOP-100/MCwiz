package com.mcwiz.scan;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.HashSet;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class RescanTest {
    @Test
    void liveRecheckDecodesOnlyOverlappingSectionsOnce() throws Exception {
        Set<Integer> decoded = new HashSet<>();
        ChunkBlocks lazy = ChunkBlocks.lazy(-4, 24, section -> {
            assertTrue(decoded.add(section));
            char[] blocks = new char[4096];
            java.util.Arrays.fill(blocks, (char) (section + 1));
            if (section == 8) blocks[0] = 77;
            return blocks;
        });
        BlockSource source = (x, z) -> x == 0 && z == 0 ? lazy : null;
        int[] out = new int[80 * 80 * 80];
        Volumes.cut(source, 0, 64, 0, 64, 64, 64, out, 0, -64, 320, false, 0, 0);
        assertEquals(Set.of(8, 9, 10, 11), decoded);
        assertEquals(77, out[0]);
        assertEquals(9, out[1]);
        Volumes.cut(source, -8, 56, -8, 80, 80, 80, out, 0, -64, 320, true, 0, 0);
        assertEquals(Set.of(7, 8, 9, 10, 11, 12), decoded);
        assertEquals(77, out[(8 * 80 + 8) * 80 + 8]);
        assertEquals(8, lazy.uniform(7));
    }

    @Test
    void snapshotRequestsAreUniqueAcrossCutsAndExpireOnNextBatch(@TempDir Path temp) throws Exception {
        RegionSource source = new RegionSource(new RegionFiles(temp), null, -64, 320, 100, false);
        Set<String> requested = new HashSet<>();
        source.live(new RegionSource.Live() {
            public void prefetch(int x, int z) {
                assertTrue(requested.add(x + ":" + z), "duplicate snapshot " + x + ":" + z);
            }

            public ChunkBlocks chunk(int x, int z) {
                assertTrue(requested.contains(x + ":" + z));
                return ChunkBlocks.empty(-4, 24);
            }
        });
        int[] out = new int[80 * 80 * 80];
        Volumes.cut(source, -64, 64, 0, 64, 64, 64, out, 0, -64, 320, false, 0, 0);
        assertEquals(16, requested.size());
        Volumes.cut(source, -72, 56, -8, 80, 80, 80, out, 0, -64, 320, true, -1, 0);
        assertEquals(36, requested.size());
        Volumes.cut(source, -8, 56, -8, 80, 80, 80, out, 0, -64, 320, true, 0, 0);
        assertEquals(60, requested.size());
        requested.clear();
        source.clear();
        Volumes.cut(source, -64, 64, 0, 64, 64, 64, out, 0, -64, 320, false, 0, 0);
        assertEquals(16, requested.size());
    }

    @Test
    void voxelCacheCoversHeightMarginAndEvictsOldResults() throws Exception {
        CachedInference model = new CachedInference(new Inference() {
            int calls;
            public float[] bev(float[] f, int n, int c) { throw new AssertionError(); }
            public byte[] voxel(long[] kinds, int side, float y) {
                byte[] result = new byte[64 * 64 * 64];
                result[++calls] = 1;
                return result;
            }
            public void close() { }
        }, 2);
        long[] kinds = new long[80 * 80 * 80];
        byte[] first = model.voxel(kinds, 80, 56);
        assertArrayEquals(first, model.voxel(kinds.clone(), 80, 56));
        first[1] = 0;
        assertEquals(1, model.voxel(kinds, 80, 56)[1]);
        kinds[kinds.length - 1] = 1;
        assertEquals(1, model.voxel(kinds, 80, 56)[2]);
        assertEquals(1, model.voxel(kinds, 80, 120)[3]);
        kinds[kinds.length - 1] = 0;
        assertEquals(1, model.voxel(kinds, 80, 56)[4]);
        assertEquals(4, model.runs());
        assertEquals(2, model.hits());
    }
}
