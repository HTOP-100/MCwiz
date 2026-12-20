package com.mcwiz.labeler.proposals;

import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class MaskMesherTest {
    private static final int NO_LIMIT = Integer.MAX_VALUE;

    @Test
    void solidBoxBecomesSixQuads() {
        MaskMesher.Mesh mesh = MaskMesher.build(3, 5, 7, (x, y, z) -> true, NO_LIMIT);

        assertEquals(6, mesh.quadCount());
        assertFalse(mesh.truncated());
        assertArrayEquals(new int[]{4, 0, 0, 3, 7}, mesh.quads()[MaskMesher.UP]);
        assertArrayEquals(new int[]{0, 0, 0, 3, 5}, mesh.quads()[MaskMesher.NORTH]);
        assertArrayEquals(new int[]{2, 0, 0, 7, 5}, mesh.quads()[MaskMesher.EAST]);
    }

    @Test
    void isolatedVoxelKeepsItsAsymmetricPosition() {
        // Non-cubic mask with one voxel at x=2, y=1, z=4: any swapped axis moves the quad.
        MaskMesher.Mesh mesh = MaskMesher.build(3, 5, 7, (x, y, z) -> x == 2 && y == 1 && z == 4, NO_LIMIT);

        assertEquals(6, mesh.quadCount());
        assertArrayEquals(new int[]{1, 2, 4, 3, 5}, mesh.quads()[MaskMesher.DOWN]);
        assertArrayEquals(new int[]{1, 2, 4, 3, 5}, mesh.quads()[MaskMesher.UP]);
        assertArrayEquals(new int[]{4, 2, 1, 3, 2}, mesh.quads()[MaskMesher.NORTH]);
        assertArrayEquals(new int[]{4, 2, 1, 3, 2}, mesh.quads()[MaskMesher.SOUTH]);
        assertArrayEquals(new int[]{2, 4, 1, 5, 2}, mesh.quads()[MaskMesher.WEST]);
        assertArrayEquals(new int[]{2, 4, 1, 5, 2}, mesh.quads()[MaskMesher.EAST]);
    }

    @Test
    void cornersSpanTheVoxelFaceOnItsOuterPlane() {
        MaskMesher.Mesh mesh = MaskMesher.build(3, 5, 7, (x, y, z) -> x == 2 && y == 1 && z == 4, NO_LIMIT);
        // Expected bounds of each face of the block at (2, 1, 4): minX, maxX, minY, maxY, minZ, maxZ.
        float[][] expected = {
                {2, 3, 1, 1, 4, 5},   // down:  y = 1
                {2, 3, 2, 2, 4, 5},   // up:    y = 2
                {2, 3, 1, 2, 4, 4},   // north: z = 4
                {2, 3, 1, 2, 5, 5},   // south: z = 5
                {2, 2, 1, 2, 4, 5},   // west:  x = 2
                {3, 3, 1, 2, 4, 5},   // east:  x = 3
        };
        float[] corners = new float[12];
        for (int direction = 0; direction < MaskMesher.DIRECTIONS; direction++) {
            int[] q = mesh.quads()[direction];
            MaskMesher.corners(direction, q[0], q[1], q[2], q[3], q[4], 0.0f, corners);
            float[] bounds = bounds(corners);
            assertArrayEquals(expected[direction], bounds, 0.0f, "direction " + direction);
            assertEquals(4, distinctCorners(corners), "direction " + direction);
        }
    }

    @Test
    void offsetPushesFacesOutwards() {
        float[] corners = new float[12];
        MaskMesher.corners(MaskMesher.UP, 1, 0, 0, 1, 1, 0.25f, corners);
        assertEquals(2.25f, corners[1]);
        MaskMesher.corners(MaskMesher.DOWN, 1, 0, 0, 1, 1, 0.25f, corners);
        assertEquals(0.75f, corners[1]);
        MaskMesher.corners(MaskMesher.EAST, 1, 0, 0, 1, 1, 0.25f, corners);
        assertEquals(2.25f, corners[0]);
        MaskMesher.corners(MaskMesher.NORTH, 1, 0, 0, 1, 1, 0.25f, corners);
        assertEquals(0.75f, corners[2]);
    }

    @Test
    void cornersRunCounterClockwiseSeenFromOutside() {
        // The pipeline culls back faces, so the winding decides which side of a face is drawn. By the right-hand
        // rule the first two edges of a counter-clockwise quad cross to the outward normal, as for the game's blocks.
        float[] corners = new float[12];
        for (int direction = 0; direction < MaskMesher.DIRECTIONS; direction++) {
            MaskMesher.corners(direction, 4, 1, 2, 3, 7, 0.0f, corners);
            float[] first = {corners[3] - corners[0], corners[4] - corners[1], corners[5] - corners[2]};
            float[] second = {corners[6] - corners[3], corners[7] - corners[4], corners[8] - corners[5]};
            float[] normal = {
                    first[1] * second[2] - first[2] * second[1],
                    first[2] * second[0] - first[0] * second[2],
                    first[0] * second[1] - first[1] * second[0],
            };
            int[] step = STEPS[direction];
            for (int axis = 0; axis < 3; axis++) {
                assertEquals(step[axis], (int) Math.signum(normal[axis]), "direction " + direction + " axis " + axis);
            }
        }
    }

    @Test
    void bakedBufferHoldsEveryQuadAsFourWhiteVertices() {
        MaskMesher.Mesh mesh = MaskMesher.build(3, 5, 7, (x, y, z) -> x == 2 && y == 1 && z == 4, NO_LIMIT);
        ByteBuffer baked = MaskMesher.bake(mesh, 0.25f);

        assertTrue(baked.isDirect());
        assertEquals(ByteOrder.nativeOrder(), baked.order());
        assertEquals(0, baked.position());
        assertEquals(6 * 4 * MaskMesher.VERTEX_BYTES, baked.remaining());

        float[] corners = new float[12];
        int vertex = 0;
        for (int direction = 0; direction < MaskMesher.DIRECTIONS; direction++) {
            int[] q = mesh.quads()[direction];
            MaskMesher.corners(direction, q[0], q[1], q[2], q[3], q[4], 0.25f, corners);
            for (int corner = 0; corner < 12; corner += 3, vertex++) {
                int at = vertex * MaskMesher.VERTEX_BYTES;
                assertEquals(corners[corner], baked.getFloat(at), "direction " + direction);
                assertEquals(corners[corner + 1], baked.getFloat(at + 4), "direction " + direction);
                assertEquals(corners[corner + 2], baked.getFloat(at + 8), "direction " + direction);
                assertEquals(0xFFFFFFFF, baked.getInt(at + 12), "direction " + direction);
            }
        }
        // The up face of the block at (2, 1, 4), pushed a quarter block out.
        assertEquals(2.25f, baked.getFloat(4 * MaskMesher.VERTEX_BYTES + 4));
    }

    @Test
    void bakingAnEmptyMeshGivesAnEmptyBuffer() {
        MaskMesher.Mesh mesh = MaskMesher.build(3, 5, 7, (x, y, z) -> false, NO_LIMIT);

        assertEquals(0, mesh.quadCount());
        assertEquals(0, MaskMesher.bake(mesh, 0.25f).remaining());
    }

    @Test
    void everyExposedFaceIsCoveredExactlyOnce() {
        int[][] shapes = {{3, 5, 7}, {1, 1, 1}, {16, 9, 12}, {7, 20, 4}, {20, 20, 20}};
        double[] densities = {0.05, 0.3, 0.6, 0.95};
        Random random = new Random(20261116L);
        for (int[] shape : shapes) {
            for (double density : densities) {
                int width = shape[0], height = shape[1], length = shape[2];
                boolean[] solid = new boolean[width * height * length];
                for (int i = 0; i < solid.length; i++) {
                    solid[i] = random.nextDouble() < density;
                }
                MaskMesher.Voxels voxels = (x, y, z) -> solid[(y * length + z) * width + x];
                MaskMesher.Mesh mesh = MaskMesher.build(width, height, length, voxels, NO_LIMIT);

                int exposedFaces = 0;
                for (int direction = 0; direction < MaskMesher.DIRECTIONS; direction++) {
                    int[] covered = new int[solid.length];
                    int[] quads = mesh.quads()[direction];
                    for (int i = 0; i < quads.length; i += MaskMesher.STRIDE) {
                        for (int v = quads[i + 2]; v < quads[i + 4]; v++) {
                            for (int u = quads[i + 1]; u < quads[i + 3]; u++) {
                                int[] xyz = voxelOf(direction, quads[i], u, v);
                                covered[(xyz[1] * length + xyz[2]) * width + xyz[0]]++;
                            }
                        }
                    }
                    int[] step = STEPS[direction];
                    for (int y = 0; y < height; y++) {
                        for (int z = 0; z < length; z++) {
                            for (int x = 0; x < width; x++) {
                                int nx = x + step[0], ny = y + step[1], nz = z + step[2];
                                boolean neighbour = nx >= 0 && nx < width && ny >= 0 && ny < height
                                        && nz >= 0 && nz < length && voxels.has(nx, ny, nz);
                                int expected = voxels.has(x, y, z) && !neighbour ? 1 : 0;
                                exposedFaces += expected;
                                assertEquals(expected, covered[(y * length + z) * width + x],
                                        "direction " + direction + " at " + x + "," + y + "," + z);
                            }
                        }
                    }
                }
                assertTrue(mesh.quadCount() <= exposedFaces);
                assertFalse(mesh.truncated());
            }
        }
    }

    @Test
    void quadLimitTruncatesAndReportsIt() {
        MaskMesher.Mesh mesh = MaskMesher.build(8, 8, 8, (x, y, z) -> (x + y + z) % 2 == 0, 10);

        assertTrue(mesh.truncated());
        assertEquals(10, mesh.quadCount());
        int stored = 0;
        for (int[] quads : mesh.quads()) {
            stored += quads.length / MaskMesher.STRIDE;
        }
        assertEquals(10, stored);
    }

    /** Offsets in the order of {@code net.minecraft.core.Direction}: down, up, north, south, west, east. */
    private static final int[][] STEPS = {
            {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}, {-1, 0, 0}, {1, 0, 0},
    };

    private static int[] voxelOf(int direction, int layer, int u, int v) {
        return switch (direction) {
            case MaskMesher.DOWN, MaskMesher.UP -> new int[]{u, layer, v};
            case MaskMesher.NORTH, MaskMesher.SOUTH -> new int[]{u, v, layer};
            default -> new int[]{layer, v, u};
        };
    }

    private static float[] bounds(float[] corners) {
        float[] out = {Float.MAX_VALUE, -Float.MAX_VALUE, Float.MAX_VALUE, -Float.MAX_VALUE,
                Float.MAX_VALUE, -Float.MAX_VALUE};
        for (int i = 0; i < 12; i += 3) {
            for (int axis = 0; axis < 3; axis++) {
                out[axis * 2] = Math.min(out[axis * 2], corners[i + axis]);
                out[axis * 2 + 1] = Math.max(out[axis * 2 + 1], corners[i + axis]);
            }
        }
        return out;
    }

    private static int distinctCorners(float[] corners) {
        int distinct = 0;
        for (int i = 0; i < 12; i += 3) {
            boolean seen = false;
            for (int j = 0; j < i; j += 3) {
                seen |= corners[i] == corners[j] && corners[i + 1] == corners[j + 1] && corners[i + 2] == corners[j + 2];
            }
            if (!seen) distinct++;
        }
        return distinct;
    }
}
