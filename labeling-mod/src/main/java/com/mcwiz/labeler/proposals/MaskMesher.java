package com.mcwiz.labeler.proposals;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

/**
 * Turns a voxel mask into merged surface quads.
 *
 * <p>Every exposed voxel face ends up in exactly one quad. Faces that share a direction and a layer are merged
 * greedily into rectangles, so a flat wall costs a few quads instead of one per block. The class has no Minecraft
 * dependencies, so it can be tested on its own.
 *
 * <p>A quad is stored as {@link #STRIDE} ints: {@code layer, u0, v0, u1, v1}, with {@code u1} and {@code v1}
 * exclusive. {@code layer} is the voxel coordinate along the face normal. The in-plane axes are:
 * <ul>
 *   <li>down and up: {@code u = x}, {@code v = z};</li>
 *   <li>north and south: {@code u = x}, {@code v = y};</li>
 *   <li>west and east: {@code u = z}, {@code v = y}.</li>
 * </ul>
 */
public final class MaskMesher {
    /** Same order as {@code net.minecraft.core.Direction}: down, up, north, south, west, east. */
    public static final int DOWN = 0;
    public static final int UP = 1;
    public static final int NORTH = 2;
    public static final int SOUTH = 3;
    public static final int WEST = 4;
    public static final int EAST = 5;
    public static final int DIRECTIONS = 6;
    public static final int STRIDE = 5;
    /** Size of one baked vertex: three floats and four colour bytes. */
    public static final int VERTEX_BYTES = 16;

    private static final int WHITE = 0xFFFFFFFF;
    private static final int AXIS_Y = 0;
    private static final int AXIS_Z = 1;
    private static final int AXIS_X = 2;

    @FunctionalInterface
    public interface Voxels {
        /** Local mask coordinates, each inside the mask bounds. */
        boolean has(int x, int y, int z);
    }

    /** Quads grouped by direction. {@code truncated} means the quad limit cut the mesh short. */
    public record Mesh(int[][] quads, int quadCount, boolean truncated) {
    }

    public static Mesh build(int width, int height, int length, Voxels voxels, int maxQuads) {
        boolean[] solid = new boolean[width * height * length];
        for (int y = 0; y < height; y++) {
            for (int z = 0; z < length; z++) {
                int row = (y * length + z) * width;
                for (int x = 0; x < width; x++) {
                    solid[row + x] = voxels.has(x, y, z);
                }
            }
        }

        int[][] quads = new int[DIRECTIONS][];
        int total = 0;
        boolean truncated = false;
        for (int direction = 0; direction < DIRECTIONS; direction++) {
            if (truncated) {
                quads[direction] = new int[0];
                continue;
            }
            int axis = direction >> 1;
            int step = (direction & 1) == 0 ? -1 : 1;
            int layers = axis == AXIS_Y ? height : axis == AXIS_Z ? length : width;
            int uSize = axis == AXIS_X ? length : width;
            int vSize = axis == AXIS_Y ? length : height;
            boolean[] exposed = new boolean[uSize * vSize];
            IntBuffer out = new IntBuffer();

            for (int layer = 0; layer < layers && !truncated; layer++) {
                int neighbour = layer + step;
                boolean neighbourInside = neighbour >= 0 && neighbour < layers;
                boolean any = false;
                for (int v = 0; v < vSize; v++) {
                    for (int u = 0; u < uSize; u++) {
                        boolean face = solid[index(axis, layer, u, v, width, length)]
                                && !(neighbourInside && solid[index(axis, neighbour, u, v, width, length)]);
                        exposed[v * uSize + u] = face;
                        any |= face;
                    }
                }
                if (!any) continue;

                for (int v = 0; v < vSize && !truncated; v++) {
                    for (int u = 0; u < uSize; u++) {
                        if (!exposed[v * uSize + u]) continue;
                        int u1 = u + 1;
                        while (u1 < uSize && exposed[v * uSize + u1]) u1++;
                        int v1 = v + 1;
                        while (v1 < vSize && rowExposed(exposed, v1 * uSize, u, u1)) v1++;
                        for (int row = v; row < v1; row++) {
                            Arrays.fill(exposed, row * uSize + u, row * uSize + u1, false);
                        }
                        if (total >= maxQuads) {
                            truncated = true;
                            break;
                        }
                        out.add(layer, u, v, u1, v1);
                        total++;
                        u = u1 - 1;
                    }
                }
            }
            quads[direction] = out.toArray();
        }
        return new Mesh(quads, total, truncated);
    }

    /**
     * Writes the four corners of a quad into {@code out} as x, y, z triples in local mask coordinates.
     * The face is pushed {@code offset} blocks outwards along its normal.
     *
     * <p>The corners run counter-clockwise when the face is seen from outside, the order of the game's own block
     * faces, so a pipeline that culls back faces keeps exactly the faces turned towards the camera.
     */
    public static void corners(int direction, int layer, int u0, int v0, int u1, int v1, float offset, float[] out) {
        boolean positive = (direction & 1) == 1;
        float plane = positive ? layer + 1 + offset : layer - offset;
        switch (direction) {
            case DOWN -> set(out, u0, plane, v0, u1, plane, v0, u1, plane, v1, u0, plane, v1);
            case UP -> set(out, u0, plane, v0, u0, plane, v1, u1, plane, v1, u1, plane, v0);
            case NORTH -> set(out, u0, v0, plane, u0, v1, plane, u1, v1, plane, u1, v0, plane);
            case SOUTH -> set(out, u0, v0, plane, u1, v0, plane, u1, v1, plane, u0, v1, plane);
            case WEST -> set(out, plane, v0, u0, plane, v0, u1, plane, v1, u1, plane, v1, u0);
            case EAST -> set(out, plane, v0, u0, plane, v1, u0, plane, v1, u1, plane, v0, u1);
            default -> throw new IllegalArgumentException("Unknown direction " + direction);
        }
    }

    /**
     * Lays the whole mesh out as vertices ready for a vertex buffer: four per quad, each {@link #VERTEX_BYTES}
     * bytes, three position floats in local mask coordinates followed by an opaque white colour. That is the
     * game's position-colour vertex format; the colour of the mask is applied when drawing. The buffer is direct
     * and in native byte order.
     */
    public static ByteBuffer bake(Mesh mesh, float offset) {
        ByteBuffer out = ByteBuffer.allocateDirect(mesh.quadCount() * 4 * VERTEX_BYTES).order(ByteOrder.nativeOrder());
        float[] corners = new float[12];
        for (int direction = 0; direction < DIRECTIONS; direction++) {
            int[] quads = mesh.quads()[direction];
            for (int i = 0; i < quads.length; i += STRIDE) {
                corners(direction, quads[i], quads[i + 1], quads[i + 2], quads[i + 3], quads[i + 4], offset, corners);
                for (int corner = 0; corner < 12; corner += 3) {
                    out.putFloat(corners[corner]).putFloat(corners[corner + 1]).putFloat(corners[corner + 2]);
                    out.putInt(WHITE);
                }
            }
        }
        out.flip();
        return out;
    }

    private static int index(int axis, int layer, int u, int v, int width, int length) {
        return switch (axis) {
            case AXIS_Y -> (layer * length + v) * width + u;
            case AXIS_Z -> (v * length + layer) * width + u;
            default -> (v * length + u) * width + layer;
        };
    }

    private static boolean rowExposed(boolean[] exposed, int rowStart, int u0, int u1) {
        for (int u = u0; u < u1; u++) {
            if (!exposed[rowStart + u]) return false;
        }
        return true;
    }

    private static void set(float[] out, float... values) {
        System.arraycopy(values, 0, out, 0, 12);
    }

    private static final class IntBuffer {
        private int[] data = new int[STRIDE * 64];
        private int size;

        void add(int layer, int u0, int v0, int u1, int v1) {
            if (size + STRIDE > data.length) {
                data = Arrays.copyOf(data, data.length * 2);
            }
            data[size++] = layer;
            data[size++] = u0;
            data[size++] = v0;
            data[size++] = u1;
            data[size++] = v1;
        }

        int[] toArray() {
            return Arrays.copyOf(data, size);
        }
    }

    private MaskMesher() {
    }
}
