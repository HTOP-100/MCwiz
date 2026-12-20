package com.mcwiz.scan;

/**
 * What the first stage reads of a 64 x 64 x 64 tile: per column, 16 numbers about its shape and
 * the groups of its blocks, and a count per material and shape.
 *
 * <p>This repeats {@code BEVFeatureExtractor} of the Python package (feature version 3), number
 * for number; {@code BevFeaturesTest} holds the two together on tiles of a real region.
 */
final class BevFeatures {
    static final int TILE = 64;
    static final int COLUMNS = TILE * TILE;
    private static final int BASE = 6;

    private final int groups;
    private final int planes;
    private final int channels;
    private final int smooth;
    private final int worldMinY;
    private final int worldSpan;
    private final float[] countValue = new float[256];

    private final int[] top = new int[COLUMNS];
    private final float[] localTop = new float[COLUMNS];
    private final float[] pass = new float[COLUMNS];
    private final int[] groupCount;
    private final int[] planeCount;

    BevFeatures(Bundle bundle, BlockTable table) {
        groups = table.groups();
        planes = table.planes();
        channels = BASE + groups + planes;
        if (channels != bundle.channels) {
            throw new IllegalArgumentException("The block tables give " + channels + " channels, the model reads "
                    + bundle.channels);
        }
        smooth = bundle.smoothSize;
        worldMinY = bundle.worldMinY;
        worldSpan = Math.max(bundle.worldMaxY - bundle.worldMinY, 1);
        for (int count = 0; count < 256; count++) {
            countValue[count] = (float) (Math.log1p(count) / Math.log1p(TILE));
        }
        groupCount = new int[groups];
        planeCount = new int[planes];
    }

    int channels() {
        return channels;
    }

    /** What {@link #extract} found out about a tile on the way. */
    static final class Seen {
        /** Whether the tile holds a block at all; a tile of air has no features worth a model's time. */
        boolean anyBlock;
        /** Whether the tile holds a block no world generates. */
        boolean anyRare;
        /** Per column, {@code x * 64 + z}: whether it holds a block. */
        final boolean[] column = new boolean[COLUMNS];
    }

    /**
     * Writes the features of a tile into {@code out} from {@code offset} on, as
     * {@code channels x 64 x 64} with X before Z.
     *
     * @param ids     the blocks of the tile, {@code (x * 64 + y) * 64 + z}
     * @param yOffset height of the tile's lowest layer
     */
    void extract(int[] ids, int yOffset, BlockTable.Snapshot blocks, float[] out, int offset, Seen seen) {
        java.util.Arrays.fill(out, offset, offset + channels * COLUMNS, 0f);
        seen.anyBlock = false;
        seen.anyRare = false;
        boolean[] air = blocks.air;
        for (int x = 0; x < TILE; x++) {
            for (int z = 0; z < TILE; z++) {
                int column = x * TILE + z;
                int base = x * TILE * TILE + z;
                int highest = -1, solid = 0, changes = 0;
                java.util.Arrays.fill(groupCount, 0);
                java.util.Arrays.fill(planeCount, 0);
                int previous = -1;
                for (int y = 0; y < TILE; y++) {
                    int id = ids[base + y * TILE];
                    if (y > 0 && id != previous) {
                        changes++;
                    }
                    previous = id;
                    if (air[id]) {
                        continue;
                    }
                    solid++;
                    highest = y;
                    if (blocks.rare[id]) {
                        seen.anyRare = true;
                    }
                    int bits = blocks.groupBits[id];
                    for (int group = 0; bits != 0; group++, bits >>>= 1) {
                        if ((bits & 1) != 0) {
                            groupCount[group]++;
                        }
                    }
                    planeCount[blocks.materialPlane[id]]++;
                    if (blocks.shapePlane[id] >= 0) {
                        planeCount[blocks.shapePlane[id]]++;
                    }
                }
                top[column] = highest;
                localTop[column] = Math.max(highest, 0);
                seen.column[column] = solid > 0;
                if (solid > 0) {
                    seen.anyBlock = true;
                    double height = (highest + yOffset - worldMinY) / (double) worldSpan;
                    out[offset + column] = (float) Math.min(Math.max(height, 0.0), 1.0);
                    out[offset + 4 * COLUMNS + column] = (float) (highest + 1 - solid) / (float) (highest + 1);
                }
                out[offset + 3 * COLUMNS + column] = solid / (float) TILE;
                out[offset + 5 * COLUMNS + column] = (float) (changes / (double) (TILE - 1));
                for (int group = 0; group < groups; group++) {
                    out[offset + (BASE + group) * COLUMNS + column] = groupCount[group] / (float) TILE;
                }
                for (int plane = 0; plane < planes; plane++) {
                    if (planeCount[plane] != 0) {
                        out[offset + (BASE + groups + plane) * COLUMNS + column] = countValue[Math.min(planeCount[plane], 255)];
                    }
                }
            }
        }
        // How far a column's top stands above or below the tops around it: a box filter of the
        // tops along X, then along Z, both rounded to single precision as the Python side does.
        int half = smooth / 2;
        for (int x = 0; x < TILE; x++) {
            for (int z = 0; z < TILE; z++) {
                double sum = 0;
                for (int d = -half; d <= half; d++) {
                    sum += localTop[clamp(x + d) * TILE + z];
                }
                pass[x * TILE + z] = (float) (sum / smooth);
            }
        }
        for (int x = 0; x < TILE; x++) {
            for (int z = 0; z < TILE; z++) {
                int column = x * TILE + z;
                if (top[column] >= 0) {
                    double sum = 0;
                    for (int d = -half; d <= half; d++) {
                        sum += pass[x * TILE + clamp(z + d)];
                    }
                    out[offset + COLUMNS + column] = (localTop[column] - (float) (sum / smooth)) / TILE;
                }
                // Sobel slope of the tops, edges repeated.
                float gx = 0, gz = 0;
                for (int d = -1; d <= 1; d++) {
                    int weight = d == 0 ? 2 : 1;
                    gx += weight * (localTop[clamp(x + 1) * TILE + clamp(z + d)] - localTop[clamp(x - 1) * TILE + clamp(z + d)]);
                    gz += weight * (localTop[clamp(x + d) * TILE + clamp(z + 1)] - localTop[clamp(x + d) * TILE + clamp(z - 1)]);
                }
                out[offset + 2 * COLUMNS + column] = (float) Math.sqrt(gx * gx + gz * gz) / (TILE * 8f);
            }
        }
    }

    private static int clamp(int value) {
        return value < 0 ? 0 : Math.min(value, TILE - 1);
    }
}
