package com.mcwiz.scan;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;

/**
 * The detector: both stages over the blocks of a world.
 *
 * <p>The first stage looks at a 64 x 64 x 64 tile from above and gives every column a probability
 * of being built on. The second stage looks at the tiles the first one marks, block by block with
 * a margin of context, and says which blocks a player placed. This class repeats what
 * {@code mcwiz-data build-index} does on the Python side, so that an index means the same whoever
 * wrote it; {@code DetectorParityTest} compares the two on a real region.
 *
 * <p>An instance is used by one thread at a time.
 */
public final class Detector {
    public static final int TILE = 64;
    public static final int REGION = 512;
    private static final int TILES = REGION / TILE;
    private static final int COLUMNS = TILE * TILE;
    private static final int VOXELS = TILE * TILE * TILE;
    private static final int BATCH = 8;

    /** Lets whoever runs a scan slow it down; asked before every run of a model. */
    public interface Pacer {
        void pause() throws InterruptedException;
    }

    /** What a scan of a region found. */
    public static final class RegionScan {
        public final int rx;
        public final int rz;
        /** The tiles with something to keep: marked columns or a player's blocks. */
        public final List<TileResult> tiles = new ArrayList<>();
        /** The column stacks that hold a chunk, as {@code {tx, tz}}. */
        public final List<int[]> stacks = new ArrayList<>();
        public int markedColumns;
        public int judgedTiles;
        public long playerVoxels;
        public int firstStageRuns;

        RegionScan(int rx, int rz) {
            this.rx = rx;
            this.rz = rz;
        }
    }

    private final Bundle bundle;
    private final BlockTable table;
    private final Inference models;
    private final BevFeatures features;
    private final int side;
    private BlockTable.Snapshot blocks;

    private final int[] ids = new int[VOXELS];
    private final int[] wide;
    private final long[] kinds;
    private final float[] batch;
    private final BevFeatures.Seen seen = new BevFeatures.Seen();

    public Detector(Bundle bundle, BlockTable table, Inference models) {
        this.bundle = bundle;
        this.table = table;
        this.models = models;
        this.features = new BevFeatures(bundle, table);
        this.side = TILE + 2 * bundle.margin;
        this.wide = new int[side * side * side];
        this.kinds = new long[side * side * side];
        this.batch = new float[BATCH * bundle.channels * COLUMNS];
        this.blocks = table.snapshot();
    }

    public Bundle bundle() {
        return bundle;
    }

    private BlockTable.Snapshot blocks() {
        // Reading a chunk can give numbers to blocks the tables have not seen before.
        if (blocks.air.length != table.size()) {
            blocks = table.snapshot();
        }
        return blocks;
    }

    /** For a position along one side of a region: the grid, unshifted (0) or shifted by half a tile (32), that answers it. */
    private static int centringShift(int position) {
        int within = position % TILE;
        boolean outer = within < TILE / 4 || within >= TILE - TILE / 4;
        boolean covered = position >= TILE / 2 && position < REGION - TILE / 2;
        return outer && covered ? TILE / 2 : 0;
    }

    /**
     * Reads one region with both stages, the way a scan of a whole world does.
     *
     * <p>The first stage answers every column of the region: on the grid of tiles, and, where that
     * gives a column at least {@code overlapGate}, again on grids shifted by half a tile, so that a
     * column is answered by a tile in which it lies away from the edge. A column counts as marked
     * when it is over the threshold in a window where it holds a block, and its blob (columns
     * over the threshold in any window, touching by a side) has at least {@code minArea} columns.
     * The second stage reads every tile with a marked column or a block no world generates, and
     * the tiles next to a tile whose player blocks reach its face, for up to
     * {@code spilloverRounds} rounds.
     */
    public RegionScan scanRegion(BlockSource source, int rx, int rz, Pacer pacer) throws Exception {
        RegionScan scan = new RegionScan(rx, rz);
        int windows = bundle.windows;
        int x0 = rx * REGION, z0 = rz * REGION;
        int airId = table.airId();
        float[][] probability = new float[windows][REGION * REGION];
        boolean[][] holdsBlock = new boolean[windows][REGION * REGION];
        boolean[][] rareTile = new boolean[windows][TILES * TILES];

        for (int ix = 0; ix < TILES; ix++) {
            for (int iz = 0; iz < TILES; iz++) {
                stack:
                for (int cx = 0; cx < 4; cx++) {
                    for (int cz = 0; cz < 4; cz++) {
                        if (source.chunk((x0 >> 4) + ix * 4 + cx, (z0 >> 4) + iz * 4 + cz) != null) {
                            scan.stacks.add(new int[]{rx * TILES + ix, rz * TILES + iz});
                            break stack;
                        }
                    }
                }
            }
        }
        if (scan.stacks.isEmpty()) {
            return scan;
        }

        int[] pendingX = new int[BATCH], pendingZ = new int[BATCH];
        int tileSize = bundle.channels * COLUMNS;
        int[][] offsets = bundle.overlap
                ? new int[][]{{0, 0}, {TILE / 2, 0}, {0, TILE / 2}, {TILE / 2, TILE / 2}} : new int[][]{{0, 0}};
        for (int window = 0; window < windows; window++) {
            int y = bundle.windowY(window);
            float[] plane = probability[window];
            boolean anyBlock = false;
            for (int[] offset : offsets) {
                int offsetX = offset[0], offsetZ = offset[1];
                boolean shifted = offsetX != 0 || offsetZ != 0;
                if (shifted && !anyBlock) {
                    break;
                }
                int pending = 0;
                for (int localX = offsetX; localX <= REGION - TILE; localX += TILE) {
                    for (int localZ = offsetZ; localZ <= REGION - TILE; localZ += TILE) {
                        if (shifted && bundle.overlapGate > 0 && !gateOpen(plane, localX, localZ, offsetX, offsetZ)) {
                            continue;
                        }
                        Volumes.cut(source, x0 + localX, y, z0 + localZ, TILE, TILE, TILE, ids, airId,
                                bundle.yMin, bundle.yMax, false, 0, 0);
                        features.extract(ids, y, blocks(), batch, pending * tileSize, seen);
                        if (!seen.anyBlock) {
                            continue;
                        }
                        if (!shifted) {
                            anyBlock = true;
                            for (int x = 0; x < TILE; x++) {
                                System.arraycopy(seen.column, x * TILE, holdsBlock[window], (localX + x) * REGION + localZ, TILE);
                            }
                            rareTile[window][(localX / TILE) * TILES + localZ / TILE] = seen.anyRare;
                        }
                        pendingX[pending] = localX;
                        pendingZ[pending] = localZ;
                        if (++pending == BATCH) {
                            runFirstStage(plane, pendingX, pendingZ, pending, offsetX, offsetZ, pacer, scan);
                            pending = 0;
                        }
                    }
                }
                runFirstStage(plane, pendingX, pendingZ, pending, offsetX, offsetZ, pacer, scan);
            }
        }

        boolean[][] marks = marks(probability, holdsBlock);
        TreeSet<Integer> frontier = new TreeSet<>();
        for (int window = 0; window < windows; window++) {
            for (int ix = 0; ix < TILES; ix++) {
                for (int iz = 0; iz < TILES; iz++) {
                    boolean seed = rareTile[window][ix * TILES + iz];
                    for (int x = 0; x < TILE && !seed; x++) {
                        for (int z = 0; z < TILE && !seed; z++) {
                            seed = marks[window][(ix * TILE + x) * REGION + iz * TILE + z];
                        }
                    }
                    if (seed) {
                        frontier.add(tileCode(window, ix, iz));
                    }
                }
            }
        }
        for (boolean[] plane : marks) {
            for (boolean marked : plane) {
                if (marked) {
                    scan.markedColumns++;
                }
            }
        }

        Map<Integer, TileResult> judged = new HashMap<>();
        for (int round = 0; !frontier.isEmpty(); round++) {
            TreeSet<Integer> next = new TreeSet<>();
            for (int code : frontier) {
                int window = code >> 6, ix = (code >> 3) & 7, iz = code & 7;
                TileResult tile = new TileResult(rx * TILES + ix, window, rz * TILES + iz);
                judge(source, tile, rx, rz, pacer);
                judged.put(code, tile);
            }
            if (round >= bundle.spilloverRounds) {
                break;
            }
            for (int code : frontier) {
                TileResult tile = judged.get(code);
                if (tile.player == null) {
                    continue;
                }
                int window = code >> 6, ix = (code >> 3) & 7, iz = code & 7;
                boolean[] reaches = reaches(tile.player);
                for (int direction = 0; direction < 27; direction++) {
                    int dx = direction / 9 - 1, dy = direction / 3 % 3 - 1, dz = direction % 3 - 1;
                    if (!reaches[direction] || Math.abs(dx) + Math.abs(dy) + Math.abs(dz) > 2 || direction == 13) {
                        continue;
                    }
                    int nw = window + dy, nx = ix + dx, nz = iz + dz;
                    if (nw < 0 || nw >= windows || nx < 0 || nx >= TILES || nz < 0 || nz >= TILES) {
                        continue;
                    }
                    int neighbour = tileCode(nw, nx, nz);
                    if (!judged.containsKey(neighbour)) {
                        next.add(neighbour);
                    }
                }
            }
            frontier = next;
        }

        for (int code : new TreeSet<>(judged.keySet())) {
            TileResult tile = judged.get(code);
            int window = code >> 6, ix = (code >> 3) & 7, iz = code & 7;
            BitSet marked = new BitSet(COLUMNS);
            for (int x = 0; x < TILE; x++) {
                for (int z = 0; z < TILE; z++) {
                    if (marks[window][(ix * TILE + x) * REGION + iz * TILE + z]) {
                        marked.set(x * TILE + z);
                    }
                }
            }
            tile.marked = marked.isEmpty() ? null : marked;
            scan.judgedTiles++;
            scan.playerVoxels += tile.playerVoxels();
            if (!tile.isEmpty()) {
                scan.tiles.add(tile);
            }
        }
        return scan;
    }

    /** What the index holds of a tile, for a scan that builds on earlier ones. */
    public interface Stored {
        /** The row of a tile with its marks and player blocks, or null when it has none. */
        TileResult tile(int tx, int ty, int tz) throws Exception;
    }

    /** What reading one column stack again found. */
    public static final class StackScan {
        public final int tx;
        public final int tz;
        /** Every tile whose row is to be replaced; one with nothing in it loses its row. */
        public final List<TileResult> tiles = new ArrayList<>();
        public int judgedTiles;
        public int firstStageRuns;

        StackScan(int tx, int tz) {
            this.tx = tx;
            this.tz = tz;
        }
    }

    /**
     * Reads the tiles of one column stack again, after blocks changed in them.
     *
     * <p>This is the scan of a region cut down to what a change can touch. The first stage
     * answers the columns of the stack in the windows that are due, on the grid and on the
     * shifted grids, where the gate looks at the stack's own columns only. Blobs are measured
     * with the marks the index holds for the stacks around. The second stage reads a due tile
     * that has a marked column or a rare block, or that a neighbour's player blocks reach, and
     * goes on into tiles nobody has read, as a scan of the region would. A tile that is not due
     * and was read before keeps its row: nothing in what the model sees of it has changed.
     *
     * <p>What is left out: the columns of the stacks around that a shifted tile answers together
     * with this stack's keep their earlier answer.
     *
     * @param windows bit {@code ty} set for a tile that is due; 0 for all of them
     */
    public StackScan scanStack(BlockSource source, int tx, int tz, long windows, Stored stored, Pacer pacer)
            throws Exception {
        StackScan scan = new StackScan(tx, tz);
        int count = bundle.windows;
        int rx = tx >> 3, rz = tz >> 3;
        int localX = (tx & 7) * TILE, localZ = (tz & 7) * TILE;
        int airId = table.airId();
        int tileSize = bundle.channels * COLUMNS;
        boolean[] due = new boolean[count];
        boolean[][] over = new boolean[count][COLUMNS];
        boolean[][] holds = new boolean[count][];
        boolean[] rare = new boolean[count];
        Map<Long, TileResult> known = new HashMap<>();

        for (int window = 0; window < count; window++) {
            due[window] = windows == 0 || (windows >>> window & 1) != 0;
            if (!due[window]) {
                TileResult before = stored(stored, known, tx, window, tz);
                if (before != null && before.marked != null) {
                    for (int column = before.marked.nextSetBit(0); column >= 0 && column < COLUMNS;
                         column = before.marked.nextSetBit(column + 1)) {
                        over[window][column] = true;
                    }
                }
                continue;
            }
            int y = bundle.windowY(window);
            Volumes.cut(source, tx * TILE, y, tz * TILE, TILE, TILE, TILE, ids, airId, bundle.yMin, bundle.yMax,
                    false, 0, 0);
            features.extract(ids, y, blocks(), batch, 0, seen);
            if (!seen.anyBlock) {
                continue;
            }
            holds[window] = seen.column.clone();
            rare[window] = seen.anyRare;
            pacer.pause();
            float[] answer = models.bev(batch, 1, bundle.channels);
            scan.firstStageRuns++;
            if (bundle.overlap) {
                // The shifted tiles that answer columns of this stack, where one of them is over the gate.
                int pending = 0;
                int[] shiftedX = new int[BATCH], shiftedZ = new int[BATCH];
                for (int offsetX = 0; offsetX <= TILE / 2; offsetX += TILE / 2) {
                    for (int offsetZ = 0; offsetZ <= TILE / 2; offsetZ += TILE / 2) {
                        if (offsetX == 0 && offsetZ == 0) {
                            continue;
                        }
                        for (int startX = localX - offsetX; startX <= localX + offsetX; startX += Math.max(2 * offsetX, 1)) {
                            for (int startZ = localZ - offsetZ; startZ <= localZ + offsetZ; startZ += Math.max(2 * offsetZ, 1)) {
                                if (startX < 0 || startX + TILE > REGION || startZ < 0 || startZ + TILE > REGION
                                        || !answersOver(answer, localX, localZ, startX, startZ, offsetX, offsetZ,
                                        bundle.overlapGate)) {
                                    continue;
                                }
                                Volumes.cut(source, rx * REGION + startX, y, rz * REGION + startZ, TILE, TILE, TILE, ids,
                                        airId, bundle.yMin, bundle.yMax, false, 0, 0);
                                features.extract(ids, y, blocks(), batch, pending * tileSize, seen);
                                if (seen.anyBlock) {
                                    shiftedX[pending] = startX;
                                    shiftedZ[pending++] = startZ;
                                }
                            }
                        }
                    }
                }
                if (pending > 0) {
                    pacer.pause();
                    float[] shifted = models.bev(batch, pending, bundle.channels);
                    scan.firstStageRuns += pending;
                    for (int tile = 0; tile < pending; tile++) {
                        int offsetX = shiftedX[tile] % TILE, offsetZ = shiftedZ[tile] % TILE;
                        for (int x = 0; x < TILE; x++) {
                            int inTile = localX + x - shiftedX[tile];
                            if (inTile < 0 || inTile >= TILE || centringShift(localX + x) != offsetX) {
                                continue;
                            }
                            for (int z = 0; z < TILE; z++) {
                                int inTileZ = localZ + z - shiftedZ[tile];
                                if (inTileZ >= 0 && inTileZ < TILE && centringShift(localZ + z) == offsetZ) {
                                    answer[x * TILE + z] = shifted[tile * COLUMNS + inTile * TILE + inTileZ];
                                }
                            }
                        }
                    }
                }
            }
            for (int column = 0; column < COLUMNS; column++) {
                over[window][column] = answer[column] >= bundle.threshold;
            }
        }

        // Blobs, measured over this stack and the marks the index holds around it in the region.
        int wide = 3 * TILE;
        boolean[] plane = new boolean[wide * wide];
        for (int dx = -1; dx <= 1; dx++) {
            for (int dz = -1; dz <= 1; dz++) {
                if (((tx + dx) >> 3) != rx || ((tz + dz) >> 3) != rz) {
                    continue;
                }
                for (int window = 0; window < count; window++) {
                    if (dx == 0 && dz == 0) {
                        for (int column = 0; column < COLUMNS; column++) {
                            if (over[window][column]) {
                                plane[(TILE + column / TILE) * wide + TILE + column % TILE] = true;
                            }
                        }
                        continue;
                    }
                    TileResult around = stored(stored, known, tx + dx, window, tz + dz);
                    if (around == null || around.marked == null) {
                        continue;
                    }
                    for (int column = around.marked.nextSetBit(0); column >= 0 && column < COLUMNS;
                         column = around.marked.nextSetBit(column + 1)) {
                        plane[((dx + 1) * TILE + column / TILE) * wide + (dz + 1) * TILE + column % TILE] = true;
                    }
                }
            }
        }
        boolean[] kept = keepLargeBlobs(plane, wide, wide, bundle.minArea, new int[wide * wide]);

        Map<Long, TileResult> results = new HashMap<>();
        TreeSet<Long> frontier = new TreeSet<>();
        for (int window = 0; window < count; window++) {
            if (!due[window]) {
                continue;
            }
            TileResult tile = new TileResult(tx, window, tz);
            BitSet marked = new BitSet(COLUMNS);
            if (holds[window] != null) {
                for (int column = 0; column < COLUMNS; column++) {
                    if (over[window][column] && holds[window][column]
                            && kept[(TILE + column / TILE) * wide + TILE + column % TILE]) {
                        marked.set(column);
                    }
                }
            }
            tile.marked = marked.isEmpty() ? null : marked;
            results.put(stackCode(tx, window, tz), tile);
            boolean read = tile.marked != null || rare[window];
            for (int direction = 0; direction < 27 && !read; direction++) {
                int dx = direction / 9 - 1, dy = direction / 3 % 3 - 1, dz = direction % 3 - 1;
                if (direction == 13 || Math.abs(dx) + Math.abs(dy) + Math.abs(dz) > 2 || window + dy < 0
                        || window + dy >= count || ((tx + dx) >> 3) != rx || ((tz + dz) >> 3) != rz
                        || (dx == 0 && dz == 0 && due[window + dy])) {
                    continue;
                }
                // A neighbour whose player blocks reach the face it shares with this tile.
                TileResult around = stored(stored, known, tx + dx, window + dy, tz + dz);
                read = around != null && around.player != null
                        && reaches(around.player)[(1 - dx) * 9 + (1 - dy) * 3 + 1 - dz];
            }
            if (read) {
                frontier.add(stackCode(tx, window, tz));
            }
        }

        for (int round = 0; !frontier.isEmpty(); round++) {
            for (long code : frontier) {
                int[] at = tileOf(code);
                TileResult tile = results.get(code);
                if (tile == null) {
                    // A tile beyond what is due: it keeps the marks the index holds for it.
                    tile = new TileResult(at[0], at[1], at[2]);
                    TileResult before = stored(stored, known, at[0], at[1], at[2]);
                    tile.marked = before == null ? null : before.marked;
                    results.put(code, tile);
                }
                judge(source, tile, rx, rz, pacer);
                scan.judgedTiles++;
            }
            if (round >= bundle.spilloverRounds) {
                break;
            }
            TreeSet<Long> next = new TreeSet<>();
            for (long code : frontier) {
                TileResult tile = results.get(code);
                if (tile.player == null) {
                    continue;
                }
                boolean[] reaches = reaches(tile.player);
                for (int direction = 0; direction < 27; direction++) {
                    int dx = direction / 9 - 1, dy = direction / 3 % 3 - 1, dz = direction % 3 - 1;
                    int nx = tile.tx + dx, ny = tile.ty + dy, nz = tile.tz + dz;
                    if (!reaches[direction] || direction == 13 || Math.abs(dx) + Math.abs(dy) + Math.abs(dz) > 2
                            || ny < 0 || ny >= count || (nx >> 3) != rx || (nz >> 3) != rz) {
                        continue;
                    }
                    long neighbour = stackCode(nx, ny, nz);
                    TileResult mine = results.get(neighbour);
                    if (mine != null) {
                        if (!mine.judged) {
                            next.add(neighbour);
                        }
                        continue;
                    }
                    TileResult before = stored(stored, known, nx, ny, nz);
                    if (before == null || !before.judged) {
                        next.add(neighbour);
                    }
                }
            }
            frontier = next;
        }
        for (long code : new TreeSet<>(results.keySet())) {
            scan.tiles.add(results.get(code));
        }
        return scan;
    }

    private static TileResult stored(Stored stored, Map<Long, TileResult> known, int tx, int ty, int tz) throws Exception {
        long code = stackCode(tx, ty, tz);
        if (!known.containsKey(code)) {
            known.put(code, stored.tile(tx, ty, tz));
        }
        return known.get(code);
    }

    private static long stackCode(int tx, int ty, int tz) {
        return ((long) (tx + (1 << 24)) << 34) | ((long) (tz + (1 << 24)) << 8) | ty;
    }

    private static int[] tileOf(long code) {
        return new int[]{(int) (code >>> 34) - (1 << 24), (int) (code & 0xFF), (int) ((code >>> 8) & 0x3FFFFFF) - (1 << 24)};
    }

    /**
     * Whether a shifted tile starting at {@code startX, startZ} of the region answers a column of
     * the stack at {@code localX, localZ} to which the unshifted answer gives at least the gate.
     */
    private static boolean answersOver(float[] answer, int localX, int localZ, int startX, int startZ, int offsetX,
                                       int offsetZ, float gate) {
        for (int x = Math.max(localX, startX); x < Math.min(localX, startX) + TILE; x++) {
            if (centringShift(x) != offsetX) {
                continue;
            }
            for (int z = Math.max(localZ, startZ); z < Math.min(localZ, startZ) + TILE; z++) {
                if (centringShift(z) == offsetZ && (gate <= 0 || answer[(x - localX) * TILE + z - localZ] >= gate)) {
                    return true;
                }
            }
        }
        return false;
    }

    private static int tileCode(int window, int ix, int iz) {
        return (window << 6) | (ix << 3) | iz;
    }

    /** Whether a shifted tile is worth running: the unshifted grid gave one of the columns it answers enough. */
    private boolean gateOpen(float[] plane, int localX, int localZ, int offsetX, int offsetZ) {
        for (int x = localX; x < localX + TILE; x++) {
            if (centringShift(x) != offsetX) {
                continue;
            }
            for (int z = localZ; z < localZ + TILE; z++) {
                if (centringShift(z) == offsetZ && plane[x * REGION + z] >= bundle.overlapGate) {
                    return true;
                }
            }
        }
        return false;
    }

    private void runFirstStage(float[] plane, int[] localX, int[] localZ, int count, int offsetX, int offsetZ,
                               Pacer pacer, RegionScan scan) throws Exception {
        if (count == 0) {
            return;
        }
        pacer.pause();
        float[] answers = models.bev(batch, count, bundle.channels);
        scan.firstStageRuns += count;
        boolean shifted = offsetX != 0 || offsetZ != 0;
        for (int tile = 0; tile < count; tile++) {
            for (int x = 0; x < TILE; x++) {
                int regionX = localX[tile] + x;
                if (shifted && centringShift(regionX) != offsetX) {
                    continue;
                }
                for (int z = 0; z < TILE; z++) {
                    int regionZ = localZ[tile] + z;
                    if (!shifted || centringShift(regionZ) == offsetZ) {
                        plane[regionX * REGION + regionZ] = answers[tile * COLUMNS + x * TILE + z];
                    }
                }
            }
        }
    }

    /** The marked columns of a region, per window, from the probabilities and from where blocks are. */
    private boolean[][] marks(float[][] probability, boolean[][] holdsBlock) {
        int windows = probability.length;
        int[] blob = new int[REGION * REGION];
        boolean[] over = new boolean[REGION * REGION];
        for (float[] plane : probability) {
            for (int i = 0; i < plane.length; i++) {
                if (plane[i] >= bundle.threshold) {
                    over[i] = true;
                }
            }
        }
        boolean[] kept = keepLargeBlobs(over, REGION, REGION, bundle.minArea, blob);
        boolean[][] marks = new boolean[windows][REGION * REGION];
        for (int window = 0; window < windows; window++) {
            for (int i = 0; i < REGION * REGION; i++) {
                marks[window][i] = kept[i] && probability[window][i] >= bundle.threshold && holdsBlock[window][i];
            }
        }
        return marks;
    }

    /** The cells of a plane that lie in a blob (touching by a side) of at least {@code minArea} cells. */
    static boolean[] keepLargeBlobs(boolean[] plane, int sizeX, int sizeZ, int minArea, int[] scratch) {
        boolean[] kept = new boolean[plane.length];
        boolean[] visited = new boolean[plane.length];
        ArrayDeque<Integer> queue = new ArrayDeque<>();
        for (int start = 0; start < plane.length; start++) {
            if (!plane[start] || visited[start]) {
                continue;
            }
            int count = 0;
            queue.add(start);
            visited[start] = true;
            while (!queue.isEmpty()) {
                int cell = queue.poll();
                scratch[count++] = cell;
                int x = cell / sizeZ, z = cell % sizeZ;
                if (x > 0 && plane[cell - sizeZ] && !visited[cell - sizeZ]) {
                    visited[cell - sizeZ] = true;
                    queue.add(cell - sizeZ);
                }
                if (x < sizeX - 1 && plane[cell + sizeZ] && !visited[cell + sizeZ]) {
                    visited[cell + sizeZ] = true;
                    queue.add(cell + sizeZ);
                }
                if (z > 0 && plane[cell - 1] && !visited[cell - 1]) {
                    visited[cell - 1] = true;
                    queue.add(cell - 1);
                }
                if (z < sizeZ - 1 && plane[cell + 1] && !visited[cell + 1]) {
                    visited[cell + 1] = true;
                    queue.add(cell + 1);
                }
            }
            if (count >= minArea) {
                for (int i = 0; i < count; i++) {
                    kept[scratch[i]] = true;
                }
            }
        }
        return kept;
    }

    /**
     * Lets the second stage read one tile and fills in what it calls a player's.
     *
     * @param homeRx region of the tile, which decides how a missing chunk of the margin is read
     */
    void judge(BlockSource source, TileResult tile, int homeRx, int homeRz, Pacer pacer) throws Exception {
        int margin = bundle.margin;
        int y = bundle.windowY(tile.ty);
        Volumes.cut(source, tile.tx * TILE - margin, y - margin, tile.tz * TILE - margin, side, side, side, wide,
                table.airId(), bundle.yMin, bundle.yMax, true, homeRx, homeRz);
        BlockTable.Snapshot blocks = blocks();
        for (int i = 0; i < wide.length; i++) {
            kinds[i] = wide[i] < 0 ? bundle.outsideKind : blocks.kind[wide[i]];
        }
        pacer.pause();
        byte[] called = models.voxel(kinds, side, y - margin);
        tile.judged = true;
        tile.player = null;
        tile.kinds = null;
        tile.rare = null;
        BitSet player = new BitSet(VOXELS);
        BitSet rare = new BitSet(VOXELS);
        int[] found = new int[VOXELS];
        int count = 0;
        for (int x = 0; x < TILE; x++) {
            for (int yy = 0; yy < TILE; yy++) {
                int core = ((x + margin) * side + yy + margin) * side + margin;
                int bit = (x * TILE + yy) * TILE;
                for (int z = 0; z < TILE; z++) {
                    // Air is never a player's, whatever the model says.
                    if (called[bit + z] != 0 && kinds[core + z] != bundle.airKind) {
                        player.set(bit + z);
                        found[count++] = (int) kinds[core + z];
                        int id = wide[core + z];
                        if (id >= 0 && blocks.rare[id]) {
                            rare.set(bit + z);
                        }
                    }
                }
            }
        }
        if (count > 0) {
            tile.player = player;
            tile.kinds = java.util.Arrays.copyOf(found, count);
            tile.rare = rare.isEmpty() ? null : rare;
        }
    }

    /**
     * For each of the 27 directions, numbered {@code (dx + 1) * 9 + (dy + 1) * 3 + (dz + 1)}:
     * whether a mask has a voxel on the face, edge, or corner of its tile that looks that way.
     */
    static boolean[] reaches(BitSet mask) {
        boolean[] reaches = new boolean[27];
        for (int bit = mask.nextSetBit(0); bit >= 0; bit = mask.nextSetBit(bit + 1)) {
            int x = bit >> 12, y = (bit >> 6) & 63, z = bit & 63;
            int sideX = x == 0 ? -1 : x == TILE - 1 ? 1 : 0;
            int sideY = y == 0 ? -1 : y == TILE - 1 ? 1 : 0;
            int sideZ = z == 0 ? -1 : z == TILE - 1 ? 1 : 0;
            if (sideX == 0 && sideY == 0 && sideZ == 0) {
                continue;
            }
            for (int dx = Math.min(sideX, 0); dx <= Math.max(sideX, 0); dx++) {
                for (int dy = Math.min(sideY, 0); dy <= Math.max(sideY, 0); dy++) {
                    for (int dz = Math.min(sideZ, 0); dz <= Math.max(sideZ, 0); dz++) {
                        reaches[(dx + 1) * 9 + (dy + 1) * 3 + dz + 1] = true;
                    }
                }
            }
        }
        return reaches;
    }
}
