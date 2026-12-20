package com.mcwiz.index;

import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collection;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

/**
 * Objects from voxels: the grouping rules of the index, as {@code mcwiz_data.index.grouping}
 * states and implements them on the Python side.
 *
 * <ol>
 * <li>Two player voxels belong together when they touch by a face, an edge, or a corner, also
 * across the borders of tiles and regions.</li>
 * <li>A group becomes an object when it has enough voxels and is anchored: one of its voxels
 * stands in a column the first stage marked in that tile's Y window, or beside one (for a voxel
 * in the lowest or highest layer of its window also in the window below or above), or is a block
 * no world generates.</li>
 * <li>An object keeps its id while it lives: a group takes the id of the earlier object it shares
 * most voxels with. New ids are given in the order of the groups' first voxels.</li>
 * </ol>
 *
 * <p>The caller holds the transaction; nothing here commits.
 */
public final class Grouping {
    private static final int TILE = MaskCodec.TILE;
    private static final int VOXELS = MaskCodec.TILE_VOXELS;
    private static final int MAX_MATERIALS_PER_OBJECT = 32;
    private static final int[][] ALL_OFFSETS = new int[26][];
    private static final int[][] FORWARD_OFFSETS = new int[13][];

    static {
        int all = 0, forward = 0;
        for (int dx = -1; dx <= 1; dx++) {
            for (int dy = -1; dy <= 1; dy++) {
                for (int dz = -1; dz <= 1; dz++) {
                    if (dx == 0 && dy == 0 && dz == 0) {
                        continue;
                    }
                    int[] offset = {dx, dy, dz};
                    ALL_OFFSETS[all++] = offset;
                    // Each pair of neighbouring tiles is looked at once, from the tile that comes first.
                    if (dx > 0 || (dx == 0 && (dy > 0 || (dy == 0 && dz > 0)))) {
                        FORWARD_OFFSETS[forward++] = offset;
                    }
                }
            }
        }
    }

    /** A tile of the index by its position on the grid. */
    public record TileKey(int tx, int ty, int tz) implements Comparable<TileKey> {
        @Override
        public int compareTo(TileKey other) {
            if (tx != other.tx) {
                return Integer.compare(tx, other.tx);
            }
            return ty != other.ty ? Integer.compare(ty, other.ty) : Integer.compare(tz, other.tz);
        }

        TileKey plus(int[] offset) {
            return new TileKey(tx + offset[0], ty + offset[1], tz + offset[2]);
        }
    }

    /** Counts of a regroup. */
    public record Result(int objects, int kept, int created, int removed, int tiles) {
    }

    /** The player voxels of one tile: bit indices in ascending order, with the material and rarity of each. */
    static final class TileVoxels {
        final int[] idx;
        final int[] kinds;
        final BitSet rare;
        private int[] edge;

        TileVoxels(int[] idx, int[] kinds, BitSet rare) {
            this.idx = idx;
            this.kinds = kinds;
            this.rare = rare;
        }

        /** Positions in {@link #idx} of the voxels on a face of the tile. */
        int[] edge() {
            if (edge == null) {
                int[] found = new int[idx.length];
                int count = 0;
                for (int k = 0; k < idx.length; k++) {
                    int x = idx[k] >> 12, y = (idx[k] >> 6) & 63, z = idx[k] & 63;
                    if (x == 0 || x == TILE - 1 || y == 0 || y == TILE - 1 || z == 0 || z == TILE - 1) {
                        found[count++] = k;
                    }
                }
                edge = Arrays.copyOf(found, count);
            }
            return edge;
        }
    }

    private static final class Component {
        long voxels;
        boolean anchored;
        final int[] lo = {Integer.MAX_VALUE, Integer.MAX_VALUE, Integer.MAX_VALUE};
        final int[] hi = {Integer.MIN_VALUE, Integer.MIN_VALUE, Integer.MIN_VALUE};
        final double[] sum = new double[3];
        long order = Long.MAX_VALUE;
        final Map<TileKey, int[]> parts = new LinkedHashMap<>();
        final Map<Integer, Integer> materials = new LinkedHashMap<>();
    }

    /** Tiles of one world from the index, each read once. */
    private static final class Reader {
        private final Connection connection;
        private final int worldId;
        private final Map<TileKey, BitSet> marks = new HashMap<>();
        private final Map<TileKey, TileVoxels> voxels = new HashMap<>();
        private final Map<TileKey, boolean[]> near = new HashMap<>();
        private static final BitSet NO_MARKS = new BitSet();
        private static final TileVoxels NO_VOXELS = new TileVoxels(new int[0], null, null);

        Reader(Connection connection, int worldId) {
            this.connection = connection;
            this.worldId = worldId;
        }

        BitSet marks(TileKey key) throws SQLException {
            BitSet known = marks.get(key);
            if (known == null) {
                voxels(key);
                known = marks.get(key);
            }
            return known == NO_MARKS ? null : known;
        }

        TileVoxels voxels(TileKey key) throws SQLException {
            TileVoxels known = voxels.get(key);
            if (known != null) {
                return known == NO_VOXELS ? null : known;
            }
            TileVoxels tile = null;
            BitSet marked = null;
            try (PreparedStatement statement = connection.prepareStatement(
                    "SELECT player, kinds, rare, marked FROM tile WHERE world_id = ? AND tx = ? AND ty = ? AND tz = ?")) {
                statement.setInt(1, worldId);
                statement.setInt(2, key.tx);
                statement.setInt(3, key.ty);
                statement.setInt(4, key.tz);
                try (ResultSet rows = statement.executeQuery()) {
                    if (rows.next()) {
                        byte[] markedBlob = rows.getBytes(4);
                        marked = markedBlob == null ? null : MaskCodec.decodeBits(markedBlob);
                        byte[] playerBlob = rows.getBytes(1);
                        if (playerBlob != null) {
                            BitSet player = MaskCodec.decodeBits(playerBlob);
                            int[] idx = player.stream().toArray();
                            if (idx.length > 0) {
                                int[] kinds = MaskCodec.decodeKinds(rows.getBytes(2));
                                byte[] rareBlob = rows.getBytes(3);
                                tile = new TileVoxels(idx, kinds.length == idx.length ? kinds : null,
                                        rareBlob == null ? null : MaskCodec.decodeBits(rareBlob));
                            }
                        }
                    }
                }
            }
            marks.put(key, marked == null || marked.isEmpty() ? NO_MARKS : marked);
            voxels.put(key, tile == null ? NO_VOXELS : tile);
            return tile;
        }

        /** The columns of a tile that are marked or lie beside a marked column, in its own window. */
        boolean[] nearMarks(TileKey key) throws SQLException {
            boolean[] known = near.get(key);
            if (known != null) {
                return known;
            }
            int side = TILE + 2;
            boolean[] halo = new boolean[side * side];
            boolean any = false;
            for (int dx = -1; dx <= 1; dx++) {
                for (int dz = -1; dz <= 1; dz++) {
                    BitSet plane = marks(new TileKey(key.tx + dx, key.ty, key.tz + dz));
                    if (plane == null) {
                        continue;
                    }
                    int xFrom = dx == 0 ? 0 : dx < 0 ? TILE - 1 : 0, xTo = dx == 0 ? TILE : xFrom + 1;
                    int zFrom = dz == 0 ? 0 : dz < 0 ? TILE - 1 : 0, zTo = dz == 0 ? TILE : zFrom + 1;
                    for (int x = xFrom; x < xTo; x++) {
                        for (int z = zFrom; z < zTo; z++) {
                            if (plane.get(x * TILE + z)) {
                                halo[(x + 1 + dx * TILE) * side + z + 1 + dz * TILE] = true;
                                any = true;
                            }
                        }
                    }
                }
            }
            boolean[] result = new boolean[TILE * TILE];
            if (any) {
                for (int x = 0; x < TILE; x++) {
                    for (int z = 0; z < TILE; z++) {
                        boolean found = false;
                        for (int a = 0; a <= 2 && !found; a++) {
                            for (int b = 0; b <= 2 && !found; b++) {
                                found = halo[(x + a) * side + z + b];
                            }
                        }
                        result[x * TILE + z] = found;
                    }
                }
            }
            near.put(key, result);
            return result;
        }

        Set<TileKey> allKeys() throws SQLException {
            Set<TileKey> keys = new HashSet<>();
            try (PreparedStatement statement = connection.prepareStatement(
                    "SELECT tx, ty, tz FROM tile WHERE world_id = ? AND player_voxels > 0")) {
                statement.setInt(1, worldId);
                try (ResultSet rows = statement.executeQuery()) {
                    while (rows.next()) {
                        keys.add(new TileKey(rows.getInt(1), rows.getInt(2), rows.getInt(3)));
                    }
                }
            }
            return keys;
        }
    }

    private Grouping() {
    }

    /** Receives pairs of touching voxels; returns true to stop looking. */
    private interface PairSink {
        boolean pair(int a, int b);
    }

    /**
     * Finds the touching voxels of two tiles, tile b lying at {@code offset} of tile a, and hands
     * the sink what {@code aNode} and {@code bNode} say about each pair. Only voxels on the faces
     * between the two tiles can touch.
     *
     * @param grid scratch of at least 66 x 66 zeros; it is left as zeros
     */
    private static boolean touching(TileVoxels a, int[] aNode, TileVoxels b, int[] bNode, int[] offset, int[] grid,
                                    PairSink sink) {
        int[] aEdge = a.edge(), bEdge = b.edge();
        int side = TILE + 2;
        int free0 = -1, free1 = -1;
        for (int axis = 0; axis < 3; axis++) {
            if (offset[axis] == 0) {
                if (free0 < 0) {
                    free0 = axis;
                } else {
                    free1 = axis;
                }
            }
        }
        boolean any = false;
        for (int k : bEdge) {
            if (!onFace(b.idx[k], offset, false)) {
                continue;
            }
            any = true;
            if (free0 < 0) {
                // Two tiles that meet in a corner have one voxel each there.
                for (int j : aEdge) {
                    if (onFace(a.idx[j], offset, true)) {
                        return sink.pair(aNode == null ? j : aNode[j], bNode == null ? k : bNode[k]);
                    }
                }
                return false;
            }
            int position = (coordinate(b.idx[k], free0) + 1) * (free1 < 0 ? 1 : side)
                    + (free1 < 0 ? 0 : coordinate(b.idx[k], free1) + 1);
            grid[position] = (bNode == null ? k : bNode[k]) + 1;
        }
        boolean stopped = false;
        if (any) {
            search:
            for (int j : aEdge) {
                if (!onFace(a.idx[j], offset, true)) {
                    continue;
                }
                int p0 = coordinate(a.idx[j], free0) + 1;
                int p1 = free1 < 0 ? 0 : coordinate(a.idx[j], free1) + 1;
                for (int s0 = -1; s0 <= 1; s0++) {
                    for (int s1 = free1 < 0 ? 0 : -1; s1 <= (free1 < 0 ? 0 : 1); s1++) {
                        int other = grid[(p0 + s0) * (free1 < 0 ? 1 : side) + p1 + s1];
                        if (other > 0 && sink.pair(aNode == null ? j : aNode[j], other - 1)) {
                            stopped = true;
                            break search;
                        }
                    }
                }
            }
            for (int k : bEdge) {
                if (onFace(b.idx[k], offset, false)) {
                    grid[(coordinate(b.idx[k], free0) + 1) * (free1 < 0 ? 1 : side)
                            + (free1 < 0 ? 0 : coordinate(b.idx[k], free1) + 1)] = 0;
                }
            }
        }
        return stopped;
    }

    private static int coordinate(int bit, int axis) {
        return axis == 0 ? bit >> 12 : axis == 1 ? (bit >> 6) & 63 : bit & 63;
    }

    /** Whether a voxel lies on the side of its tile that faces the other tile of a pair. */
    private static boolean onFace(int bit, int[] offset, boolean first) {
        for (int axis = 0; axis < 3; axis++) {
            if (offset[axis] == 0) {
                continue;
            }
            boolean high = (offset[axis] == 1) == first;
            if (coordinate(bit, axis) != (high ? TILE - 1 : 0)) {
                return false;
            }
        }
        return true;
    }

    private static int find(int[] parent, int node) {
        int root = node;
        while (parent[root] != root) {
            root = parent[root];
        }
        while (parent[node] != root) {
            int next = parent[node];
            parent[node] = root;
            node = next;
        }
        return root;
    }

    /** Every group of the player voxels of {@code tiles}, in the order of their first voxels. */
    private static List<Component> group(TreeMap<TileKey, TileVoxels> tiles, Reader reader, int yMin) throws SQLException {
        int[] labelAt = new int[VOXELS];
        int[] stack = new int[VOXELS];
        int[] grid = new int[(TILE + 2) * (TILE + 2)];
        Map<TileKey, int[]> nodeOf = new HashMap<>();
        List<long[]> counts = new ArrayList<>();        // per node: {voxels, anchored, order, lo x y z, hi x y z}
        List<double[]> sums = new ArrayList<>();
        List<TreeMap<Integer, Integer>> materials = new ArrayList<>();
        int rank = 0;
        for (Map.Entry<TileKey, TileVoxels> entry : tiles.entrySet()) {
            TileKey key = entry.getKey();
            TileVoxels tile = entry.getValue();
            int[] idx = tile.idx;
            for (int bit : idx) {
                labelAt[bit] = -1;
            }
            int base = counts.size();
            int[] node = new int[idx.length];
            boolean[] near = reader.nearMarks(key);
            boolean[] below = null, above = null;
            // Tiles count from the bottom of the world; boxes and centres are block coordinates.
            int originX = key.tx * TILE, originY = key.ty * TILE + yMin, originZ = key.tz * TILE;
            int local = 0;
            for (int bit : idx) {
                if (labelAt[bit] != -1) {
                    continue;
                }
                // A new group: everything reachable from its lowest voxel through touching voxels.
                int label = ++local;
                int top = 0;
                stack[top++] = bit;
                labelAt[bit] = label;
                while (top > 0) {
                    int at = stack[--top];
                    int x = at >> 12, y = (at >> 6) & 63, z = at & 63;
                    for (int nx = Math.max(x - 1, 0); nx <= Math.min(x + 1, TILE - 1); nx++) {
                        for (int ny = Math.max(y - 1, 0); ny <= Math.min(y + 1, TILE - 1); ny++) {
                            for (int nz = Math.max(z - 1, 0); nz <= Math.min(z + 1, TILE - 1); nz++) {
                                int neighbour = ((nx << 6) | ny) << 6 | nz;
                                if (labelAt[neighbour] == -1) {
                                    labelAt[neighbour] = label;
                                    stack[top++] = neighbour;
                                }
                            }
                        }
                    }
                }
                counts.add(new long[]{0, 0, (long) rank * VOXELS + bit, Integer.MAX_VALUE, Integer.MAX_VALUE,
                        Integer.MAX_VALUE, Integer.MIN_VALUE, Integer.MIN_VALUE, Integer.MIN_VALUE});
                sums.add(new double[3]);
                materials.add(tile.kinds == null ? null : new TreeMap<>());
            }
            for (int k = 0; k < idx.length; k++) {
                int bit = idx[k];
                int x = bit >> 12, y = (bit >> 6) & 63, z = bit & 63;
                int id = base + labelAt[bit] - 1;
                node[k] = id;
                long[] count = counts.get(id);
                count[0]++;
                boolean anchor = near[x * TILE + z] || (tile.rare != null && tile.rare.get(bit));
                if (!anchor && y == 0) {
                    if (below == null) {
                        below = reader.nearMarks(new TileKey(key.tx, key.ty - 1, key.tz));
                    }
                    anchor = below[x * TILE + z];
                }
                if (!anchor && y == TILE - 1) {
                    if (above == null) {
                        above = reader.nearMarks(new TileKey(key.tx, key.ty + 1, key.tz));
                    }
                    anchor = above[x * TILE + z];
                }
                if (anchor) {
                    count[1] = 1;
                }
                count[3] = Math.min(count[3], originX + x);
                count[4] = Math.min(count[4], originY + y);
                count[5] = Math.min(count[5], originZ + z);
                count[6] = Math.max(count[6], originX + x);
                count[7] = Math.max(count[7], originY + y);
                count[8] = Math.max(count[8], originZ + z);
                double[] sum = sums.get(id);
                sum[0] += originX + x;
                sum[1] += originY + y;
                sum[2] += originZ + z;
                if (tile.kinds != null) {
                    materials.get(id).merge(tile.kinds[k], 1, Integer::sum);
                }
            }
            for (int bit : idx) {
                labelAt[bit] = 0;
            }
            nodeOf.put(key, node);
            rank++;
        }

        int nodes = counts.size();
        int[] parent = new int[nodes];
        for (int i = 0; i < nodes; i++) {
            parent[i] = i;
        }
        for (Map.Entry<TileKey, TileVoxels> entry : tiles.entrySet()) {
            TileVoxels a = entry.getValue();
            if (a.edge().length == 0) {
                continue;
            }
            for (int[] offset : FORWARD_OFFSETS) {
                TileKey otherKey = entry.getKey().plus(offset);
                TileVoxels b = tiles.get(otherKey);
                if (b == null) {
                    continue;
                }
                touching(a, nodeOf.get(entry.getKey()), b, nodeOf.get(otherKey), offset, grid, (first, second) -> {
                    int ra = find(parent, first), rb = find(parent, second);
                    if (ra != rb) {
                        parent[Math.max(ra, rb)] = Math.min(ra, rb);
                    }
                    return false;
                });
            }
        }

        Map<Integer, Component> byRoot = new LinkedHashMap<>();
        Component[] componentOf = new Component[nodes];
        for (int id = 0; id < nodes; id++) {
            Component component = byRoot.computeIfAbsent(find(parent, id), root -> new Component());
            componentOf[id] = component;
            long[] count = counts.get(id);
            component.voxels += count[0];
            component.anchored |= count[1] != 0;
            component.order = Math.min(component.order, count[2]);
            for (int axis = 0; axis < 3; axis++) {
                component.lo[axis] = (int) Math.min(component.lo[axis], count[3 + axis]);
                component.hi[axis] = (int) Math.max(component.hi[axis], count[6 + axis]);
                component.sum[axis] += sums.get(id)[axis];
            }
            if (materials.get(id) != null) {
                for (Map.Entry<Integer, Integer> material : materials.get(id).entrySet()) {
                    component.materials.merge(material.getKey(), material.getValue(), Integer::sum);
                }
            }
        }
        for (Map.Entry<TileKey, TileVoxels> entry : tiles.entrySet()) {
            int[] idx = entry.getValue().idx;
            int[] node = nodeOf.get(entry.getKey());
            Map<Component, int[]> sizes = new LinkedHashMap<>();
            for (int k = 0; k < idx.length; k++) {
                sizes.computeIfAbsent(componentOf[node[k]], c -> new int[1])[0]++;
            }
            Map<Component, int[]> filled = new HashMap<>();
            for (Map.Entry<Component, int[]> size : sizes.entrySet()) {
                int[] part = new int[size.getValue()[0]];
                size.getKey().parts.put(entry.getKey(), part);
                filled.put(size.getKey(), new int[1]);
            }
            for (int k = 0; k < idx.length; k++) {
                Component component = componentOf[node[k]];
                component.parts.get(entry.getKey())[filled.get(component)[0]++] = idx[k];
            }
        }
        List<Component> components = new ArrayList<>(byRoot.values());
        components.sort((a, b) -> Long.compare(a.order, b.order));
        return components;
    }

    /**
     * Rebuilds the objects of a world from its tiles: all of them, or those {@code tiles} can
     * touch, which are the tiles themselves, their neighbours, every tile of an object that
     * reaches into them, and whatever further tiles the new groups run into.
     *
     * @param tiles     the tiles that changed, or null for the whole world
     * @param now       unix seconds, for the objects that are new or changed
     * @param minVoxels the fewest voxels an object has
     */
    public static Result regroup(Connection connection, int worldId, Collection<TileKey> tiles, long now,
                                 int minVoxels) throws SQLException {
        Reader reader = new Reader(connection, worldId);
        int[] grid = new int[(TILE + 2) * (TILE + 2)];
        Set<TileKey> scope = new HashSet<>();
        Set<Long> oldIds = new TreeSet<>();
        if (tiles == null) {
            scope.addAll(reader.allKeys());
            try (PreparedStatement statement = connection.prepareStatement("SELECT id FROM object WHERE world_id = ?")) {
                statement.setInt(1, worldId);
                try (ResultSet rows = statement.executeQuery()) {
                    while (rows.next()) {
                        oldIds.add(rows.getLong(1));
                    }
                }
            }
        } else {
            Set<TileKey> frontier = new HashSet<>();
            for (TileKey key : tiles) {
                frontier.add(key);
                for (int[] offset : ALL_OFFSETS) {
                    frontier.add(key.plus(offset));
                }
            }
            Set<TileKey> checked = new HashSet<>();
            // Grow the scope until it is closed: every tile of every object that reaches into it,
            // and every tile holding voxels that touch a voxel inside it.
            while (!frontier.isEmpty()) {
                scope.addAll(frontier);
                Set<Long> found = new TreeSet<>();
                try (PreparedStatement statement = connection.prepareStatement(
                        "SELECT object_id FROM object_part WHERE world_id = ? AND tx = ? AND ty = ? AND tz = ?")) {
                    for (TileKey key : frontier) {
                        statement.setInt(1, worldId);
                        statement.setInt(2, key.tx);
                        statement.setInt(3, key.ty);
                        statement.setInt(4, key.tz);
                        try (ResultSet rows = statement.executeQuery()) {
                            while (rows.next()) {
                                found.add(rows.getLong(1));
                            }
                        }
                    }
                }
                found.removeAll(oldIds);
                oldIds.addAll(found);
                frontier = new HashSet<>();
                try (PreparedStatement statement = connection.prepareStatement(
                        "SELECT tx, ty, tz FROM object_part WHERE object_id = ?")) {
                    for (long id : found) {
                        statement.setLong(1, id);
                        try (ResultSet rows = statement.executeQuery()) {
                            while (rows.next()) {
                                TileKey key = new TileKey(rows.getInt(1), rows.getInt(2), rows.getInt(3));
                                if (!scope.contains(key)) {
                                    frontier.add(key);
                                }
                            }
                        }
                    }
                }
                if (!frontier.isEmpty()) {
                    continue;
                }
                for (TileKey key : new ArrayList<>(scope)) {
                    if (!checked.add(key)) {
                        continue;
                    }
                    TileVoxels inside = reader.voxels(key);
                    if (inside == null || inside.edge().length == 0) {
                        continue;
                    }
                    for (int[] offset : ALL_OFFSETS) {
                        TileKey other = key.plus(offset);
                        if (scope.contains(other) || frontier.contains(other)) {
                            continue;
                        }
                        TileVoxels outside = reader.voxels(other);
                        if (outside != null && touching(inside, null, outside, null, offset, grid, (a, b) -> true)) {
                            frontier.add(other);
                        }
                    }
                }
            }
        }

        TreeMap<TileKey, TileVoxels> present = new TreeMap<>();
        for (TileKey key : scope) {
            TileVoxels voxels = reader.voxels(key);
            if (voxels != null) {
                present.put(key, voxels);
            }
        }
        int yMin = -64;
        try (PreparedStatement statement = connection.prepareStatement("SELECT y_min FROM world WHERE id = ?")) {
            statement.setInt(1, worldId);
            try (ResultSet rows = statement.executeQuery()) {
                if (rows.next()) {
                    yMin = rows.getInt(1);
                }
            }
        }
        List<Component> components = new ArrayList<>();
        for (Component component : group(present, reader, yMin)) {
            if (component.anchored && component.voxels >= minVoxels) {
                components.add(component);
            }
        }

        // Which earlier object does each group continue? The one it shares most voxels with.
        Map<Long, long[]> oldRows = new HashMap<>();   // id -> {voxels, first_seen, updated_at}
        try (PreparedStatement statement = connection.prepareStatement(
                "SELECT voxels, first_seen, updated_at FROM object WHERE id = ?")) {
            for (long id : oldIds) {
                statement.setLong(1, id);
                try (ResultSet rows = statement.executeQuery()) {
                    if (rows.next()) {
                        oldRows.put(id, new long[]{rows.getLong(1), rows.getLong(2), rows.getLong(3)});
                    }
                }
            }
        }
        Map<Long, long[]> shared = new HashMap<>();   // (group << 32 | slot) -> {group, old id, voxels}
        if (!oldRows.isEmpty()) {
            Map<TileKey, List<Integer>> groupsIn = new HashMap<>();
            for (int number = 0; number < components.size(); number++) {
                for (TileKey key : components.get(number).parts.keySet()) {
                    groupsIn.computeIfAbsent(key, k -> new ArrayList<>()).add(number);
                }
            }
            int[] owner = new int[VOXELS];
            Map<Long, Map<Integer, long[]>> totals = new HashMap<>();
            try (PreparedStatement statement = connection.prepareStatement(
                    "SELECT object_id, mask FROM object_part WHERE world_id = ? AND tx = ? AND ty = ? AND tz = ?")) {
                for (Map.Entry<TileKey, List<Integer>> entry : groupsIn.entrySet()) {
                    TileKey key = entry.getKey();
                    Arrays.fill(owner, -1);
                    for (int number : entry.getValue()) {
                        for (int bit : components.get(number).parts.get(key)) {
                            owner[bit] = number;
                        }
                    }
                    statement.setInt(1, worldId);
                    statement.setInt(2, key.tx);
                    statement.setInt(3, key.ty);
                    statement.setInt(4, key.tz);
                    try (ResultSet rows = statement.executeQuery()) {
                        while (rows.next()) {
                            long oldId = rows.getLong(1);
                            BitSet mask = MaskCodec.decodeBits(rows.getBytes(2));
                            Map<Integer, long[]> perGroup = totals.computeIfAbsent(oldId, id -> new HashMap<>());
                            for (int bit = mask.nextSetBit(0); bit >= 0 && bit < VOXELS; bit = mask.nextSetBit(bit + 1)) {
                                if (owner[bit] >= 0) {
                                    perGroup.computeIfAbsent(owner[bit], n -> new long[1])[0]++;
                                }
                            }
                        }
                    }
                }
            }
            long slot = 0;
            for (Map.Entry<Long, Map<Integer, long[]>> entry : totals.entrySet()) {
                for (Map.Entry<Integer, long[]> perGroup : entry.getValue().entrySet()) {
                    shared.put(slot++, new long[]{perGroup.getKey(), entry.getKey(), perGroup.getValue()[0]});
                }
            }
        }
        List<long[]> ranked = new ArrayList<>(shared.values());
        ranked.sort((a, b) -> a[2] != b[2] ? Long.compare(b[2], a[2])
                : a[0] != b[0] ? Long.compare(a[0], b[0]) : Long.compare(a[1], b[1]));
        Map<Integer, Long> assigned = new HashMap<>();
        Set<Long> taken = new HashSet<>();
        Set<Long> unchanged = new HashSet<>();
        for (long[] entry : ranked) {
            int number = (int) entry[0];
            long oldId = entry[1];
            if (assigned.containsKey(number) || taken.contains(oldId) || !oldRows.containsKey(oldId)) {
                continue;
            }
            assigned.put(number, oldId);
            taken.add(oldId);
            if (entry[2] == components.get(number).voxels && entry[2] == oldRows.get(oldId)[0]) {
                unchanged.add(oldId);
            }
        }

        long nextId;
        try (Statement statement = connection.createStatement();
             ResultSet rows = statement.executeQuery("SELECT COALESCE(MAX(id), 0) FROM object")) {
            rows.next();
            nextId = rows.getLong(1) + 1;
        }
        int removed = 0;
        try (PreparedStatement parts = connection.prepareStatement("DELETE FROM object_part WHERE object_id = ?");
             PreparedStatement materials = connection.prepareStatement("DELETE FROM object_material WHERE object_id = ?");
             PreparedStatement objects = connection.prepareStatement("DELETE FROM object WHERE id = ?");
             PreparedStatement authors = connection.prepareStatement("DELETE FROM object_author WHERE object_id = ?")) {
            for (long id : oldIds) {
                parts.setLong(1, id);
                parts.executeUpdate();
                materials.setLong(1, id);
                materials.executeUpdate();
                if (!taken.contains(id)) {
                    objects.setLong(1, id);
                    objects.executeUpdate();
                    removed++;
                }
                // Who built an object is worked out from its voxels, so it is forgotten with them:
                // for an object that is gone, and for one that changed.
                if (!unchanged.contains(id)) {
                    authors.setLong(1, id);
                    authors.executeUpdate();
                }
            }
        }

        int created = 0;
        try (PreparedStatement object = connection.prepareStatement(
                "INSERT INTO object (id, world_id, voxels, tiles, min_x, min_y, min_z, max_x, max_y, max_z, cx, cy, cz,"
                        + " first_seen, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                        + " ON CONFLICT(id) DO UPDATE SET voxels = excluded.voxels, tiles = excluded.tiles,"
                        + " min_x = excluded.min_x, min_y = excluded.min_y, min_z = excluded.min_z,"
                        + " max_x = excluded.max_x, max_y = excluded.max_y, max_z = excluded.max_z,"
                        + " cx = excluded.cx, cy = excluded.cy, cz = excluded.cz, updated_at = excluded.updated_at");
             PreparedStatement part = connection.prepareStatement(
                     "INSERT INTO object_part (object_id, world_id, tx, ty, tz, voxels, mask) VALUES (?, ?, ?, ?, ?, ?, ?)");
             PreparedStatement material = connection.prepareStatement(
                     "INSERT INTO object_material (object_id, material_id, voxels) VALUES (?, ?, ?)")) {
            for (int number = 0; number < components.size(); number++) {
                Component component = components.get(number);
                Long kept = assigned.get(number);
                long id, firstSeen, updatedAt;
                if (kept == null) {
                    id = nextId++;
                    created++;
                    firstSeen = updatedAt = now;
                } else {
                    id = kept;
                    firstSeen = oldRows.get(id)[1];
                    updatedAt = unchanged.contains(id) ? oldRows.get(id)[2] : now;
                }
                object.setLong(1, id);
                object.setInt(2, worldId);
                object.setLong(3, component.voxels);
                object.setInt(4, component.parts.size());
                for (int axis = 0; axis < 3; axis++) {
                    object.setInt(5 + axis, component.lo[axis]);
                    object.setInt(8 + axis, component.hi[axis]);
                    object.setDouble(11 + axis, component.sum[axis] / component.voxels);
                }
                object.setLong(14, firstSeen);
                object.setLong(15, updatedAt);
                object.executeUpdate();
                for (Map.Entry<TileKey, int[]> entry : component.parts.entrySet()) {
                    BitSet mask = new BitSet(VOXELS);
                    for (int bit : entry.getValue()) {
                        mask.set(bit);
                    }
                    part.setLong(1, id);
                    part.setInt(2, worldId);
                    part.setInt(3, entry.getKey().tx);
                    part.setInt(4, entry.getKey().ty);
                    part.setInt(5, entry.getKey().tz);
                    part.setInt(6, entry.getValue().length);
                    part.setBytes(7, MaskCodec.encodeBits(mask, VOXELS));
                    part.addBatch();
                }
                part.executeBatch();
                // The most frequent materials; among equals, those met first.
                List<Map.Entry<Integer, Integer>> most = new ArrayList<>(component.materials.entrySet());
                most.sort((a, b) -> Integer.compare(b.getValue(), a.getValue()));
                for (Map.Entry<Integer, Integer> entry : most.subList(0, Math.min(most.size(), MAX_MATERIALS_PER_OBJECT))) {
                    material.setLong(1, id);
                    material.setInt(2, entry.getKey());
                    material.setInt(3, entry.getValue());
                    material.addBatch();
                }
                material.executeBatch();
            }
        }
        return new Result(components.size(), taken.size(), created, removed, scope.size());
    }
}
