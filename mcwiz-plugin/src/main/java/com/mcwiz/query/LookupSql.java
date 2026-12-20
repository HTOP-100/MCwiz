package com.mcwiz.query;

import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * A lookup as SQL over the tables of the index.
 *
 * <p>Size, height, and time are columns of {@code object}. A radius is measured from the sender
 * to the nearest point of the object's box, so a build somebody stands inside is at distance 0
 * however large it is. Blocks and players are looked up in {@code object_material} and
 * {@code object_author}.
 */
public final class LookupSql {
    /** What a query is run against: where the sender is and what its block names mean in this index. */
    public static final class Scope {
        /** The sender's world, or the one named with {@code w:}; null when neither is known. */
        public Integer worldId;
        /** The sender's place, or null for the console. */
        public Double x;
        public Double z;
        public long now;
        /** Smallest object shown when the query names no size. */
        public int defaultMinBlocks;
        /** Material ids of the {@code b:} names, or null when none were given. */
        public Set<Integer> include;
        public Set<Integer> exclude;
    }

    public final String where;
    public final String orderBy;
    public final List<Object> whereParams = new ArrayList<>();
    public final List<Object> orderParams = new ArrayList<>();
    public final LookupQuery.Sort sort;

    private LookupSql(String where, String orderBy, LookupQuery.Sort sort) {
        this.where = where;
        this.orderBy = orderBy;
        this.sort = sort;
    }

    /**
     * @throws IllegalArgumentException with a message for the sender when the query cannot be run
     *                                  from where it was asked (a radius from the console, for one)
     */
    public static LookupSql build(LookupQuery query, Scope scope) {
        List<String> conditions = new ArrayList<>();
        List<Object> params = new ArrayList<>();
        boolean placed = scope.x != null && scope.z != null;

        if (!query.global) {
            if (scope.worldId == null) {
                throw new IllegalArgumentException("Name a world with w:<world>, or use r:#global");
            }
            conditions.add("o.world_id = ?");
            params.add(scope.worldId);
        }
        if (query.radius != null) {
            if (!placed || query.global) {
                throw new IllegalArgumentException("A radius needs a player to measure from");
            }
            int r = query.radius;
            // The box test lets the index on the centre do the first cut; the distance test is exact.
            conditions.add("o.max_x >= ? AND o.min_x <= ? AND o.max_z >= ? AND o.min_z <= ?");
            params.add(scope.x - r);
            params.add(scope.x + r);
            params.add(scope.z - r);
            params.add(scope.z + r);
            conditions.add("(" + squaredDistance() + ") <= ?");
            addDistanceParams(params, scope);
            params.add((double) r * r);
        }
        // Small things are left out by default, but not for somebody who asks for small things.
        int minBlocks = query.minBlocks != null ? query.minBlocks
                : (query.maxBlocks != null && query.maxBlocks < scope.defaultMinBlocks ? 0 : scope.defaultMinBlocks);
        if (minBlocks > 0) {
            conditions.add("o.voxels >= ?");
            params.add(minBlocks);
        }
        if (query.maxBlocks != null) {
            conditions.add("o.voxels <= ?");
            params.add(query.maxBlocks);
        }
        if (query.minY != null) {
            conditions.add("o.cy >= ?");
            params.add(query.minY);
        }
        if (query.maxY != null) {
            conditions.add("o.cy <= ?");
            params.add(query.maxY);
        }
        if (scope.include != null) {
            conditions.add(scope.include.isEmpty() ? "0" : "EXISTS (SELECT 1 FROM object_material m"
                    + " WHERE m.object_id = o.id AND m.material_id IN (" + marks(scope.include, params) + "))");
        }
        if (scope.exclude != null && !scope.exclude.isEmpty()) {
            conditions.add("NOT EXISTS (SELECT 1 FROM object_material m"
                    + " WHERE m.object_id = o.id AND m.material_id IN (" + marks(scope.exclude, params) + "))");
        }
        if (query.withinSeconds != null) {
            conditions.add("o.updated_at >= ?");
            params.add(scope.now - query.withinSeconds);
        }
        if (!query.users.isEmpty()) {
            List<String> lowered = new ArrayList<>();
            for (String user : query.users) {
                lowered.add(user.toLowerCase(Locale.ROOT));
            }
            conditions.add("EXISTS (SELECT 1 FROM object_author a WHERE a.object_id = o.id AND lower(a.user) IN ("
                    + marks(lowered, params) + "))");
        }

        LookupQuery.Sort sort = query.sort != null ? query.sort
                : (placed && !query.global ? LookupQuery.Sort.DISTANCE : LookupQuery.Sort.SIZE);
        boolean asc = query.effectiveSortAscending(sort);
        String orderBy;
        List<Object> orderParams = new ArrayList<>();
        switch (sort) {
            case DISTANCE:
                if (!placed || query.global) {
                    throw new IllegalArgumentException("sort:dist needs a player to measure from");
                }
                orderBy = "(" + squaredDistance() + ")" + (asc ? "" : " DESC") + ", o.voxels DESC, o.id";
                addDistanceParams(orderParams, scope);
                break;
            case NEWEST:
            case OLDEST:
                orderBy = "o.updated_at" + (asc ? " ASC" : " DESC") + ", o.voxels DESC, o.id";
                break;
            case ID:
                orderBy = asc ? "o.id ASC" : "o.id DESC";
                break;
            default:
                orderBy = "o.voxels" + (asc ? " ASC" : " DESC") + ", o.id";
                break;
        }
        LookupSql sql = new LookupSql(conditions.isEmpty() ? "1" : String.join(" AND ", conditions), orderBy, sort);
        sql.whereParams.addAll(params);
        sql.orderParams.addAll(orderParams);
        return sql;
    }

    /** Squared horizontal distance from a point to an object's box; eight parameters, x four times, then z. */
    private static String squaredDistance() {
        String dx = "max(o.min_x - ?, 0, ? - o.max_x - 1)";
        String dz = "max(o.min_z - ?, 0, ? - o.max_z - 1)";
        return dx + " * " + dx + " + " + dz + " * " + dz;
    }

    private static void addDistanceParams(List<Object> params, Scope scope) {
        for (int i = 0; i < 4; i++) {
            params.add(scope.x);
        }
        for (int i = 0; i < 4; i++) {
            params.add(scope.z);
        }
    }

    private static String marks(Collection<?> values, List<Object> params) {
        StringBuilder out = new StringBuilder();
        for (Object value : values) {
            out.append(out.length() == 0 ? "?" : ", ?");
            params.add(value);
        }
        return out.toString();
    }
}
