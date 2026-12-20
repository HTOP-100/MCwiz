package com.mcwiz.query;

import java.util.ArrayList;
import java.util.List;

/**
 * What a {@code /mcwiz lookup} asks for, as typed. Nothing here knows the index: names of blocks
 * and worlds are resolved when the query is run.
 */
public final class LookupQuery {
    public enum Sort {
        /** Nearest first; needs a place to measure from. */
        DISTANCE,
        /** Largest first. */
        SIZE,
        /** Most recently changed first. */
        NEWEST,
        /** Longest unchanged first. */
        OLDEST,
        ID
    }

    /** Radius in blocks around the sender, or null for no limit. */
    public Integer radius;
    /** {@code r:#global}: every world. */
    public boolean global;
    /** {@code w:<name>}, or null for the sender's world. */
    public String world;
    public Integer minBlocks;
    public Integer maxBlocks;
    /** Bounds on the height of the object's centre. */
    public Double minY;
    public Double maxY;
    /** The object must hold one of these blocks. */
    public final List<String> include = new ArrayList<>();
    /** The object must hold none of these blocks. */
    public final List<String> exclude = new ArrayList<>();
    /** Only objects that changed within this many seconds. */
    public Long withinSeconds;
    /** Only objects one of these players built on. */
    public final List<String> users = new ArrayList<>();
    /** Null means: nearest first for a player, largest first for the console. */
    public Sort sort;
    public boolean countOnly;
    public int page = 1;

    /** The query as a line of parameters, to show above the results. */
    public String describe() {
        List<String> parts = new ArrayList<>();
        if (global) {
            parts.add("r:#global");
        } else if (radius != null) {
            parts.add("r:" + radius);
        }
        if (world != null) {
            parts.add("w:" + world);
        }
        if (minBlocks != null) {
            parts.add("min:" + minBlocks);
        }
        if (maxBlocks != null) {
            parts.add("max:" + maxBlocks);
        }
        if (minY != null || maxY != null) {
            parts.add("y:" + (minY == null ? "" : trim(minY)) + ".." + (maxY == null ? "" : trim(maxY)));
        }
        if (!include.isEmpty()) {
            parts.add("b:" + String.join(",", include));
        }
        if (!exclude.isEmpty()) {
            parts.add("e:" + String.join(",", exclude));
        }
        if (withinSeconds != null) {
            parts.add("t:" + TimeSpan.describe(withinSeconds).replace(" ", ""));
        }
        if (!users.isEmpty()) {
            parts.add("u:" + String.join(",", users));
        }
        if (sort != null) {
            parts.add("sort:" + sort.name().toLowerCase());
        }
        return String.join(" ", parts);
    }

    private static String trim(double value) {
        return value == Math.rint(value) ? Long.toString((long) value) : Double.toString(value);
    }
}
