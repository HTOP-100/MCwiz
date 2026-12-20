package com.mcwiz.query;

import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * Reads the parameters of a lookup, written the way CoreProtect's are: {@code key:value} pairs in
 * any order.
 *
 * <pre>
 *   r:&lt;blocks&gt; | r:#global     radius around you, or every world
 *   w:&lt;world&gt;                  another world than the one you stand in
 *   min:&lt;n&gt;  max:&lt;n&gt;           size in blocks; size:&lt;a&gt;..&lt;b&gt; sets both
 *   y:&lt;a&gt;..&lt;b&gt; | y:&gt;a | y:&lt;b    height of the build's centre
 *   b:&lt;block,...&gt;              holds one of these blocks (#redstone and *brick* work too)
 *   e:&lt;block,...&gt;              holds none of these
 *   t:&lt;time&gt;                   changed within this time: 7d, 12h, 2w3d
 *   u:&lt;player,...&gt;             built by one of these players (needs a block log)
 *   sort:size|dist|new|old|id
 *   #count                     only count the matches
 *   #all                       include builds under the default minimum size
 *   &lt;number&gt;                   page
 * </pre>
 */
public final class LookupParser {
    /** Thrown with a message meant for the person who typed the command. */
    public static final class ParseException extends Exception {
        public ParseException(String message) {
            super(message);
        }
    }

    private LookupParser() {
    }

    public static LookupQuery parse(String[] args) throws ParseException {
        return parse(Arrays.asList(args));
    }

    public static LookupQuery parse(List<String> args) throws ParseException {
        LookupQuery query = new LookupQuery();
        for (String raw : args) {
            String arg = raw.trim();
            if (arg.isEmpty()) {
                continue;
            }
            if (arg.startsWith("#")) {
                flag(query, arg.substring(1).toLowerCase(Locale.ROOT));
                continue;
            }
            int colon = arg.indexOf(':');
            if (colon < 0) {
                query.page = positive(arg, "page");
                continue;
            }
            String key = arg.substring(0, colon).toLowerCase(Locale.ROOT);
            String value = arg.substring(colon + 1);
            if (value.isEmpty()) {
                throw new ParseException("'" + key + ":' needs a value");
            }
            switch (key) {
                case "r":
                case "radius":
                    radius(query, value);
                    break;
                case "w":
                case "world":
                    query.world = value;
                    break;
                case "min":
                    query.minBlocks = nonNegative(value, "min");
                    break;
                case "max":
                    query.maxBlocks = nonNegative(value, "max");
                    break;
                case "size":
                case "s":
                    size(query, value);
                    break;
                case "y":
                    height(query, value);
                    break;
                case "b":
                case "i":
                case "blocks":
                case "include":
                    names(query.include, value);
                    break;
                case "e":
                case "exclude":
                    names(query.exclude, value);
                    break;
                case "t":
                case "time":
                    try {
                        query.withinSeconds = TimeSpan.parseSeconds(value);
                    } catch (IllegalArgumentException e) {
                        throw new ParseException(e.getMessage());
                    }
                    break;
                case "u":
                case "user":
                case "users":
                    for (String name : value.split(",")) {
                        if (!name.isEmpty()) {
                            query.users.add(name);
                        }
                    }
                    break;
                case "sort":
                    sort(query, value);
                    break;
                case "page":
                case "p":
                    query.page = positive(value, "page");
                    break;
                default:
                    throw new ParseException("Unknown parameter '" + key + ":'. Try /mcwiz help lookup");
            }
        }
        if (query.minBlocks != null && query.maxBlocks != null && query.minBlocks > query.maxBlocks) {
            throw new ParseException("min:" + query.minBlocks + " is larger than max:" + query.maxBlocks);
        }
        if (query.minY != null && query.maxY != null && query.minY > query.maxY) {
            throw new ParseException("The lower height is above the upper one");
        }
        return query;
    }

    private static void flag(LookupQuery query, String flag) throws ParseException {
        switch (flag) {
            case "count":
                query.countOnly = true;
                break;
            case "all":
                if (query.minBlocks == null) {
                    query.minBlocks = 0;
                }
                break;
            case "global":
                query.global = true;
                query.radius = null;
                break;
            default:
                throw new ParseException("Unknown flag '#" + flag + "'. Flags are #count, #all and #global");
        }
    }

    private static void radius(LookupQuery query, String value) throws ParseException {
        String lower = value.toLowerCase(Locale.ROOT);
        if (lower.equals("#global") || lower.equals("global")) {
            query.global = true;
            query.radius = null;
        } else if (lower.equals("#world") || lower.equals("world")) {
            query.global = false;
            query.radius = null;
        } else {
            query.global = false;
            query.radius = positive(value, "r");
        }
    }

    private static void size(LookupQuery query, String value) throws ParseException {
        if (value.contains("..")) {
            String[] ends = value.split("\\.\\.", -1);
            if (!ends[0].isEmpty()) {
                query.minBlocks = nonNegative(ends[0], "size");
            }
            if (ends.length > 1 && !ends[1].isEmpty()) {
                query.maxBlocks = nonNegative(ends[1], "size");
            }
        } else if (value.startsWith(">=")) {
            query.minBlocks = nonNegative(value.substring(2), "size");
        } else if (value.startsWith(">")) {
            query.minBlocks = nonNegative(value.substring(1), "size") + 1;
        } else if (value.startsWith("<=")) {
            query.maxBlocks = nonNegative(value.substring(2), "size");
        } else if (value.startsWith("<")) {
            query.maxBlocks = Math.max(nonNegative(value.substring(1), "size") - 1, 0);
        } else {
            query.minBlocks = nonNegative(value, "size");
        }
    }

    private static void height(LookupQuery query, String value) throws ParseException {
        try {
            if (value.contains("..")) {
                String[] ends = value.split("\\.\\.", -1);
                query.minY = ends[0].isEmpty() ? null : Double.valueOf(ends[0]);
                query.maxY = ends.length < 2 || ends[1].isEmpty() ? null : Double.valueOf(ends[1]);
            } else if (value.startsWith(">=") || value.startsWith(">")) {
                query.minY = Double.valueOf(value.substring(value.startsWith(">=") ? 2 : 1));
            } else if (value.startsWith("<=") || value.startsWith("<")) {
                query.maxY = Double.valueOf(value.substring(value.startsWith("<=") ? 2 : 1));
            } else {
                // A single height means "around here": the layer and eight blocks either way.
                double centre = Double.parseDouble(value);
                query.minY = centre - 8;
                query.maxY = centre + 8;
            }
        } catch (NumberFormatException e) {
            throw new ParseException("y: takes heights such as y:-64..0, y:>100 or y:<0, not '" + value + "'");
        }
    }

    private static void names(List<String> into, String value) {
        for (String name : value.split(",")) {
            String cleaned = name.trim().toLowerCase(Locale.ROOT);
            if (cleaned.startsWith("minecraft:")) {
                cleaned = cleaned.substring("minecraft:".length());
            }
            if (!cleaned.isEmpty()) {
                into.add(cleaned);
            }
        }
    }

    private static void sort(LookupQuery query, String value) throws ParseException {
        String lower = value.toLowerCase(Locale.ROOT);
        String field = lower;
        Boolean explicitAsc = null;
        int colon = lower.indexOf(':');
        if (colon >= 0) {
            field = lower.substring(0, colon);
            String dir = lower.substring(colon + 1);
            if (dir.equals("asc")) {
                explicitAsc = Boolean.TRUE;
            } else if (dir.equals("desc")) {
                explicitAsc = Boolean.FALSE;
            } else {
                throw new ParseException("sort: direction must be :asc or :desc, not ':" + dir + "'");
            }
        }
        LookupQuery.Sort sort;
        Boolean aliasAsc = null;
        switch (field) {
            case "size":
            case "big":
            case "largest":
                sort = LookupQuery.Sort.SIZE;
                break;
            case "small":
            case "smallest":
                sort = LookupQuery.Sort.SIZE;
                aliasAsc = Boolean.TRUE;
                break;
            case "dist":
            case "distance":
            case "near":
                sort = LookupQuery.Sort.DISTANCE;
                break;
            case "far":
            case "farthest":
                sort = LookupQuery.Sort.DISTANCE;
                aliasAsc = Boolean.FALSE;
                break;
            case "new":
            case "newest":
            case "recent":
                sort = LookupQuery.Sort.NEWEST;
                break;
            case "old":
            case "oldest":
                sort = LookupQuery.Sort.OLDEST;
                break;
            case "id":
                sort = LookupQuery.Sort.ID;
                break;
            default:
                throw new ParseException("sort: takes size, dist, new, old or id (optionally :asc or :desc), not '" + value + "'");
        }
        query.sort = sort;
        Boolean chosen = explicitAsc != null ? explicitAsc : aliasAsc;
        query.sortAscending = (chosen != null && chosen != LookupQuery.defaultAscending(sort)) ? chosen : null;
    }

    private static int positive(String value, String what) throws ParseException {
        int number = nonNegative(value, what);
        if (number < 1) {
            throw new ParseException(what + " must be at least 1");
        }
        return number;
    }

    private static int nonNegative(String value, String what) throws ParseException {
        try {
            int number = Integer.parseInt(value.replace("_", "").replace(",", ""));
            if (number < 0) {
                throw new ParseException(what + " cannot be negative");
            }
            return number;
        } catch (NumberFormatException e) {
            throw new ParseException("'" + value + "' is not a number (" + what + ")");
        }
    }
}
