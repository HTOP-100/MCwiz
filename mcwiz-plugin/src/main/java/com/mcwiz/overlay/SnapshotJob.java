package com.mcwiz.overlay;

import com.mcwiz.index.IndexStore;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.function.Supplier;

/**
 * Builds what a viewer is sent about the index around it: a snapshot ({@code INDEX_BEGIN}, {@code INDEX_ROWS},
 * {@code INDEX_END}), after a {@code WELCOME} when the viewer is greeted, and a {@code NOTICE} when there is nothing
 * to show and the viewer should know why.
 *
 * <p>A snapshot lists every part of the viewer's world whose tile lies within the radius of the viewer, measured
 * horizontally to the tile's square, of objects of at least the configured size; the nearest tiles first, and no
 * more than the configured number. It is read with one query over the rectangle of tile columns around the viewer
 * ({@link IndexStore#partsInArea}); the rows outside the circle are dropped here.
 *
 * <p>A {@link Kind#REFRESH} only asks whether the area changed: it compares a fingerprint of the area with the one
 * of the last snapshot, and when that differs, the rows themselves; nothing is sent unless they changed.
 *
 * <p>Runs on the thread that owns the index connection; the messages it returns are sent on the server thread.
 */
public final class SnapshotJob {
    /** What a viewer is due, weakest first: a later want of a stronger kind takes the place of a weaker one. */
    public enum Kind {
        NONE,
        /** A new snapshot if the index changed in the area of the last one. */
        REFRESH,
        /** A new snapshot around the viewer's position. */
        SNAPSHOT,
        /** {@code WELCOME} and a new snapshot: the viewer said {@code HELLO}, changed worlds, or the index was reopened. */
        ANNOUNCE;

        public Kind max(Kind other) {
            return compareTo(other) >= 0 ? this : other;
        }
    }

    /**
     * One job.
     *
     * @param sequence        the number of the snapshot, for its three kinds of message
     * @param world           the name of the viewer's world
     * @param fallbackYMin    the lowest Y of the world as the server knows it, for a world the index does not hold
     * @param worldKnown      whether the index held the world at the last snapshot, null before the first
     * @param lastFingerprint the fingerprint of the area at the last snapshot, null for none
     * @param lastHash        {@link #contentHash} of the rows of the last snapshot sent
     */
    public record Request(int sequence, Kind kind, String world, int fallbackYMin, double x, double y, double z,
                          int radius, OverlaySettings settings, Boolean worldKnown,
                          IndexStore.AreaFingerprint lastFingerprint, long lastHash) {
    }

    /**
     * What came of a job.
     *
     * @param messages    to send, in order; empty when nothing is to be sent
     * @param worldKnown  whether the index holds the world, null when that could not be found out
     * @param fingerprint of the area read, null when it was not read
     * @param hash        {@link #contentHash} of the rows sent; only meaningful when something was sent
     * @param rows        how many rows the snapshot sent holds
     * @param failure     what went wrong reading the index, for the log; null when nothing did
     */
    public record Result(Kind kind, List<byte[]> messages, Boolean worldKnown, IndexStore.AreaFingerprint fingerprint,
                         long hash, int rows, String failure) {
        public boolean sent() {
            return !messages.isEmpty();
        }
    }

    /** Longest bundle name and notice put into a message; both are far shorter in practice. */
    private static final int MAX_TEXT = 256;

    private SnapshotJob() {
    }

    /**
     * Runs a job against the index.
     *
     * @param store        the index, or null when it is not open
     * @param storeProblem why it is not open, or null when it is about to be
     * @param bundle       the name of the bundle the plugin serves, "" for none; asked only when a WELCOME is sent
     */
    public static Result run(IndexStore store, String storeProblem, Request request, Supplier<String> bundle) {
        Kind kind = request.kind();
        if (store == null) {
            // A viewer being greeted is answered whatever happens, so that it stops saying HELLO; any other
            // viewer keeps what it has, and is greeted again once the index is open.
            return kind != Kind.ANNOUNCE ? nothing(kind, request.worldKnown(), null, null)
                    : reply(kind, request, bundle, request.fallbackYMin(), List.of(), null, null,
                    "MCwiz: the server's index is not open" + (storeProblem == null ? " yet" : ": " + storeProblem),
                    null);
        }
        try {
            Integer worldId = store.worldId(request.world());
            if (worldId == null) {
                if (kind != Kind.ANNOUNCE && Boolean.FALSE.equals(request.worldKnown())) {
                    return nothing(kind, false, null, null);
                }
                // A viewer that saw this world in the index before sees an index that was replaced: greet it again.
                return reply(Kind.ANNOUNCE, request, bundle, request.fallbackYMin(), List.of(), false, null,
                        "MCwiz: the index holds nothing for the world '" + request.world() + "' yet", null);
            }
            int yMin = store.yMin(worldId);
            OverlaySettings settings = request.settings();
            OverlayArea.TileRange range = OverlayArea.range(request.x(), request.z(), request.radius());
            IndexStore.AreaFingerprint fingerprint = store.areaFingerprint(worldId, range.txMin(), range.txMax(),
                    range.tzMin(), range.tzMax(), settings.minObjectVoxels());
            if (kind != Kind.ANNOUNCE && !Boolean.TRUE.equals(request.worldKnown())) {
                // The world was not in the index when the viewer was greeted, so the WELCOME may have had its
                // lowest Y wrong, and the viewer still shows the notice that said so.
                kind = Kind.ANNOUNCE;
            }
            if (kind == Kind.REFRESH && fingerprint.equals(request.lastFingerprint())) {
                return nothing(kind, true, fingerprint, null);
            }
            List<OverlayProtocol.IndexRow> rows = select(store.partsInArea(worldId, range.txMin(), range.txMax(),
                    range.tzMin(), range.tzMax(), settings.minObjectVoxels()),
                    request.x(), request.y(), request.z(), yMin, request.radius(), settings.maxParts());
            if (kind == Kind.REFRESH && contentHash(rows) == request.lastHash()) {
                return nothing(kind, true, fingerprint, null);
            }
            return reply(kind, request, bundle, yMin, rows, true, fingerprint, null, null);
        } catch (SQLException | RuntimeException e) {
            String failure = e.getMessage() == null ? e.toString() : e.getMessage();
            return kind != Kind.ANNOUNCE ? nothing(kind, null, null, failure)
                    : reply(kind, request, bundle, request.fallbackYMin(), List.of(), null, null,
                    "MCwiz: reading the index failed: " + failure, failure);
        }
    }

    private static Result nothing(Kind kind, Boolean worldKnown, IndexStore.AreaFingerprint fingerprint,
                                  String failure) {
        return new Result(kind, List.of(), worldKnown, fingerprint, 0, 0, failure);
    }

    private static Result reply(Kind kind, Request request, Supplier<String> bundle, int yMin,
                                List<OverlayProtocol.IndexRow> rows, Boolean worldKnown,
                                IndexStore.AreaFingerprint fingerprint, String notice, String failure) {
        List<byte[]> messages = new ArrayList<>();
        if (kind == Kind.ANNOUNCE) {
            messages.add(OverlayProtocol.welcome(new OverlayProtocol.Welcome(OverlayProtocol.VERSION, yMin,
                    request.settings().maxRadius(), shorten(bundle.get()))));
        }
        messages.addAll(messages(request.sequence(), rows));
        if (notice != null) {
            messages.add(OverlayProtocol.notice(shorten(notice)));
        }
        return new Result(kind, messages, worldKnown, fingerprint, contentHash(rows), rows.size(), failure);
    }

    private static String shorten(String text) {
        if (text == null) {
            return "";
        }
        return text.length() <= MAX_TEXT ? text : text.substring(0, MAX_TEXT - 3) + "...";
    }

    /**
     * The rows of a snapshot around (x, y, z): the parts whose tile column lies within {@code radius}
     * horizontally, ordered by that distance, then by how far the tile is above or below y, then by key; at most
     * {@code maxParts} of them. The revision of a row is its object's {@code updated_at}.
     */
    public static List<OverlayProtocol.IndexRow> select(List<IndexStore.AreaPart> parts, double x, double y,
                                                        double z, int yMin, int radius, int maxParts) {
        double reachSq = (double) Math.max(radius, 0) * Math.max(radius, 0);
        List<Ranked> ranked = new ArrayList<>();
        for (IndexStore.AreaPart part : parts) {
            double distanceSq = OverlayArea.horizontalDistanceSq(part.tx(), part.tz(), x, z);
            if (distanceSq <= reachSq) {
                ranked.add(new Ranked(part, distanceSq, OverlayArea.verticalDistance(part.ty(), yMin, y)));
            }
        }
        ranked.sort(Comparator.comparingDouble(Ranked::distanceSq)
                .thenComparingDouble(Ranked::vertical)
                .thenComparingLong(r -> r.part().objectId())
                .thenComparingInt(r -> r.part().tx())
                .thenComparingInt(r -> r.part().ty())
                .thenComparingInt(r -> r.part().tz()));
        List<OverlayProtocol.IndexRow> rows = new ArrayList<>(Math.min(ranked.size(), Math.max(maxParts, 0)));
        for (Ranked entry : ranked.subList(0, Math.min(ranked.size(), Math.max(maxParts, 0)))) {
            IndexStore.AreaPart part = entry.part();
            rows.add(new OverlayProtocol.IndexRow(
                    new OverlayProtocol.PartKey(part.objectId(), part.tx(), part.ty(), part.tz(), part.updatedAt()),
                    part.partVoxels(), part.objectVoxels()));
        }
        return rows;
    }

    private record Ranked(IndexStore.AreaPart part, double distanceSq, double vertical) {
    }

    /** The three kinds of message of one snapshot: a begin, rows in messages of at most 500, an end. */
    public static List<byte[]> messages(int sequence, List<OverlayProtocol.IndexRow> rows) {
        List<byte[]> messages = new ArrayList<>(2 + rows.size() / OverlayProtocol.MAX_ROWS_PER_MESSAGE + 1);
        messages.add(OverlayProtocol.indexBegin(sequence, rows.size()));
        for (int from = 0; from < rows.size(); from += OverlayProtocol.MAX_ROWS_PER_MESSAGE) {
            messages.add(OverlayProtocol.indexRows(sequence,
                    rows.subList(from, Math.min(rows.size(), from + OverlayProtocol.MAX_ROWS_PER_MESSAGE))));
        }
        messages.add(OverlayProtocol.indexEnd(sequence));
        return messages;
    }

    /** A hash of a set of rows, independent of their order: equal for the same rows. */
    public static long contentHash(List<OverlayProtocol.IndexRow> rows) {
        long sum = rows.size();
        for (OverlayProtocol.IndexRow row : rows) {
            OverlayProtocol.PartKey key = row.key();
            long h = mix(key.objectId());
            h = mix(h ^ key.tx());
            h = mix(h ^ key.ty());
            h = mix(h ^ key.tz());
            h = mix(h ^ key.revision());
            h = mix(h ^ ((long) row.partVoxels() << 32 | (row.objectVoxels() & 0xFFFFFFFFL)));
            sum += h;
        }
        return sum;
    }

    // The finaliser of SplitMix64.
    private static long mix(long z) {
        z = (z ^ (z >>> 30)) * 0xbf58476d1ce4e5b9L;
        z = (z ^ (z >>> 27)) * 0x94d049bb133111ebL;
        return z ^ (z >>> 31);
    }
}
