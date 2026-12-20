package com.mcwiz.labeler.proposals;

import com.mcwiz.labeler.proposals.ProposalMaskClient.ProposalMask;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * Gives neighbouring proposal masks colours that are easy to tell apart.
 *
 * <p>A mask keeps the colour it was first given. Masks come and go all the time while the player moves, and a
 * colouring worked out anew for every set of loaded masks changes the colours of the masks that stayed: one new
 * neighbour reorders the whole cluster. A new mask chooses among the colours its neighbours have left.
 * If it connects two regional fragments, the earlier colour wins. We remember unloaded masks and their
 * connections so that leaving the region seam does not undo a join.
 */
final class ProposalColorAllocator {
    private static final int ADJACENCY_PADDING_BLOCKS = 4;
    // voxel_proposals exports oversized components as <parent>-pN. Recorded packets only carry the part id.
    private static final Pattern VOXEL_ID = Pattern.compile("((.+)-r-?\\d+\\.-?\\d+-v\\d+)(?:-p\\d+)?");
    private static final int REGION_SIZE = 512;

    private static final Color LANDSCAPE = new Color(0.28f, 0.62f, 0.34f, 0.52f);
    private static final Color EXCAVATION = new Color(0.56f, 0.60f, 0.58f, 0.48f);
    private static final Color MANUAL = new Color(0.72f, 0.72f, 0.78f, 0.45f);

    // Two turns around the hue wheel. Rotating the indices changes the whole shot without reassigning masks.
    private static final Color[] OBJECT_PALETTE = {
            tint(0xFF6575), tint(0xFF9948), tint(0xFADA42), tint(0xB1ED52),
            tint(0x50E689), tint(0x33E2BA), tint(0x39D9F0), tint(0x49ACFF),
            tint(0x7488FF), tint(0xA57BFF), tint(0xDD76FF), tint(0xFF70BE),
            tint(0xE94463), tint(0xF4763D), tint(0xE4BB29), tint(0x85CB41),
            tint(0x2FCC79), tint(0x17BDA6), tint(0x23B3D9), tint(0x3287EE),
            tint(0x6066E5), tint(0x8858EB), tint(0xC352DE), tint(0xEA479D)
    };

    private static Color tint(int rgb) {
        return new Color((rgb >>> 16) / 255f, ((rgb >>> 8) & 255) / 255f, (rgb & 255) / 255f, 0.56f);
    }

    static int nextPalette(int shift) {
        return (shift + 5) % OBJECT_PALETTE.length;
    }
    /** Perceptual distance between every two palette colours. */
    private static final double[][] PALETTE_DISTANCE = paletteDistances();

    /** Remembered masks, loaded or not. Beyond this many the ones that are not loaded are forgotten. */
    private static final int MAX_REMEMBERED = 20_000;

    private static final Map<String, Slot> slots = new HashMap<>();
    private static final Map<String, Slot> components = new HashMap<>();
    private static final Colors COLORS = new Colors();
    private static long cachedSignature = Long.MIN_VALUE;
    private static long nextOrder;

    /**
     * The colours of the loaded masks. Cheap to call every frame: there is work only when the set of loaded masks
     * has changed. Only occupied faces along region seams can link two voxel components.
     */
    static Colors colorsFor(List<ProposalMaskClient.ProposalMask> loaded) {
        long signature = signature(loaded);
        if (cachedSignature != signature) {
            assignNew(loaded);
            joinRegions(loaded);
            cachedSignature = signature;
        }
        return COLORS;
    }

    /** Forgets every colour, for another server or world. */
    static void reset() {
        slots.clear();
        components.clear();
        nextOrder = 0;
        cachedSignature = Long.MIN_VALUE;
    }

    static final class Colors {
        private Colors() {
        }

        Color of(ProposalMaskClient.ProposalMask mask) {
            return of(mask, 0);
        }

        Color of(ProposalMaskClient.ProposalMask mask, int shift) {
            if ("landscape".equals(mask.visualLayer()) || "landscape".equals(mask.category())) {
                return LANDSCAPE;
            }
            if ("excavation".equals(mask.category())) {
                return EXCAVATION;
            }
            if ("manual".equals(mask.visualLayer())) {
                return MANUAL;
            }
            Slot slot = slots.get(mask.id());
            int index = slot != null ? slot.root().color : preferredIndex(mask.id());
            return OBJECT_PALETTE[(index + shift) % OBJECT_PALETTE.length];
        }
    }

    private static void assignNew(List<ProposalMaskClient.ProposalMask> loaded) {
        List<ProposalMaskClient.ProposalMask> fresh = new ArrayList<>();
        boolean rebuildLinks = false;
        for (ProposalMaskClient.ProposalMask mask : loaded) {
            if (!hasOwnColor(mask)) continue;
            Slot slot = slots.get(mask.id());
            if (slot == null) {
                fresh.add(mask);
            } else if (slot.revision != mask.revision()) {
                // An edited mask may have moved or grown. It keeps its colour.
                slot.place(mask);
                rebuildLinks |= slot.parent != null;
            }
        }
        if (slots.size() + fresh.size() > MAX_REMEMBERED) {
            Set<String> ids = new HashSet<>();
            for (ProposalMaskClient.ProposalMask mask : loaded) {
                ids.add(mask.id());
            }
            rebuildLinks |= slots.keySet().retainAll(ids);
        }
        if (rebuildLinks) {
            // A revision can remove a contact. Discard old links before checking the current geometry.
            components.clear();
            for (Slot slot : slots.values()) {
                if (slot.parent == null) continue;
                slot.leader = slot;
                Slot other = components.putIfAbsent(slot.parent, slot);
                if (other != null) slot.join(other);
            }
        }
        if (fresh.isEmpty()) return;

        // Masks that arrive together choose in a fixed order, the largest first.
        fresh.sort(Comparator.comparingInt(ProposalMaskClient.ProposalMask::includedCount).reversed()
                .thenComparing(ProposalMaskClient.ProposalMask::id));
        boolean[] taken = new boolean[OBJECT_PALETTE.length];
        for (ProposalMaskClient.ProposalMask mask : fresh) {
            Slot slot = new Slot(mask);
            // Keep each part's own bounds for neighbour checks, but reuse the first sibling's colour.
            Slot sibling = slot.parent == null ? null : components.putIfAbsent(slot.parent, slot);
            if (sibling != null) {
                slot.join(sibling);
                slot.color = sibling.color;
                slots.put(mask.id(), slot);
                continue;
            }
            Arrays.fill(taken, false);
            for (Slot other : slots.values()) {
                if (other.near(slot)) taken[other.root().color] = true;
            }
            int start = preferredIndex(slot.parent == null ? mask.id() : slot.parent);
            int best = start;
            double bestScore = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < OBJECT_PALETTE.length; i++) {
                int candidate = (start + i * 7) % OBJECT_PALETTE.length;
                double minDistance = 10.0;
                for (int other = 0; other < taken.length; other++) {
                    if (taken[other]) minDistance = Math.min(minDistance, PALETTE_DISTANCE[candidate][other]);
                }
                // Take the first clear contrast, so the most extreme pair doesn't dominate every cluster.
                if (minDistance > bestScore) {
                    bestScore = minDistance;
                    best = candidate;
                }
                if (bestScore >= 0.16) break;
            }
            slot.color = best;
            slots.put(mask.id(), slot);
        }
    }

    private record Seam(String source, boolean alongX, int plane) {}

    /** Index only the high faces at region boundaries. Never keep the masks themselves in the colour cache. */
    private static void joinRegions(List<ProposalMask> loaded) {
        Map<Seam, List<ProposalMask>> high = new HashMap<>();
        for (ProposalMask mask : loaded) {
            Slot s = slots.get(mask.id());
            if (s == null || s.parent == null || !hasOwnColor(mask)) continue;
            if (s.maxX % REGION_SIZE == 0)
                high.computeIfAbsent(new Seam(s.source, true, s.maxX), k -> new ArrayList<>()).add(mask);
            if (s.maxZ % REGION_SIZE == 0)
                high.computeIfAbsent(new Seam(s.source, false, s.maxZ), k -> new ArrayList<>()).add(mask);
        }
        if (high.isEmpty()) return;
        for (ProposalMask mask : loaded) {
            Slot s = slots.get(mask.id());
            if (s == null || s.parent == null || !hasOwnColor(mask)) continue;
            if (s.minX % REGION_SIZE == 0)
                joinFace(mask, s, high.get(new Seam(s.source, true, s.minX)), true);
            if (s.minZ % REGION_SIZE == 0)
                joinFace(mask, s, high.get(new Seam(s.source, false, s.minZ)), false);
        }
    }

    private static void joinFace(ProposalMask mask, Slot s, List<ProposalMask> candidates, boolean alongX) {
        if (candidates == null) return;
        for (ProposalMask other : candidates) {
            Slot t = slots.get(other.id());
            if (s.root() == t.root()) continue;
            int y0 = Math.max(s.minY, t.minY), y1 = Math.min(s.maxY, t.maxY);
            int start = alongX ? Math.max(s.minZ, t.minZ) : Math.max(s.minX, t.minX);
            int end = alongX ? Math.min(s.maxZ, t.maxZ) : Math.min(s.maxX, t.maxX);
            if (start >= end) continue;
            contact:
            for (int y = y0; y < y1; y++) {
                for (int i = start; i < end; i++) {
                    boolean touch = alongX
                            ? mask.hasWorld(s.minX, y, i) && other.hasWorld(s.minX - 1, y, i)
                            : mask.hasWorld(i, y, s.minZ) && other.hasWorld(i, y, s.minZ - 1);
                    if (touch) {
                        s.join(t);
                        break contact;
                    }
                }
            }
        }
    }

    private static int preferredIndex(String id) {
        // Mix sequential proposal numbers before mapping to the palette.
        int h = id.hashCode();
        h = (h ^ (h >>> 16)) * 0x7feb352d;
        h = (h ^ (h >>> 15)) * 0x846ca68b;
        return Math.floorMod(h ^ (h >>> 16), OBJECT_PALETTE.length);
    }

    /** False for the layers that are drawn in one fixed colour each. */
    private static boolean hasOwnColor(ProposalMaskClient.ProposalMask mask) {
        return !"landscape".equals(mask.visualLayer()) && !"landscape".equals(mask.category())
                && !"excavation".equals(mask.category()) && !"manual".equals(mask.visualLayer());
    }

    /** The colour of a mask and the box it was last seen in. */
    private static final class Slot {
        private final String parent;
        private final String source;
        private final long order = nextOrder++;
        private Slot leader = this;
        private int color;
        private long revision;
        private int minX;
        private int minY;
        private int minZ;
        private int maxX;
        private int maxY;
        private int maxZ;

        private Slot(ProposalMaskClient.ProposalMask mask) {
            var part = VOXEL_ID.matcher(mask.id());
            parent = part.matches() ? part.group(1) : null;
            source = parent == null ? null : part.group(2);
            place(mask);
        }

        private Slot root() {
            Slot current = this;
            while (current.leader != current) {
                current.leader = current.leader.leader;
                current = current.leader;
            }
            return current;
        }

        private void join(Slot other) {
            Slot a = root(), b = other.root();
            if (a.order < b.order) b.leader = a;
            else a.leader = b;
        }

        private void place(ProposalMaskClient.ProposalMask mask) {
            revision = mask.revision();
            minX = mask.originX();
            minY = mask.originY();
            minZ = mask.originZ();
            maxX = minX + mask.width();
            maxY = minY + mask.height();
            maxZ = minZ + mask.length();
        }

        /** True when the boxes are no more than a few blocks apart. */
        private boolean near(Slot other) {
            int pad = ADJACENCY_PADDING_BLOCKS;
            return minX - pad <= other.maxX && maxX + pad >= other.minX
                    && minY - pad <= other.maxY && maxY + pad >= other.minY
                    && minZ - pad <= other.maxZ && maxZ + pad >= other.minZ;
        }
    }

    /** A sum over the masks, so the same set gives the same value in any order. */
    private static long signature(List<ProposalMaskClient.ProposalMask> loaded) {
        long value = loaded.size();
        for (ProposalMaskClient.ProposalMask mask : loaded) {
            long hash = mask.id().hashCode() * 0x9E3779B97F4A7C15L + mask.revision();
            hash ^= hash >>> 32;
            hash *= 0xD6E8FEB86659FD93L;
            hash ^= hash >>> 32;
            value += hash;
        }
        return value;
    }

    private static double[][] paletteDistances() {
        int count = OBJECT_PALETTE.length;
        double[][] lab = new double[count][];
        for (int i = 0; i < count; i++) {
            lab[i] = oklab(OBJECT_PALETTE[i].r(), OBJECT_PALETTE[i].g(), OBJECT_PALETTE[i].b());
        }
        double[][] distance = new double[count][count];
        for (int i = 0; i < count; i++) {
            for (int j = 0; j < count; j++) {
                double dl = lab[i][0] - lab[j][0];
                double da = lab[i][1] - lab[j][1];
                double db = lab[i][2] - lab[j][2];
                distance[i][j] = Math.sqrt(dl * dl + da * da + db * db);
            }
        }
        return distance;
    }

    private static double[] oklab(float r, float g, float b) {
        double lr = linear(r);
        double lg = linear(g);
        double lb = linear(b);
        double l = Math.cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
        double m = Math.cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
        double s = Math.cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6300000547 * lb);
        return new double[]{
                0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
                1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
                0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
        };
    }

    private static double linear(float value) {
        return value <= 0.04045 ? value / 12.92 : Math.pow((value + 0.055) / 1.055, 2.4);
    }

    record Color(float r, float g, float b, float a) {
    }

    private ProposalColorAllocator() {
    }
}
