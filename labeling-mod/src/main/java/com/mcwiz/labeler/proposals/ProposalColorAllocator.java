package com.mcwiz.labeler.proposals;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

final class ProposalColorAllocator {
    private static final int ADJACENCY_PADDING_BLOCKS = 4;

    private static final Color LANDSCAPE = new Color(0.28f, 0.62f, 0.34f, 0.52f);
    private static final Color EXCAVATION = new Color(0.56f, 0.60f, 0.58f, 0.48f);
    private static final Color MANUAL = new Color(0.72f, 0.72f, 0.78f, 0.45f);

    private static final Color[] OBJECT_PALETTE = new Color[]{
            new Color(0.95f, 0.67f, 0.18f, 0.56f),
            new Color(0.58f, 0.47f, 0.94f, 0.56f),
            new Color(0.98f, 0.45f, 0.70f, 0.56f),
            new Color(0.38f, 0.68f, 0.95f, 0.56f),
            new Color(0.88f, 0.78f, 0.26f, 0.56f),
            new Color(0.78f, 0.49f, 0.22f, 0.56f),
            new Color(0.68f, 0.41f, 0.78f, 0.56f),
            new Color(0.95f, 0.55f, 0.32f, 0.56f),
            new Color(0.46f, 0.74f, 0.58f, 0.56f),
            new Color(0.42f, 0.56f, 0.92f, 0.56f),
            new Color(0.84f, 0.55f, 0.88f, 0.56f),
            new Color(0.70f, 0.70f, 0.30f, 0.56f),
            new Color(0.92f, 0.50f, 0.52f, 0.56f),
            new Color(0.52f, 0.62f, 0.82f, 0.56f),
            new Color(0.74f, 0.58f, 0.34f, 0.56f),
            new Color(0.62f, 0.78f, 0.46f, 0.56f),
            new Color(0.82f, 0.46f, 0.62f, 0.56f),
            new Color(0.50f, 0.78f, 0.78f, 0.56f),
            new Color(0.92f, 0.73f, 0.45f, 0.56f),
            new Color(0.48f, 0.44f, 0.82f, 0.56f),
            new Color(0.86f, 0.61f, 0.74f, 0.56f),
            new Color(0.64f, 0.66f, 0.90f, 0.56f),
            new Color(0.90f, 0.62f, 0.42f, 0.56f),
            new Color(0.58f, 0.80f, 0.66f, 0.56f)
    };

    private static long cachedSignature = Long.MIN_VALUE;
    private static Map<String, Color> cachedColors = Map.of();

    static Color colorFor(ProposalMaskClient.ProposalMask mask, List<ProposalMaskClient.ProposalMask> loaded) {
        if ("landscape".equals(mask.visualLayer()) || "landscape".equals(mask.category())) {
            return LANDSCAPE;
        }
        if ("excavation".equals(mask.category())) {
            return EXCAVATION;
        }
        if ("manual".equals(mask.visualLayer())) {
            return MANUAL;
        }
        Map<String, Color> colors = colorsFor(loaded);
        return colors.getOrDefault(mask.id(), OBJECT_PALETTE[Math.floorMod(mask.id().hashCode(), OBJECT_PALETTE.length)]);
    }

    private static Map<String, Color> colorsFor(List<ProposalMaskClient.ProposalMask> loaded) {
        long signature = signature(loaded);
        if (cachedSignature == signature) {
            return cachedColors;
        }

        Map<String, Set<String>> neighbors = buildNeighborGraph(loaded);
        List<ProposalMaskClient.ProposalMask> order = new ArrayList<>(loaded);
        order.sort((a, b) -> {
            int degree = Integer.compare(
                    neighbors.getOrDefault(b.id(), Set.of()).size(),
                    neighbors.getOrDefault(a.id(), Set.of()).size());
            if (degree != 0) return degree;
            int size = Integer.compare(b.includedCount(), a.includedCount());
            if (size != 0) return size;
            return a.id().compareTo(b.id());
        });

        Map<String, Color> assigned = new LinkedHashMap<>();
        for (ProposalMaskClient.ProposalMask mask : order) {
            if ("landscape".equals(mask.visualLayer()) || "landscape".equals(mask.category())
                    || "manual".equals(mask.visualLayer())) {
                continue;
            }
            int start = Math.floorMod(mask.id().hashCode(), OBJECT_PALETTE.length);
            Color best = OBJECT_PALETTE[start];
            double bestScore = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < OBJECT_PALETTE.length; i++) {
                Color candidate = OBJECT_PALETTE[(start + i) % OBJECT_PALETTE.length];
                double minDistance = 10.0;
                for (String neighborId : neighbors.getOrDefault(mask.id(), Set.of())) {
                    Color neighbor = assigned.get(neighborId);
                    if (neighbor == null) continue;
                    minDistance = Math.min(minDistance, oklabDistance(candidate, neighbor));
                }
                double hashPreference = i == 0 ? 0.01 : 0.0;
                double score = minDistance + hashPreference;
                if (score > bestScore) {
                    bestScore = score;
                    best = candidate;
                }
            }
            assigned.put(mask.id(), best);
        }

        cachedSignature = signature;
        cachedColors = assigned;
        return cachedColors;
    }

    private static Map<String, Set<String>> buildNeighborGraph(List<ProposalMaskClient.ProposalMask> loaded) {
        Map<String, Set<String>> out = new HashMap<>();
        for (int i = 0; i < loaded.size(); i++) {
            ProposalMaskClient.ProposalMask a = loaded.get(i);
            if (!isObject(a)) continue;
            for (int j = i + 1; j < loaded.size(); j++) {
                ProposalMaskClient.ProposalMask b = loaded.get(j);
                if (!isObject(b)) continue;
                if (!intersectsExpanded(a, b)) continue;
                out.computeIfAbsent(a.id(), ignored -> new HashSet<>()).add(b.id());
                out.computeIfAbsent(b.id(), ignored -> new HashSet<>()).add(a.id());
            }
        }
        return out;
    }

    private static boolean isObject(ProposalMaskClient.ProposalMask mask) {
        return !"landscape".equals(mask.visualLayer()) && !"landscape".equals(mask.category())
                && !"manual".equals(mask.visualLayer());
    }

    private static boolean intersectsExpanded(ProposalMaskClient.ProposalMask a, ProposalMaskClient.ProposalMask b) {
        int pad = ADJACENCY_PADDING_BLOCKS;
        return a.originX() - pad <= b.originX() + b.width()
                && a.originX() + a.width() + pad >= b.originX()
                && a.originY() - pad <= b.originY() + b.height()
                && a.originY() + a.height() + pad >= b.originY()
                && a.originZ() - pad <= b.originZ() + b.length()
                && a.originZ() + a.length() + pad >= b.originZ();
    }

    private static long signature(List<ProposalMaskClient.ProposalMask> loaded) {
        long value = 1469598103934665603L;
        for (ProposalMaskClient.ProposalMask mask : loaded) {
            value ^= mask.id().hashCode();
            value *= 1099511628211L;
            value ^= mask.revision();
            value *= 1099511628211L;
        }
        return value;
    }

    private static double oklabDistance(Color a, Color b) {
        double[] aa = oklab(a.r(), a.g(), a.b());
        double[] bb = oklab(b.r(), b.g(), b.b());
        double dl = aa[0] - bb[0];
        double da = aa[1] - bb[1];
        double db = aa[2] - bb[2];
        return Math.sqrt(dl * dl + da * da + db * db);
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
