package com.mcwiz.labeler.proposals;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

class ProposalColorAllocatorTest {
    @BeforeEach
    void forgetColours() {
        ProposalColorAllocator.reset();
    }

    /** What made masks blink: the set of loaded masks changes with every step of the player. */
    @Test
    void aMaskKeepsItsColourWhileOthersComeAndGo() {
        Random random = new Random(20261130L);
        List<ProposalMaskClient.ProposalMask> town = new ArrayList<>();
        for (int i = 0; i < 600; i++) {
            town.add(object("mask-" + i, random.nextInt(600), 60 + random.nextInt(30), random.nextInt(200),
                    4 + random.nextInt(28), 4 + random.nextInt(28), 4 + random.nextInt(28), 10 + random.nextInt(5000)));
        }

        Map<String, ProposalColorAllocator.Color> first = new HashMap<>();
        // The player walks along the town and back; only the masks within 120 blocks are loaded.
        for (int step = 0; step < 200; step++) {
            int player = step < 100 ? step * 6 : (200 - step) * 6;
            List<ProposalMaskClient.ProposalMask> loaded = new ArrayList<>();
            for (ProposalMaskClient.ProposalMask mask : town) {
                if (Math.abs(mask.originX() - player) <= 120) loaded.add(mask);
            }
            Collections.shuffle(loaded, random);
            ProposalColorAllocator.Colors colors = ProposalColorAllocator.colorsFor(loaded);
            for (ProposalMaskClient.ProposalMask mask : loaded) {
                ProposalColorAllocator.Color color = colors.of(mask);
                ProposalColorAllocator.Color before = first.putIfAbsent(mask.id(), color);
                if (before != null) {
                    assertEquals(before, color, mask.id() + " changed its colour at step " + step);
                }
            }
        }
        assertEquals(town.size(), first.size());
    }

    @Test
    void voxelPartsShareOneColourEvenWhenLoadedSeparately() {
        String id = "voxel-voxel_v6-r-4.-5-v0001";
        var first = object(id + "-p2", 0, 0, 0, 128, 200, 128, 100);
        var next = object(id + "-p10", 128, 0, 0, 128, 200, 128, 200);
        var neighbour = object("voxel-voxel_v6-r-4.-5-v0002-p0", 256, 0, 0, 8, 8, 8, 10);
        var initial = ProposalColorAllocator.colorsFor(List.of(first)).of(first);
        var colors = ProposalColorAllocator.colorsFor(List.of(next, neighbour));
        assertEquals(initial, colors.of(next));
        assertNotEquals(initial, colors.of(neighbour));
    }

    @Test
    void regionContactsPropagateThroughPartsAndSurviveUnloading() {
        var west = block("voxel-a-r-2.-1-v0001", -513, -1);
        var east = block("voxel-a-r-1.-1-v0002-p0", -512, -1);
        var corner = block("voxel-a-r-1.-1-v0002-p1", -390, -1);
        var south = block("voxel-a-r-1.0-v0003", -390, 0);
        var before = ProposalColorAllocator.colorsFor(List.of(west)).of(west);
        assertNotEquals(before, ProposalColorAllocator.colorsFor(List.of(west, south)).of(south));
        var colors = ProposalColorAllocator.colorsFor(List.of(corner, south, east, west));
        for (var m : List.of(west, east, corner, south)) assertEquals(before, colors.of(m));
        assertEquals(before, ProposalColorAllocator.colorsFor(List.of(south)).of(south));
    }

    @Test
    void rotatingColoursPreservesRegionLinksAndReturnsToTheOriginalPalette() {
        var a = block("voxel-a-r0.0-v0001", 511, 20);
        var b = block("voxel-a-r1.0-v0001", 512, 20);
        var c = block("voxel-a-r1.0-v0002", 514, 20);
        var manual = mask("manual", 510, "manual", "residential");
        var colors = ProposalColorAllocator.colorsFor(List.of(a, b, c, manual));
        var seen = new java.util.HashSet<ProposalColorAllocator.Color>();
        int shift = 0;
        for (int i = 0; i < 24; i++) {
            assertEquals(colors.of(a, shift), colors.of(b, shift));
            assertNotEquals(colors.of(b, shift), colors.of(c, shift));
            assertEquals(colors.of(manual), colors.of(manual, shift));
            seen.add(colors.of(a, shift));
            shift = ProposalColorAllocator.nextPalette(shift);
        }
        assertEquals(24, seen.size());
        assertEquals(0, shift);
    }

    @Test
    void onlyOccupiedFacesFromTheSameExportJoinAtARegionBoundary() {
        var west = block("voxel-a-r0.0-v0001", 511, 20);
        var east = block("voxel-a-r1.0-v0002", 512, 20);
        var otherExport = block("voxel-b-r1.0-v0002", 512, 20);
        var inside = block("voxel-a-r0.0-v0003", 510, 20);
        var colors = ProposalColorAllocator.colorsFor(List.of(west, east, otherExport, inside));
        assertEquals(colors.of(west), colors.of(east));
        assertNotEquals(colors.of(west), colors.of(otherExport));
        assertNotEquals(colors.of(west), colors.of(inside));

        // The box still meets west, but only a diagonal voxel remains after editing.
        var edited = new ProposalMaskClient.ProposalMask(east.id(), 2L, 512, 64, 20, 1, 1, 2, 1,
                "object", "unknown_modified", 1, BitSet.valueOf(new long[]{2}), 0L);
        colors = ProposalColorAllocator.colorsFor(List.of(west, edited));
        assertNotEquals(colors.of(west), colors.of(edited));
    }

    private static ProposalMaskClient.ProposalMask block(String id, int x, int z) {
        return new ProposalMaskClient.ProposalMask(id, 1L, x, 64, z, 1, 1, 1, 1,
                "object", "unknown_modified", 1, BitSet.valueOf(new long[]{1}), 0L);
    }

    @Test
    void neighboursGetDifferentColours() {
        // A 12 x 12 field of boxes two blocks apart: each has up to eight neighbours.
        List<ProposalMaskClient.ProposalMask> field = new ArrayList<>();
        for (int row = 0; row < 12; row++) {
            for (int column = 0; column < 12; column++) {
                field.add(object("field-" + row + "-" + column, column * 10, 64, row * 10, 8, 8, 8, 100));
            }
        }
        List<ProposalMaskClient.ProposalMask> arriving = new ArrayList<>(field);
        Collections.shuffle(arriving, new Random(3L));
        List<ProposalMaskClient.ProposalMask> loaded = new ArrayList<>();
        ProposalColorAllocator.Colors colors = null;
        for (int from = 0; from < arriving.size(); from += 7) {
            loaded.addAll(arriving.subList(from, Math.min(arriving.size(), from + 7)));
            colors = ProposalColorAllocator.colorsFor(loaded);
        }

        for (int row = 0; row < 12; row++) {
            for (int column = 0; column < 12; column++) {
                ProposalColorAllocator.Color own = colors.of(field.get(row * 12 + column));
                for (int dr = -1; dr <= 1; dr++) {
                    for (int dc = -1; dc <= 1; dc++) {
                        int r = row + dr, c = column + dc;
                        if ((dr == 0 && dc == 0) || r < 0 || r >= 12 || c < 0 || c >= 12) continue;
                        assertNotEquals(own, colors.of(field.get(r * 12 + c)),
                                "boxes " + row + "," + column + " and " + r + "," + c);
                    }
                }
            }
        }
    }

    @Test
    void masksThatArriveTogetherAreColouredTheSameInAnyOrder() {
        Random random = new Random(11L);
        List<ProposalMaskClient.ProposalMask> masks = new ArrayList<>();
        for (int i = 0; i < 200; i++) {
            masks.add(object("mask-" + i, random.nextInt(120), 64, random.nextInt(120),
                    4 + random.nextInt(20), 4 + random.nextInt(20), 4 + random.nextInt(20), 1 + random.nextInt(50)));
        }
        Map<String, ProposalColorAllocator.Color> first = new HashMap<>();
        ProposalColorAllocator.Colors colors = ProposalColorAllocator.colorsFor(masks);
        for (ProposalMaskClient.ProposalMask mask : masks) {
            first.put(mask.id(), colors.of(mask));
        }

        ProposalColorAllocator.reset();
        List<ProposalMaskClient.ProposalMask> shuffled = new ArrayList<>(masks);
        Collections.shuffle(shuffled, random);
        colors = ProposalColorAllocator.colorsFor(shuffled);
        for (ProposalMaskClient.ProposalMask mask : masks) {
            assertEquals(first.get(mask.id()), colors.of(mask), mask.id());
        }
    }

    @Test
    void anEditedMaskKeepsItsColour() {
        ProposalMaskClient.ProposalMask before = object("edited", 0, 64, 0, 8, 8, 8, 100);
        ProposalMaskClient.ProposalMask neighbour = object("neighbour", 10, 64, 0, 8, 8, 8, 100);
        ProposalColorAllocator.Color color =
                ProposalColorAllocator.colorsFor(List.of(before, neighbour)).of(before);

        ProposalMaskClient.ProposalMask after = new ProposalMaskClient.ProposalMask(
                "edited", 2L, 0, 64, 0, 12, 9, 8, 140, "object", "unknown_modified", 0, new BitSet(), 0L);
        assertEquals(color, ProposalColorAllocator.colorsFor(List.of(after, neighbour)).of(after));
    }

    @Test
    void landscapeExcavationAndManualMasksHaveOneColourEach() {
        ProposalMaskClient.ProposalMask landscapeA = mask("land-a", 0, "landscape", "landscape");
        ProposalMaskClient.ProposalMask landscapeB = mask("land-b", 10, "landscape", "landscape");
        ProposalMaskClient.ProposalMask excavationA = mask("dig-a", 20, "object", "excavation");
        ProposalMaskClient.ProposalMask excavationB = mask("dig-b", 30, "object", "excavation");
        ProposalMaskClient.ProposalMask manualA = mask("manual-a", 40, "manual", "residential");
        ProposalMaskClient.ProposalMask manualB = mask("manual-b", 50, "manual", "storage");
        ProposalColorAllocator.Colors colors = ProposalColorAllocator.colorsFor(
                List.of(landscapeA, landscapeB, excavationA, excavationB, manualA, manualB));

        assertEquals(colors.of(landscapeA), colors.of(landscapeB));
        assertEquals(colors.of(excavationA), colors.of(excavationB));
        assertEquals(colors.of(manualA), colors.of(manualB));
        assertNotEquals(colors.of(landscapeA), colors.of(excavationA));
        assertNotEquals(colors.of(landscapeA), colors.of(manualA));
        assertNotEquals(colors.of(excavationA), colors.of(manualA));
    }

    private static ProposalMaskClient.ProposalMask object(
            String id, int x, int y, int z, int width, int height, int length, int blocks) {
        return new ProposalMaskClient.ProposalMask(
                id, 1L, x, y, z, width, height, length, blocks, "object", "unknown_modified", 0, new BitSet(), 0L);
    }

    private static ProposalMaskClient.ProposalMask mask(String id, int x, String layer, String category) {
        return new ProposalMaskClient.ProposalMask(
                id, 1L, x, 64, 0, 8, 8, 8, 100, layer, category, 0, new BitSet(), 0L);
    }
}
