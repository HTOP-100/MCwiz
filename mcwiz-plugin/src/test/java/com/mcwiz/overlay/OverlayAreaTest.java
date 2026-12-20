package com.mcwiz.overlay;

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OverlayAreaTest {
    @Test
    void radius256FromTheMiddleOfATileIsNineByNineColumns() {
        OverlayArea.TileRange range = OverlayArea.range(32.5, -31.5, 256);

        assertEquals(new OverlayArea.TileRange(-4, 4, -5, 3), range);
        assertEquals(81, range.columns());
    }

    @Test
    void theDistanceIsToTheSquareOfTheTileAndZeroInsideIt() {
        assertEquals(0.0, OverlayArea.horizontalDistanceSq(0, 0, 10, 60));
        // The box of a tile includes its far edge, as the viewer counts it: x = 64 touches tiles 0 and 1.
        assertEquals(0.0, OverlayArea.horizontalDistanceSq(0, 0, 64, 10));
        assertEquals(0.0, OverlayArea.horizontalDistanceSq(1, 0, 64, 10));
        assertEquals(100.0, OverlayArea.horizontalDistanceSq(1, 0, 54, 10));
        assertEquals(3.0 * 3.0 + 4.0 * 4.0, OverlayArea.horizontalDistanceSq(-1, -1, 3, 4));
        // Tile ty = 2 of a world that starts at -64 spans y 64 .. 128, ty = 1 spans 0 .. 64, ty = 3 128 .. 192.
        assertEquals(0.0, OverlayArea.verticalDistance(2, -64, 70));
        assertEquals(6.0, OverlayArea.verticalDistance(1, -64, 70));
        assertEquals(30.0, OverlayArea.verticalDistance(3, -64, 98));
    }

    @Test
    void theRangeHoldsEveryTileWithinTheRadiusAndNoNeedlessColumn() {
        Random random = new Random(7);
        for (int trial = 0; trial < 500; trial++) {
            double x = (random.nextDouble() - 0.5) * 4000;
            double z = (random.nextDouble() - 0.5) * 4000;
            int radius = random.nextInt(600);
            if (trial % 10 == 0) {
                // On a tile edge, where an off-by-one would show.
                x = Math.round(x / 64) * 64.0;
                radius = 64 * random.nextInt(8);
            }
            OverlayArea.TileRange range = OverlayArea.range(x, z, radius);
            int cx = (int) Math.floor(x / 64);
            int cz = (int) Math.floor(z / 64);
            int reach = radius / 64 + 3;
            for (int tx = cx - reach; tx <= cx + reach; tx++) {
                for (int tz = cz - reach; tz <= cz + reach; tz++) {
                    boolean inRange = tx >= range.txMin() && tx <= range.txMax()
                            && tz >= range.tzMin() && tz <= range.tzMax();
                    if (OverlayArea.within(tx, tz, x, z, radius)) {
                        assertTrue(inRange, "tile " + tx + "," + tz + " within " + radius + " of " + x + "," + z);
                    }
                }
            }
            // Each outer column and row of the range holds a tile within reach: the one in line with the player.
            assertTrue(OverlayArea.within(range.txMin(), cz, x, z, radius));
            assertTrue(OverlayArea.within(range.txMax(), cz, x, z, radius));
            assertTrue(OverlayArea.within(cx, range.tzMin(), x, z, radius));
            assertTrue(OverlayArea.within(cx, range.tzMax(), x, z, radius));
            assertFalse(OverlayArea.within(range.txMax() + 1, cz, x, z, radius));
            assertFalse(OverlayArea.within(range.txMin() - 1, cz, x, z, radius));
        }
    }
}
