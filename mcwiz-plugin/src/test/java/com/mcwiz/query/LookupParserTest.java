package com.mcwiz.query;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LookupParserTest {
    private static LookupQuery parse(String line) throws LookupParser.ParseException {
        return LookupParser.parse(line.isEmpty() ? new String[0] : line.split(" "));
    }

    @Test
    void parametersComeInAnyOrder() throws Exception {
        LookupQuery query = parse("b:oak_planks,#redstone min:500 r:200 y:<40 t:2w3d u:Steve,alex sort:size 3");

        assertEquals(200, query.radius);
        assertEquals(500, query.minBlocks);
        assertNull(query.maxBlocks);
        assertNull(query.minY);
        assertEquals(40.0, query.maxY);
        assertEquals(List.of("oak_planks", "#redstone"), query.include);
        assertEquals(17 * 86400L, query.withinSeconds);
        assertEquals(List.of("Steve", "alex"), query.users);
        assertEquals(LookupQuery.Sort.SIZE, query.sort);
        assertEquals(3, query.page);
    }

    @Test
    void emptyLookupAsksForEverythingOnPageOne() throws Exception {
        LookupQuery query = parse("");

        assertNull(query.radius);
        assertNull(query.minBlocks);
        assertNull(query.sort);
        assertEquals(1, query.page);
        assertEquals("", query.describe());
    }

    @Test
    void heightsTakeRangesBoundsAndASingleLayer() throws Exception {
        assertEquals(-64.0, parse("y:-64..0").minY);
        assertEquals(0.0, parse("y:-64..0").maxY);
        assertEquals(100.0, parse("y:>100").minY);
        assertNull(parse("y:>100").maxY);
        assertEquals(62.0, parse("y:70").minY);
        assertEquals(78.0, parse("y:70").maxY);
        assertNull(parse("y:..10").minY);
    }

    @Test
    void sizeSetsBothEnds() throws Exception {
        LookupQuery query = parse("size:100..5000");

        assertEquals(100, query.minBlocks);
        assertEquals(5000, query.maxBlocks);
        assertEquals(501, parse("size:>500").minBlocks);
        assertEquals(499, parse("size:<500").maxBlocks);
    }

    @Test
    void globalAndFlags() throws Exception {
        assertTrue(parse("r:#global").global);
        assertTrue(parse("#count").countOnly);
        assertEquals(0, parse("#all").minBlocks);
        assertEquals(10, parse("#all min:10").minBlocks);
    }

    @Test
    void namespaceAndCaseOfBlockNamesAreDropped() throws Exception {
        assertEquals(List.of("stone_bricks"), parse("b:minecraft:Stone_Bricks").include);
        assertEquals(List.of("dirt"), parse("e:dirt").exclude);
    }

    @Test
    void mistakesAreNamed() {
        assertTrue(assertThrows(LookupParser.ParseException.class, () -> parse("q:1")).getMessage().contains("'q:'"));
        assertTrue(assertThrows(LookupParser.ParseException.class, () -> parse("min:lots")).getMessage().contains("lots"));
        assertThrows(LookupParser.ParseException.class, () -> parse("min:500 max:100"));
        assertThrows(LookupParser.ParseException.class, () -> parse("t:soon"));
        assertThrows(LookupParser.ParseException.class, () -> parse("y:high"));
        assertThrows(LookupParser.ParseException.class, () -> parse("sort:colour"));
        assertThrows(LookupParser.ParseException.class, () -> parse("#everything"));
        assertThrows(LookupParser.ParseException.class, () -> parse("r:"));
    }

    @Test
    void aQueryDescribesItselfInItsOwnSyntax() throws Exception {
        String line = "r:200 min:500 y:..40 b:oak_planks,#redstone t:2w3d u:Steve sort:size";

        assertEquals(line, parse(line).describe());
        assertEquals(parse(line).describe(), parse(parse(line).describe()).describe());
    }

    @Test
    void sortDirectionsAndAliases() throws Exception {
        LookupQuery sizeDefault = parse("sort:size");
        assertEquals(LookupQuery.Sort.SIZE, sizeDefault.sort);
        assertNull(sizeDefault.sortAscending);
        assertEquals("sort:size", sizeDefault.describe());

        LookupQuery sizeDesc = parse("sort:size:desc");
        assertEquals(LookupQuery.Sort.SIZE, sizeDesc.sort);
        assertNull(sizeDesc.sortAscending);
        assertEquals("sort:size", sizeDesc.describe());

        LookupQuery sizeAsc = parse("sort:size:asc");
        assertEquals(LookupQuery.Sort.SIZE, sizeAsc.sort);
        assertEquals(Boolean.TRUE, sizeAsc.sortAscending);
        assertEquals("sort:size:asc", sizeAsc.describe());
        assertEquals("sort:size:asc", parse(sizeAsc.describe()).describe());

        LookupQuery small = parse("sort:small");
        assertEquals(LookupQuery.Sort.SIZE, small.sort);
        assertEquals(Boolean.TRUE, small.sortAscending);
        assertEquals("sort:size:asc", small.describe());

        LookupQuery distDesc = parse("sort:dist:desc");
        assertEquals(LookupQuery.Sort.DISTANCE, distDesc.sort);
        assertEquals(Boolean.FALSE, distDesc.sortAscending);
        assertEquals("sort:distance:desc", distDesc.describe());
        assertEquals("sort:distance:desc", parse(distDesc.describe()).describe());

        LookupQuery far = parse("sort:far");
        assertEquals(LookupQuery.Sort.DISTANCE, far.sort);
        assertEquals(Boolean.FALSE, far.sortAscending);

        LookupQuery idDesc = parse("sort:id:desc");
        assertEquals(LookupQuery.Sort.ID, idDesc.sort);
        assertEquals(Boolean.FALSE, idDesc.sortAscending);
        assertEquals("sort:id:desc", idDesc.describe());

        assertThrows(LookupParser.ParseException.class, () -> parse("sort:size:sideways"));

        // Switching from a radius to r:#global clears radius so SQL does not reject it.
        LookupQuery globalAfterRadius = parse("r:64 r:#global");
        assertTrue(globalAfterRadius.global);
        assertNull(globalAfterRadius.radius);
    }

    @Test
    void timeSpans() {
        assertEquals(3600, TimeSpan.parseSeconds("1h"));
        assertEquals(90 * 60, TimeSpan.parseSeconds("1.5h"));
        assertEquals(7 * 86400 + 2 * 86400 + 6 * 3600, TimeSpan.parseSeconds("1w,2d,6h"));
        assertThrows(IllegalArgumentException.class, () -> TimeSpan.parseSeconds("7"));
        assertThrows(IllegalArgumentException.class, () -> TimeSpan.parseSeconds("d7"));
        assertEquals("3d 4h", TimeSpan.describe(3 * 86400 + 4 * 3600 + 59));
        assertEquals("45s", TimeSpan.describe(45));
        assertEquals("2w", TimeSpan.describe(14 * 86400));
    }
}
