package com.mcwiz.bukkit;

import com.mcwiz.query.LookupParser;
import com.mcwiz.query.LookupQuery;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class McwizCommandNearTest {
    @Test
    void defaultsToRadiusAndDistanceSort() throws Exception {
        LookupQuery query = LookupParser.parse(McwizCommand.nearArgs(new String[0], 64));
        assertEquals(64, query.radius);
        assertEquals(LookupQuery.Sort.DISTANCE, query.sort);
        assertEquals("r:64 sort:distance", query.describe());
    }

    @Test
    void explicitSortInNearOverridesDefaultDistanceSort() throws Exception {
        LookupQuery query = LookupParser.parse(McwizCommand.nearArgs(new String[]{"r:2000", "sort:size"}, 64));
        assertEquals(2000, query.radius);
        assertEquals(LookupQuery.Sort.SIZE, query.sort);
        assertNull(query.sortAscending);
        assertEquals("r:2000 sort:size", query.describe());
    }

    @Test
    void bareRadiusAndExplicitSortDirection() throws Exception {
        LookupQuery query = LookupParser.parse(McwizCommand.nearArgs(new String[]{"2000", "sort:size:asc"}, 64));
        assertEquals(2000, query.radius);
        assertEquals(LookupQuery.Sort.SIZE, query.sort);
        assertEquals(Boolean.TRUE, query.sortAscending);
        assertEquals("r:2000 sort:size:asc", query.describe());
    }

    @Test
    void secondBareNumberActsAsPageNotRadius() throws Exception {
        LookupQuery query = LookupParser.parse(McwizCommand.nearArgs(new String[]{"200", "2"}, 64));
        assertEquals(200, query.radius);
        assertEquals(2, query.page);
        assertEquals(LookupQuery.Sort.DISTANCE, query.sort);
    }

    @Test
    void globalOverrideDoesNotLeaveConflictingRadiusOrDistanceSort() throws Exception {
        LookupQuery query = LookupParser.parse(McwizCommand.nearArgs(new String[]{"r:#global"}, 64));
        assertTrue(query.global);
        assertNull(query.radius);
        assertNull(query.sort);
    }
}
