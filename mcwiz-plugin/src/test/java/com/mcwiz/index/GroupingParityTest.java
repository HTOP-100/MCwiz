package com.mcwiz.index;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Holds the Java grouping to the Python one: an index written by {@code mcwiz-data build-index}
 * must come out the same, row for row, when its objects are thrown away and built again here.
 * Skipped without {@code -PmcwizIndex}.
 */
class GroupingParityTest {
    private static List<String> dump(Connection connection, String sql) throws Exception {
        List<String> lines = new ArrayList<>();
        try (Statement statement = connection.createStatement(); ResultSet rows = statement.executeQuery(sql)) {
            int columns = rows.getMetaData().getColumnCount();
            while (rows.next()) {
                StringBuilder line = new StringBuilder();
                for (int column = 1; column <= columns; column++) {
                    Object value = rows.getObject(column);
                    if (value instanceof byte[]) {
                        value = MaskCodec.decodeBits((byte[]) value);
                    }
                    line.append(value).append('|');
                }
                lines.add(line.toString());
            }
        }
        return lines;
    }

    private static final String OBJECTS = "SELECT id, world_id, voxels, tiles, min_x, min_y, min_z, max_x, max_y, max_z,"
            + " ROUND(cx, 6), ROUND(cy, 6), ROUND(cz, 6) FROM object ORDER BY id";
    private static final String PARTS = "SELECT object_id, tx, ty, tz, voxels, mask FROM object_part"
            + " ORDER BY object_id, tx, ty, tz";
    private static final String MATERIALS = "SELECT object_id, material_id, voxels FROM object_material"
            + " ORDER BY object_id, material_id";

    @Test
    void rebuildsThePythonObjects(@TempDir Path temp) throws Exception {
        String index = System.getProperty("mcwiz.index", "");
        Assumptions.assumeFalse(index.isEmpty(), "no -PmcwizIndex");
        Path copy = temp.resolve("index.db");
        Files.copy(Path.of(index), copy);
        try (IndexStore store = IndexStore.open(copy)) {
            Connection connection = store.connection();
            List<String> objects = dump(connection, OBJECTS), parts = dump(connection, PARTS),
                    materials = dump(connection, MATERIALS);
            Assumptions.assumeFalse(objects.isEmpty(), "the index has no objects");
            int world;
            try (Statement statement = connection.createStatement()) {
                try (ResultSet rows = statement.executeQuery("SELECT MIN(id) FROM world")) {
                    rows.next();
                    world = rows.getInt(1);
                }
                statement.executeUpdate("DELETE FROM object");
                statement.executeUpdate("DELETE FROM object_part");
                statement.executeUpdate("DELETE FROM object_material");
            }
            Grouping.Result result = Grouping.regroup(connection, world, null, 1_700_000_000L, 4);
            System.out.println("regrouped " + result);
            assertEquals(objects, dump(connection, OBJECTS), "objects");
            assertEquals(parts, dump(connection, PARTS), "parts");
            assertEquals(materials, dump(connection, MATERIALS), "materials");

            // A partial regroup of every tile must change nothing: same objects, same ids.
            List<Grouping.TileKey> tiles = new ArrayList<>();
            try (Statement statement = connection.createStatement();
                 ResultSet rows = statement.executeQuery("SELECT tx, ty, tz FROM tile WHERE player_voxels > 0 ORDER BY tx, ty, tz")) {
                while (rows.next()) {
                    tiles.add(new Grouping.TileKey(rows.getInt(1), rows.getInt(2), rows.getInt(3)));
                }
            }
            Grouping.Result one = Grouping.regroup(connection, world, tiles.subList(0, 1), 1_700_000_500L, 4);
            Grouping.Result again = Grouping.regroup(connection, world, tiles, 1_700_001_000L, 4);
            System.out.println("partial " + one + ", every tile " + again);
            assertEquals(0, again.created() + again.removed(), "a regroup of unchanged tiles makes or drops objects");
            assertEquals(objects, dump(connection, OBJECTS), "objects after partial regroups");
            assertEquals(parts, dump(connection, PARTS), "parts after partial regroups");
        }
    }
}
