package com.mcwiz.index;

import com.mcwiz.query.LookupSql;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The index file: one SQLite database in the format {@code mcwiz_index_v1}, the same file the
 * offline indexer writes. See {@code index_schema.sql} for the tables.
 *
 * <p>Every method talks to the database and may take milliseconds to seconds, so none of them
 * belongs on the server thread. The methods are synchronized, one caller at a time.
 */
public final class IndexStore implements AutoCloseable {
    public static final String FORMAT = "mcwiz_index_v1";

    /** A material of an object and how many of its blocks are of it. */
    public record MaterialShare(String material, int voxels) {
    }

    /** A player who placed blocks of an object, as far as a block log could tell. */
    public record Author(String user, String uuid, int blocks, long firstAt, long lastAt) {
    }

    /** The voxels of an object inside one tile. */
    public record Part(int tx, int ty, int tz, BitSet mask) {
    }

    /** A world of the index and how much of it is known. */
    public record WorldStats(int id, String name, int scannedColumns, int dirtyColumns, int tiles,
                             long playerVoxels, int objects, long objectVoxels) {
    }

    /**
     * What the index knows about one block.
     *
     * @param objectId  the object the block belongs to, or null
     * @param player    whether the detector calls the block a player's, in an object or not
     * @param scannedAt unix seconds of the scan that read the block's column, 0 if none has
     */
    public record VoxelInfo(Long objectId, boolean player, long scannedAt) {
    }

    private final Connection connection;
    private final Path path;
    private final Map<Integer, Integer> yMinOfWorld = new LinkedHashMap<>();

    private IndexStore(Connection connection, Path path) {
        this.connection = connection;
        this.path = path;
    }

    /** Opens an index, creating an empty one when the file does not exist. */
    public static IndexStore open(Path path) throws SQLException, IOException {
        try {
            Class.forName("org.sqlite.JDBC");
        } catch (ClassNotFoundException e) {
            throw new SQLException("This server has no SQLite driver (org.sqlite.JDBC)", e);
        }
        if (path.getParent() != null) {
            Files.createDirectories(path.getParent());
        }
        Connection connection = DriverManager.getConnection("jdbc:sqlite:" + path.toAbsolutePath());
        IndexStore store = new IndexStore(connection, path);
        try {
            try (Statement statement = connection.createStatement()) {
                // WAL lets the indexer or the scanner write while lookups read.
                statement.execute("PRAGMA journal_mode=WAL");
                statement.execute("PRAGMA synchronous=NORMAL");
                statement.execute("PRAGMA busy_timeout=5000");
            }
            store.createTables();
            store.upgrade();
            String format = store.meta("format");
            if (format == null) {
                store.setMeta("format", FORMAT);
                store.setMeta("grouping_version", "1");
                store.setMeta("min_object_voxels", "4");
            } else if (!FORMAT.equals(format)) {
                throw new SQLException(path + " is an index of format '" + format + "', this plugin reads " + FORMAT);
            }
        } catch (SQLException | IOException | RuntimeException e) {
            connection.close();
            throw e;
        }
        return store;
    }

    private void createTables() throws SQLException, IOException {
        StringBuilder script = new StringBuilder();
        try (InputStream in = IndexStore.class.getResourceAsStream("/mcwiz/index_schema.sql")) {
            if (in == null) {
                throw new IOException("mcwiz/index_schema.sql is missing from the jar");
            }
            BufferedReader reader = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8));
            for (String line = reader.readLine(); line != null; line = reader.readLine()) {
                // Comments go first: one of them may hold a semicolon.
                if (!line.trim().startsWith("--")) {
                    script.append(line).append('\n');
                }
            }
        }
        try (Statement statement = connection.createStatement()) {
            for (String sql : script.toString().split(";")) {
                if (!sql.trim().isEmpty()) {
                    statement.executeUpdate(sql);
                }
            }
        }
    }

    /** Brings an index of an earlier build of this format up to date. */
    private void upgrade() throws SQLException {
        boolean windows = false;
        try (Statement statement = connection.createStatement();
             ResultSet rows = statement.executeQuery("PRAGMA table_info(dirty_column)")) {
            while (rows.next()) {
                windows |= "windows".equals(rows.getString(2));
            }
        }
        if (!windows) {
            // An index made before the dirty queue knew which tiles of a stack changed.
            try (Statement statement = connection.createStatement()) {
                statement.executeUpdate("ALTER TABLE dirty_column ADD COLUMN windows INTEGER NOT NULL DEFAULT 0");
            }
        }
    }

    public Path path() {
        return path;
    }

    public synchronized String meta(String key) throws SQLException {
        try (PreparedStatement statement = connection.prepareStatement("SELECT value FROM meta WHERE key = ?")) {
            statement.setString(1, key);
            try (ResultSet rows = statement.executeQuery()) {
                return rows.next() ? rows.getString(1) : null;
            }
        }
    }

    public synchronized void setMeta(String key, String value) throws SQLException {
        try (PreparedStatement statement = connection.prepareStatement(
                "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value")) {
            statement.setString(1, key);
            statement.setString(2, value);
            statement.executeUpdate();
        }
    }

    /** The id of a world by its name, or null when the index has never seen it. */
    public synchronized Integer worldId(String name) throws SQLException {
        try (PreparedStatement statement = connection.prepareStatement("SELECT id FROM world WHERE name = ?")) {
            statement.setString(1, name);
            try (ResultSet rows = statement.executeQuery()) {
                return rows.next() ? rows.getInt(1) : null;
            }
        }
    }

    /** The id of a world by its name, adding the world when the index does not know it. */
    public synchronized int worldIdOrCreate(String name, String uid, int yMin, int yMax) throws SQLException {
        Integer known = worldId(name);
        if (known != null) {
            return known;
        }
        try (PreparedStatement statement = connection.prepareStatement(
                "INSERT INTO world (name, uid, y_min, y_max) VALUES (?, ?, ?, ?)", Statement.RETURN_GENERATED_KEYS)) {
            statement.setString(1, name);
            statement.setString(2, uid);
            statement.setInt(3, yMin);
            statement.setInt(4, yMax);
            statement.executeUpdate();
            try (ResultSet keys = statement.getGeneratedKeys()) {
                keys.next();
                return keys.getInt(1);
            }
        }
    }

    /** Lowest block height of a world, which is where its tiles start counting. */
    public synchronized int yMin(int worldId) throws SQLException {
        Integer cached = yMinOfWorld.get(worldId);
        if (cached != null) {
            return cached;
        }
        try (PreparedStatement statement = connection.prepareStatement("SELECT y_min FROM world WHERE id = ?")) {
            statement.setInt(1, worldId);
            try (ResultSet rows = statement.executeQuery()) {
                int yMin = rows.next() ? rows.getInt(1) : -64;
                yMinOfWorld.put(worldId, yMin);
                return yMin;
            }
        }
    }

    /** Material id by name, for every material the index holds. */
    public synchronized Map<String, Integer> materialIds() throws SQLException {
        Map<String, Integer> ids = new LinkedHashMap<>();
        try (Statement statement = connection.createStatement();
             ResultSet rows = statement.executeQuery("SELECT name, id FROM material ORDER BY name")) {
            while (rows.next()) {
                ids.put(rows.getString(1), rows.getInt(2));
            }
        }
        return ids;
    }

    public synchronized boolean hasAuthors() throws SQLException {
        try (Statement statement = connection.createStatement();
             ResultSet rows = statement.executeQuery("SELECT 1 FROM object_author WHERE user NOT LIKE '#%' LIMIT 1")) {
            return rows.next();
        }
    }

    public synchronized List<WorldStats> worlds() throws SQLException {
        List<WorldStats> worlds = new ArrayList<>();
        try (Statement statement = connection.createStatement();
             ResultSet rows = statement.executeQuery("SELECT id, name FROM world ORDER BY id")) {
            while (rows.next()) {
                int id = rows.getInt(1);
                worlds.add(new WorldStats(
                        id, rows.getString(2),
                        (int) count("SELECT COUNT(*) FROM scan_column WHERE world_id = ?", id),
                        (int) count("SELECT COUNT(*) FROM dirty_column WHERE world_id = ?", id),
                        (int) count("SELECT COUNT(*) FROM tile WHERE world_id = ?", id),
                        count("SELECT COALESCE(SUM(player_voxels), 0) FROM tile WHERE world_id = ?", id),
                        (int) count("SELECT COUNT(*) FROM object WHERE world_id = ?", id),
                        count("SELECT COALESCE(SUM(voxels), 0) FROM object WHERE world_id = ?", id)));
            }
        }
        return worlds;
    }

    private long count(String sql, int worldId) throws SQLException {
        try (PreparedStatement statement = connection.prepareStatement(sql)) {
            statement.setInt(1, worldId);
            try (ResultSet rows = statement.executeQuery()) {
                return rows.next() ? rows.getLong(1) : 0;
            }
        }
    }

    private static final String OBJECT_COLUMNS =
            "o.id, o.world_id, w.name, o.voxels, o.tiles, o.min_x, o.min_y, o.min_z, o.max_x, o.max_y, o.max_z,"
                    + " o.cx, o.cy, o.cz, o.first_seen, o.updated_at";

    private static IndexObject readObject(ResultSet rows) throws SQLException {
        return new IndexObject(
                rows.getLong(1), rows.getInt(2), rows.getString(3), rows.getInt(4), rows.getInt(5),
                rows.getInt(6), rows.getInt(7), rows.getInt(8), rows.getInt(9), rows.getInt(10), rows.getInt(11),
                rows.getDouble(12), rows.getDouble(13), rows.getDouble(14), rows.getLong(15), rows.getLong(16));
    }

    public synchronized IndexObject object(long id) throws SQLException {
        try (PreparedStatement statement = connection.prepareStatement(
                "SELECT " + OBJECT_COLUMNS + " FROM object o JOIN world w ON w.id = o.world_id WHERE o.id = ?")) {
            statement.setLong(1, id);
            try (ResultSet rows = statement.executeQuery()) {
                return rows.next() ? readObject(rows) : null;
            }
        }
    }

    public synchronized int countObjects(LookupSql sql) throws SQLException {
        try (PreparedStatement statement = connection.prepareStatement(
                "SELECT COUNT(*) FROM object o WHERE " + sql.where)) {
            bind(statement, sql.whereParams, 1);
            try (ResultSet rows = statement.executeQuery()) {
                return rows.next() ? rows.getInt(1) : 0;
            }
        }
    }

    public synchronized List<IndexObject> lookup(LookupSql sql, int limit, int offset) throws SQLException {
        List<IndexObject> objects = new ArrayList<>();
        try (PreparedStatement statement = connection.prepareStatement(
                "SELECT " + OBJECT_COLUMNS + " FROM object o JOIN world w ON w.id = o.world_id WHERE " + sql.where
                        + " ORDER BY " + sql.orderBy + " LIMIT ? OFFSET ?")) {
            int next = bind(statement, sql.whereParams, 1);
            next = bind(statement, sql.orderParams, next);
            statement.setInt(next, limit);
            statement.setInt(next + 1, offset);
            try (ResultSet rows = statement.executeQuery()) {
                while (rows.next()) {
                    objects.add(readObject(rows));
                }
            }
        }
        return objects;
    }

    private static int bind(PreparedStatement statement, List<Object> params, int first) throws SQLException {
        int index = first;
        for (Object param : params) {
            statement.setObject(index++, param);
        }
        return index;
    }

    /** The materials of an object, most frequent first. */
    public synchronized List<MaterialShare> materials(long objectId, int limit) throws SQLException {
        List<MaterialShare> shares = new ArrayList<>();
        try (PreparedStatement statement = connection.prepareStatement(
                "SELECT m.name, om.voxels FROM object_material om JOIN material m ON m.id = om.material_id"
                        + " WHERE om.object_id = ? ORDER BY om.voxels DESC, m.name LIMIT ?")) {
            statement.setLong(1, objectId);
            statement.setInt(2, limit);
            try (ResultSet rows = statement.executeQuery()) {
                while (rows.next()) {
                    shares.add(new MaterialShare(rows.getString(1), rows.getInt(2)));
                }
            }
        }
        return shares;
    }

    public synchronized List<Author> authors(long objectId, int limit) throws SQLException {
        List<Author> authors = new ArrayList<>();
        try (PreparedStatement statement = connection.prepareStatement(
                "SELECT user, uuid, blocks, COALESCE(first_at, 0), COALESCE(last_at, 0) FROM object_author"
                        + " WHERE object_id = ? ORDER BY blocks DESC, user LIMIT ?")) {
            statement.setLong(1, objectId);
            statement.setInt(2, limit);
            try (ResultSet rows = statement.executeQuery()) {
                while (rows.next()) {
                    authors.add(new Author(rows.getString(1), rows.getString(2), rows.getInt(3),
                            rows.getLong(4), rows.getLong(5)));
                }
            }
        }
        return authors;
    }

    /** The user under which the blocks without a known placer are counted. */
    public static final String UNKNOWN_AUTHOR = "#unknown";

    /**
     * The next object nobody has asked a block log about: the one changed last, among those of a
     * size worth asking for. Null when there is none.
     */
    public synchronized Long unattributed(int minVoxels, int maxVoxels) throws SQLException {
        try (PreparedStatement statement = connection.prepareStatement(
                "SELECT o.id FROM object o WHERE o.voxels BETWEEN ? AND ? AND NOT EXISTS"
                        + " (SELECT 1 FROM object_author a WHERE a.object_id = o.id) ORDER BY o.updated_at DESC, o.id LIMIT 1")) {
            statement.setInt(1, minVoxels);
            statement.setInt(2, maxVoxels);
            try (ResultSet rows = statement.executeQuery()) {
                return rows.next() ? rows.getLong(1) : null;
            }
        }
    }

    /**
     * Replaces what is known about who built an object. Nothing is written when the object is
     * gone or changed after {@code seenAt}: the answer would be about voxels it no longer has.
     */
    public synchronized boolean setAuthors(long objectId, long seenAt, List<Author> authors) throws SQLException {
        connection.setAutoCommit(false);
        try {
            try (PreparedStatement check = connection.prepareStatement("SELECT updated_at FROM object WHERE id = ?")) {
                check.setLong(1, objectId);
                try (ResultSet rows = check.executeQuery()) {
                    if (!rows.next() || rows.getLong(1) != seenAt) {
                        connection.rollback();
                        return false;
                    }
                }
            }
            try (PreparedStatement delete = connection.prepareStatement("DELETE FROM object_author WHERE object_id = ?")) {
                delete.setLong(1, objectId);
                delete.executeUpdate();
            }
            try (PreparedStatement insert = connection.prepareStatement(
                    "INSERT INTO object_author (object_id, user, uuid, blocks, first_at, last_at) VALUES (?, ?, ?, ?, ?, ?)")) {
                for (Author author : authors) {
                    insert.setLong(1, objectId);
                    insert.setString(2, author.user());
                    insert.setString(3, author.uuid());
                    insert.setInt(4, author.blocks());
                    insert.setObject(5, author.firstAt() == 0 ? null : author.firstAt());
                    insert.setObject(6, author.lastAt() == 0 ? null : author.lastAt());
                    insert.addBatch();
                }
                insert.executeBatch();
            }
            connection.commit();
            return true;
        } catch (SQLException | RuntimeException e) {
            connection.rollback();
            throw e;
        } finally {
            connection.setAutoCommit(true);
        }
    }

    /** The voxels of an object, tile by tile. */
    public synchronized List<Part> parts(long objectId) throws SQLException {
        List<Part> parts = new ArrayList<>();
        try (PreparedStatement statement = connection.prepareStatement(
                "SELECT tx, ty, tz, mask FROM object_part WHERE object_id = ? ORDER BY tx, ty, tz")) {
            statement.setLong(1, objectId);
            try (ResultSet rows = statement.executeQuery()) {
                while (rows.next()) {
                    parts.add(new Part(rows.getInt(1), rows.getInt(2), rows.getInt(3),
                            MaskCodec.decodeBits(rows.getBytes(4))));
                }
            }
        }
        return parts;
    }

    /** A part of an object as the overlay lists it: its tile, its blocks, and its object's size and revision. */
    public record AreaPart(long objectId, int tx, int ty, int tz, int partVoxels, int objectVoxels, long updatedAt) {
    }

    /**
     * Sums over the parts of an area that change whenever anything in it does: a part added or
     * removed, an object regrouped or grown. Two equal fingerprints mean an unchanged area.
     */
    public record AreaFingerprint(long parts, long revisions, long latest, long voxels, long keys) {
    }

    /** The mask of one part exactly as the index stores it (deflated), and its object's {@code updated_at}. */
    public record StoredMask(byte[] mask, long updatedAt) {
    }

    // The tiles of an area are read through object_part_by_tile in one query, the parts first and
    // their objects by id: without the hints, SQLite may walk object_by_size instead and look up the
    // parts of every object of the world.
    private static final String AREA_FROM = " FROM object_part p INDEXED BY object_part_by_tile"
            + " CROSS JOIN object o ON o.id = p.object_id"
            + " WHERE p.world_id = ? AND p.tx BETWEEN ? AND ? AND p.tz BETWEEN ? AND ? AND o.voxels >= ?";
    static final String AREA_PARTS_SQL =
            "SELECT p.object_id, p.tx, p.ty, p.tz, p.voxels, o.voxels, o.updated_at" + AREA_FROM;
    static final String AREA_FINGERPRINT_SQL = "SELECT COUNT(*), COALESCE(SUM(o.updated_at), 0),"
            + " COALESCE(MAX(o.updated_at), 0), COALESCE(SUM(p.voxels), 0) + COALESCE(SUM(o.voxels), 0),"
            + " COALESCE(SUM(p.object_id * 65599 + (p.tx * 31 + p.ty) * 31 + p.tz), 0)" + AREA_FROM;

    /**
     * The parts in a rectangle of tile columns, all heights, of objects of at least
     * {@code minObjectVoxels} blocks. Both ends of each range are included; the order is the index's.
     */
    public synchronized List<AreaPart> partsInArea(int worldId, int txMin, int txMax, int tzMin, int tzMax,
                                                   int minObjectVoxels) throws SQLException {
        List<AreaPart> parts = new ArrayList<>();
        try (PreparedStatement statement = connection.prepareStatement(AREA_PARTS_SQL)) {
            bindArea(statement, worldId, txMin, txMax, tzMin, tzMax, minObjectVoxels);
            try (ResultSet rows = statement.executeQuery()) {
                while (rows.next()) {
                    parts.add(new AreaPart(rows.getLong(1), rows.getInt(2), rows.getInt(3), rows.getInt(4),
                            rows.getInt(5), rows.getInt(6), rows.getLong(7)));
                }
            }
        }
        return parts;
    }

    /** The fingerprint of the parts {@link #partsInArea} would return, without reading them out. */
    public synchronized AreaFingerprint areaFingerprint(int worldId, int txMin, int txMax, int tzMin, int tzMax,
                                                        int minObjectVoxels) throws SQLException {
        try (PreparedStatement statement = connection.prepareStatement(AREA_FINGERPRINT_SQL)) {
            bindArea(statement, worldId, txMin, txMax, tzMin, tzMax, minObjectVoxels);
            try (ResultSet rows = statement.executeQuery()) {
                rows.next();
                return new AreaFingerprint(rows.getLong(1), rows.getLong(2), rows.getLong(3), rows.getLong(4),
                        rows.getLong(5));
            }
        }
    }

    private static void bindArea(PreparedStatement statement, int worldId, int txMin, int txMax, int tzMin,
                                 int tzMax, int minObjectVoxels) throws SQLException {
        statement.setInt(1, worldId);
        statement.setInt(2, txMin);
        statement.setInt(3, txMax);
        statement.setInt(4, tzMin);
        statement.setInt(5, tzMax);
        statement.setInt(6, minObjectVoxels);
    }

    /** The stored mask blob of one part and its object's revision, or null when there is no such part. */
    public synchronized StoredMask storedMask(long objectId, int tx, int ty, int tz) throws SQLException {
        try (PreparedStatement statement = connection.prepareStatement(
                "SELECT p.mask, o.updated_at FROM object_part p JOIN object o ON o.id = p.object_id"
                        + " WHERE p.object_id = ? AND p.tx = ? AND p.ty = ? AND p.tz = ?")) {
            statement.setLong(1, objectId);
            statement.setInt(2, tx);
            statement.setInt(3, ty);
            statement.setInt(4, tz);
            try (ResultSet rows = statement.executeQuery()) {
                return rows.next() ? new StoredMask(rows.getBytes(1), rows.getLong(2)) : null;
            }
        }
    }

    /** What the index holds at one block: the object it belongs to, if any. */
    public synchronized VoxelInfo voxelAt(int worldId, int x, int y, int z) throws SQLException {
        int yMin = yMin(worldId);
        int tx = Math.floorDiv(x, MaskCodec.TILE);
        int ty = Math.floorDiv(y - yMin, MaskCodec.TILE);
        int tz = Math.floorDiv(z, MaskCodec.TILE);
        int bit = MaskCodec.voxelBit(Math.floorMod(x, MaskCodec.TILE), Math.floorMod(y - yMin, MaskCodec.TILE),
                Math.floorMod(z, MaskCodec.TILE));
        try (PreparedStatement statement = connection.prepareStatement(
                "SELECT object_id, mask FROM object_part WHERE world_id = ? AND tx = ? AND ty = ? AND tz = ?")) {
            statement.setInt(1, worldId);
            statement.setInt(2, tx);
            statement.setInt(3, ty);
            statement.setInt(4, tz);
            try (ResultSet rows = statement.executeQuery()) {
                while (rows.next()) {
                    if (MaskCodec.decodeBits(rows.getBytes(2)).get(bit)) {
                        return new VoxelInfo(rows.getLong(1), true, scannedAt(worldId, tx, tz));
                    }
                }
            }
        }
        boolean player = false;
        try (PreparedStatement statement = connection.prepareStatement(
                "SELECT player FROM tile WHERE world_id = ? AND tx = ? AND ty = ? AND tz = ?")) {
            statement.setInt(1, worldId);
            statement.setInt(2, tx);
            statement.setInt(3, ty);
            statement.setInt(4, tz);
            try (ResultSet rows = statement.executeQuery()) {
                if (rows.next()) {
                    player = MaskCodec.decodeBits(rows.getBytes(1)).get(bit);
                }
            }
        }
        return new VoxelInfo(null, player, scannedAt(worldId, tx, tz));
    }

    /** When the column stack of a tile was last read, in unix seconds, or 0 if it never was. */
    public synchronized long scannedAt(int worldId, int tx, int tz) throws SQLException {
        try (PreparedStatement statement = connection.prepareStatement(
                "SELECT scanned_at FROM scan_column WHERE world_id = ? AND tx = ? AND tz = ?")) {
            statement.setInt(1, worldId);
            statement.setInt(2, tx);
            statement.setInt(3, tz);
            try (ResultSet rows = statement.executeQuery()) {
                return rows.next() ? rows.getLong(1) : 0;
            }
        }
    }

    /** For the code that writes the index (the scanner); lookups have no use for it. */
    public Connection connection() {
        return connection;
    }

    @Override
    public synchronized void close() throws SQLException {
        connection.close();
    }
}
