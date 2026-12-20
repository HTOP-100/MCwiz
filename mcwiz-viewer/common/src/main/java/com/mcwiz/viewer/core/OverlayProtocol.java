package com.mcwiz.viewer.core;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/**
 * The messages between the viewer and the MCwiz plugin, on the plugin channel {@link #CHANNEL}.
 *
 * <p>A message is one byte of type and a body written with {@link DataOutputStream}: big-endian numbers,
 * {@code writeUTF} strings. What is shown is the index of the plugin: the blocks the detector calls a player's,
 * cut into objects, each object cut into parts by the tiles of the detector's grid. A tile is 64 x 64 x 64 blocks,
 * {@code tx = floor(x / 64)}, {@code tz = floor(z / 64)}, {@code ty = floor((y - yMin) / 64)}. A part is the
 * voxels of one object inside one tile; its mask is 262144 bits, bit {@code ((x * 64) + y) * 64 + z} of the local
 * coordinates, bit i in byte i / 8 at position i % 8, deflated with zlib. That is the form the index stores, so the
 * plugin passes the stored bytes on untouched.
 *
 * <p>The exchange: the client says {@link #HELLO} once it is in a world and the overlay is on. The server answers
 * {@link #WELCOME} and sends the parts around the player as a snapshot ({@link #INDEX_BEGIN}, any number of
 * {@link #INDEX_ROWS}, {@link #INDEX_END}); a new snapshot replaces the one before, and the server sends one again
 * when the player has moved or the index has changed there. The client asks for the masks it wants with
 * {@link #REQUEST}, nearest first, and gets a {@link #PART} for each, in pieces of at most
 * {@link #MAX_PIECE_BYTES} when a mask is larger. {@link #BYE} ends it.
 *
 * <p>The class has no Minecraft dependencies; the plugin has its own copy of the encoding.
 */
public final class OverlayProtocol {
    public static final String CHANNEL_NAMESPACE = "mcwiz";
    public static final String CHANNEL_PATH = "overlay";
    public static final String CHANNEL = CHANNEL_NAMESPACE + ":" + CHANNEL_PATH;
    public static final int VERSION = 1;
    public static final int TILE = 64;
    public static final int TILE_BITS = TILE * TILE * TILE;
    public static final int TILE_BYTES = TILE_BITS / 8;
    /** A plugin message is kept under this size; an older server refuses larger ones. */
    public static final int MAX_PIECE_BYTES = 24_000;
    public static final int MAX_ROWS_PER_MESSAGE = 500;
    public static final int MAX_REQUESTS_PER_MESSAGE = 64;

    // Client to server.
    public static final int HELLO = 1;
    public static final int REQUEST = 2;
    public static final int BYE = 3;
    // Server to client.
    public static final int WELCOME = 16;
    public static final int INDEX_BEGIN = 17;
    public static final int INDEX_ROWS = 18;
    public static final int INDEX_END = 19;
    public static final int PART = 20;
    public static final int NOTICE = 21;

    /** One part of one object in one state. {@code revision} changes whenever the object does. */
    public record PartKey(long objectId, int tx, int ty, int tz, long revision) {
    }

    public record IndexRow(PartKey key, int partVoxels, int objectVoxels) {
    }

    public record Welcome(int version, int yMin, int maxRadius, String bundle) {
    }

    public record PartPiece(PartKey key, boolean present, int totalBytes, int offset, byte[] bytes) {
    }

    public static byte[] hello(int radiusBlocks) {
        return write(HELLO, out -> {
            out.writeInt(VERSION);
            out.writeInt(radiusBlocks);
        });
    }

    public static byte[] bye() {
        return write(BYE, out -> {
        });
    }

    public static byte[] request(List<PartKey> keys) {
        return write(REQUEST, out -> {
            out.writeInt(keys.size());
            for (PartKey key : keys) {
                writeKey(out, key);
            }
        });
    }

    public static byte[] welcome(Welcome welcome) {
        return write(WELCOME, out -> {
            out.writeInt(welcome.version());
            out.writeInt(welcome.yMin());
            out.writeInt(welcome.maxRadius());
            out.writeUTF(welcome.bundle());
        });
    }

    public static byte[] indexBegin(int sequence, int total) {
        return write(INDEX_BEGIN, out -> {
            out.writeInt(sequence);
            out.writeInt(total);
        });
    }

    public static byte[] indexRows(int sequence, List<IndexRow> rows) {
        return write(INDEX_ROWS, out -> {
            out.writeInt(sequence);
            out.writeInt(rows.size());
            for (IndexRow row : rows) {
                writeKey(out, row.key());
                out.writeInt(row.partVoxels());
                out.writeInt(row.objectVoxels());
            }
        });
    }

    public static byte[] indexEnd(int sequence) {
        return write(INDEX_END, out -> out.writeInt(sequence));
    }

    public static byte[] part(PartPiece piece) {
        return write(PART, out -> {
            writeKey(out, piece.key());
            out.writeBoolean(piece.present());
            out.writeInt(piece.totalBytes());
            out.writeInt(piece.offset());
            out.writeInt(piece.bytes().length);
            out.write(piece.bytes());
        });
    }

    public static byte[] notice(String text) {
        return write(NOTICE, out -> out.writeUTF(text));
    }

    /** The type of a message, or -1 for an empty one. */
    public static int type(byte[] message) {
        return message.length == 0 ? -1 : message[0] & 0xFF;
    }

    public static DataInputStream body(byte[] message) {
        return new DataInputStream(new ByteArrayInputStream(message, 1, message.length - 1));
    }

    public static int readHelloRadius(byte[] message) throws IOException {
        DataInputStream in = body(message);
        int version = in.readInt();
        if (version != VERSION) throw new IOException("viewer speaks protocol " + version);
        return in.readInt();
    }

    public static List<PartKey> readRequest(byte[] message) throws IOException {
        DataInputStream in = body(message);
        int count = in.readInt();
        if (count < 0 || count > MAX_REQUESTS_PER_MESSAGE) throw new IOException("bad request size " + count);
        List<PartKey> keys = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            keys.add(readKey(in));
        }
        return keys;
    }

    public static Welcome readWelcome(byte[] message) throws IOException {
        DataInputStream in = body(message);
        return new Welcome(in.readInt(), in.readInt(), in.readInt(), in.readUTF());
    }

    /** The sequence number and the announced number of rows of a snapshot. */
    public static int[] readIndexBegin(byte[] message) throws IOException {
        DataInputStream in = body(message);
        return new int[]{in.readInt(), in.readInt()};
    }

    public static int readIndexSequence(byte[] message) throws IOException {
        return body(message).readInt();
    }

    public static List<IndexRow> readIndexRows(byte[] message) throws IOException {
        DataInputStream in = body(message);
        in.readInt();
        int count = in.readInt();
        if (count < 0 || count > MAX_ROWS_PER_MESSAGE) throw new IOException("bad row count " + count);
        List<IndexRow> rows = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            rows.add(new IndexRow(readKey(in), in.readInt(), in.readInt()));
        }
        return rows;
    }

    public static PartPiece readPart(byte[] message) throws IOException {
        DataInputStream in = body(message);
        PartKey key = readKey(in);
        boolean present = in.readBoolean();
        int total = in.readInt();
        int offset = in.readInt();
        int length = in.readInt();
        if (total < 0 || total > 2 * TILE_BYTES || offset < 0 || length < 0 || length > MAX_PIECE_BYTES
                || offset + length > total) {
            throw new IOException("bad mask piece " + offset + "+" + length + " of " + total);
        }
        byte[] bytes = new byte[length];
        in.readFully(bytes);
        return new PartPiece(key, present, total, offset, bytes);
    }

    public static String readNotice(byte[] message) throws IOException {
        return body(message).readUTF();
    }

    private static void writeKey(DataOutputStream out, PartKey key) throws IOException {
        out.writeLong(key.objectId());
        out.writeInt(key.tx());
        out.writeInt(key.ty());
        out.writeInt(key.tz());
        out.writeLong(key.revision());
    }

    private static PartKey readKey(DataInputStream in) throws IOException {
        return new PartKey(in.readLong(), in.readInt(), in.readInt(), in.readInt(), in.readLong());
    }

    @FunctionalInterface
    private interface Body {
        void write(DataOutputStream out) throws IOException;
    }

    private static byte[] write(int type, Body body) {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream(64);
        try (DataOutputStream out = new DataOutputStream(bytes)) {
            out.writeByte(type);
            body.write(out);
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
        return bytes.toByteArray();
    }

    private OverlayProtocol() {
    }
}
