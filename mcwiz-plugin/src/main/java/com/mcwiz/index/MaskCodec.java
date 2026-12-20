package com.mcwiz.index;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.BitSet;
import java.util.zip.DataFormatException;
import java.util.zip.Deflater;
import java.util.zip.Inflater;

/**
 * The masks of the index, as the Python indexer writes them ({@code mcwiz_data.index.store}).
 *
 * <p>A tile is 64 x 64 x 64 voxels. Bit {@code i} of a tile mask is the voxel
 * {@code x = i >> 12, y = (i >> 6) & 63, z = i & 63}; bit {@code i} of a column mask is the column
 * {@code x = i >> 6, z = i & 63}. Bit {@code i} sits in byte {@code i / 8} at position
 * {@code i % 8}, which is the layout of {@link BitSet#toByteArray()}, and the bytes are deflated
 * with zlib. The order is easy to get wrong between the two languages, so both test suites read
 * the same fixture ({@code index_masks.json}).
 */
public final class MaskCodec {
    public static final int TILE = 64;
    public static final int TILE_VOXELS = TILE * TILE * TILE;
    public static final int TILE_COLUMNS = TILE * TILE;

    private MaskCodec() {
    }

    /** Bit index of a voxel given by its coordinates inside the tile. */
    public static int voxelBit(int x, int y, int z) {
        return ((x << 6) | y) << 6 | z;
    }

    /** Bit index of a column given by its coordinates inside the tile. */
    public static int columnBit(int x, int z) {
        return (x << 6) | z;
    }

    public static int bitX(int bit) {
        return bit >> 12;
    }

    public static int bitY(int bit) {
        return (bit >> 6) & 63;
    }

    public static int bitZ(int bit) {
        return bit & 63;
    }

    /** The mask stored in a blob, empty for a missing one. */
    public static BitSet decodeBits(byte[] blob) {
        if (blob == null) {
            return new BitSet();
        }
        return BitSet.valueOf(inflate(blob));
    }

    /** The blob of a mask of {@code bits} bits; a mask is always stored at its full length. */
    public static byte[] encodeBits(BitSet mask, int bits) {
        byte[] raw = new byte[(bits + 7) / 8];
        byte[] set = mask.toByteArray();
        System.arraycopy(set, 0, raw, 0, Math.min(set.length, raw.length));
        return deflate(raw);
    }

    /** Material ids, one per set bit of a tile's player mask in bit order. */
    public static int[] decodeKinds(byte[] blob) {
        if (blob == null) {
            return new int[0];
        }
        ByteBuffer buffer = ByteBuffer.wrap(inflate(blob)).order(ByteOrder.LITTLE_ENDIAN);
        int[] kinds = new int[buffer.remaining() / 2];
        for (int i = 0; i < kinds.length; i++) {
            kinds[i] = buffer.getShort() & 0xFFFF;
        }
        return kinds;
    }

    public static byte[] encodeKinds(int[] kinds) {
        ByteBuffer buffer = ByteBuffer.allocate(kinds.length * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (int kind : kinds) {
            buffer.putShort((short) kind);
        }
        return deflate(buffer.array());
    }

    static byte[] inflate(byte[] blob) {
        Inflater inflater = new Inflater();
        inflater.setInput(blob);
        ByteArrayOutputStream out = new ByteArrayOutputStream(Math.max(blob.length * 4, 1024));
        byte[] buffer = new byte[8192];
        try {
            while (!inflater.finished()) {
                int read = inflater.inflate(buffer);
                if (read == 0 && (inflater.needsInput() || inflater.needsDictionary())) {
                    throw new IllegalArgumentException("Truncated mask blob");
                }
                out.write(buffer, 0, read);
            }
        } catch (DataFormatException e) {
            throw new IllegalArgumentException("Mask blob is not zlib data", e);
        } finally {
            inflater.end();
        }
        return out.toByteArray();
    }

    static byte[] deflate(byte[] raw) {
        Deflater deflater = new Deflater();
        deflater.setInput(raw);
        deflater.finish();
        ByteArrayOutputStream out = new ByteArrayOutputStream(Math.max(raw.length / 8, 64));
        byte[] buffer = new byte[8192];
        while (!deflater.finished()) {
            out.write(buffer, 0, deflater.deflate(buffer));
        }
        deflater.end();
        return out.toByteArray();
    }
}
