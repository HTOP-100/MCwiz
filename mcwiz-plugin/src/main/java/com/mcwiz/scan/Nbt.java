package com.mcwiz.scan;

import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Reads the NBT of a chunk, keeping only the parts the scanner asks for.
 *
 * <p>A chunk holds far more than its blocks: light, block entities, height maps, structures. All
 * of that is passed over without building objects for it. Compounds become maps, lists become
 * lists, arrays stay arrays, numbers are boxed, and strings are strings.
 */
final class Nbt {
    private static final int END = 0, BYTE = 1, SHORT = 2, INT = 3, LONG = 4, FLOAT = 5, DOUBLE = 6,
            BYTE_ARRAY = 7, STRING = 8, LIST = 9, COMPOUND = 10, INT_ARRAY = 11, LONG_ARRAY = 12;

    /** Says which entries of the compounds to keep; everything else is skipped unread. */
    interface Filter {
        /**
         * @param depth 0 for the entries of the root compound, 1 for those of a compound inside it
         *              or inside a list in it, and so on
         */
        boolean keep(int depth, String name);
    }

    private Nbt() {
    }

    /** The root compound of uncompressed NBT. */
    static Map<String, Object> read(byte[] data, Filter filter) throws IOException {
        DataInputStream in = new DataInputStream(new ByteArrayInputStream(data));
        int type = in.readUnsignedByte();
        if (type != COMPOUND) {
            throw new IOException("NBT does not start with a compound but with tag " + type);
        }
        in.readUTF();
        return compound(in, filter, 0);
    }

    private static Map<String, Object> compound(DataInputStream in, Filter filter, int depth) throws IOException {
        Map<String, Object> map = new LinkedHashMap<>();
        while (true) {
            int type = in.readUnsignedByte();
            if (type == END) {
                return map;
            }
            String name = in.readUTF();
            if (filter.keep(depth, name)) {
                map.put(name, payload(in, type, filter, depth + 1));
            } else {
                skip(in, type);
            }
        }
    }

    private static Object payload(DataInputStream in, int type, Filter filter, int depth) throws IOException {
        switch (type) {
            case BYTE:
                return in.readByte();
            case SHORT:
                return in.readShort();
            case INT:
                return in.readInt();
            case LONG:
                return in.readLong();
            case FLOAT:
                return in.readFloat();
            case DOUBLE:
                return in.readDouble();
            case BYTE_ARRAY: {
                byte[] bytes = new byte[in.readInt()];
                in.readFully(bytes);
                return bytes;
            }
            case STRING:
                return in.readUTF();
            case LIST: {
                int elementType = in.readUnsignedByte();
                int length = in.readInt();
                List<Object> list = new ArrayList<>(Math.max(length, 0));
                for (int i = 0; i < length; i++) {
                    // A list does not add a level: its compounds are filtered like its parent's siblings.
                    list.add(elementType == COMPOUND ? compound(in, filter, depth)
                            : payload(in, elementType, filter, depth));
                }
                return list;
            }
            case COMPOUND:
                return compound(in, filter, depth);
            case INT_ARRAY: {
                int[] ints = new int[in.readInt()];
                for (int i = 0; i < ints.length; i++) {
                    ints[i] = in.readInt();
                }
                return ints;
            }
            case LONG_ARRAY: {
                long[] longs = new long[in.readInt()];
                for (int i = 0; i < longs.length; i++) {
                    longs[i] = in.readLong();
                }
                return longs;
            }
            default:
                throw new IOException("Unknown NBT tag " + type);
        }
    }

    private static void skip(DataInputStream in, int type) throws IOException {
        switch (type) {
            case BYTE:
                skipFully(in, 1);
                break;
            case SHORT:
                skipFully(in, 2);
                break;
            case INT:
            case FLOAT:
                skipFully(in, 4);
                break;
            case LONG:
            case DOUBLE:
                skipFully(in, 8);
                break;
            case BYTE_ARRAY:
                skipFully(in, in.readInt());
                break;
            case STRING:
                skipFully(in, in.readUnsignedShort());
                break;
            case LIST: {
                int elementType = in.readUnsignedByte();
                int length = in.readInt();
                for (int i = 0; i < length; i++) {
                    skip(in, elementType);
                }
                break;
            }
            case COMPOUND:
                while (true) {
                    int inner = in.readUnsignedByte();
                    if (inner == END) {
                        break;
                    }
                    skipFully(in, in.readUnsignedShort());
                    skip(in, inner);
                }
                break;
            case INT_ARRAY:
                skipFully(in, 4L * in.readInt());
                break;
            case LONG_ARRAY:
                skipFully(in, 8L * in.readInt());
                break;
            default:
                throw new IOException("Unknown NBT tag " + type);
        }
    }

    private static void skipFully(DataInputStream in, long count) throws IOException {
        while (count > 0) {
            long skipped = in.skip(count);
            if (skipped <= 0) {
                throw new IOException("NBT ends in the middle of a tag");
            }
            count -= skipped;
        }
    }
}
