package com.mcwiz.labeler.paper;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;

final class CollaborationProtocol {
    static final String CHANNEL = "mcwiz:label";

    static final int C2S_JOIN = 1;
    static final int C2S_LEAVE = 2;
    static final int C2S_BEGIN_MASK = 3;
    static final int C2S_SET_BOX = 4;
    static final int C2S_SET_BLOCK_TYPE = 5;
    static final int C2S_EXPAND = 6;
    static final int C2S_UNMASK_FACE = 7;
    static final int C2S_INCLUDE_ONE = 8;
    static final int C2S_EXPORT = 9;
    static final int C2S_SELECTION = 10;
    static final int C2S_SET_METADATA = 11;
    static final int C2S_REQUEST_LABEL_INDEX = 12;
    static final int C2S_SET_REVIEW = 13;
    static final int C2S_RAW_MASK_CONFIG_REQUEST = 14;
    static final int C2S_RAW_MASK_TILE_REQUEST = 15;
    static final int C2S_PROPOSAL_MASK_REQUEST = 16;

    static final int S2C_STATUS = 101;
    static final int S2C_ERROR = 102;
    static final int S2C_SELECTION = 103;
    static final int S2C_MASK_SUMMARY = 104;
    static final int S2C_MASK_SNAPSHOT_BEGIN = 105;
    static final int S2C_MASK_SNAPSHOT_CHUNK = 106;
    static final int S2C_LABEL_INDEX = 107;
    static final int S2C_RAW_MASK_CONFIG = 108;
    static final int S2C_RAW_MASK_TILE = 109;
    static final int S2C_PROPOSAL_MASK_BEGIN = 110;
    static final int S2C_PROPOSAL_MASK_CHUNK = 111;

    static DataInputStream input(byte[] payload) {
        return new DataInputStream(new ByteArrayInputStream(payload));
    }

    static byte[] status(String session, long revision, String message) {
        return write(out -> {
            out.writeInt(S2C_STATUS);
            writeString(out, session);
            out.writeLong(revision);
            writeString(out, message);
        });
    }

    static byte[] error(String message) {
        return write(out -> {
            out.writeInt(S2C_ERROR);
            writeString(out, message);
        });
    }

    static byte[] selection(String session, String player, int x0, int y0, int z0, int x1, int y1, int z1) {
        return write(out -> {
            out.writeInt(S2C_SELECTION);
            writeString(out, session);
            writeString(out, player);
            writeBox(out, x0, y0, z0, x1, y1, z1);
        });
    }

    static byte[] maskSummary(LabelSession session) {
        MaskState mask = session.mask();
        return write(out -> {
            out.writeInt(S2C_MASK_SUMMARY);
            writeString(out, session.id());
            out.writeLong(session.revision());
            if (mask == null) {
                out.writeBoolean(false);
            } else {
                out.writeBoolean(true);
                out.writeInt(mask.originX());
                out.writeInt(mask.originY());
                out.writeInt(mask.originZ());
                out.writeInt(mask.width());
                out.writeInt(mask.height());
                out.writeInt(mask.length());
                out.writeInt(mask.includedCount());
            }
        });
    }

    static byte[] maskSnapshotBegin(LabelSession session, int totalBytes, int chunkCount) {
        MaskState mask = session.mask();
        return write(out -> {
            out.writeInt(S2C_MASK_SNAPSHOT_BEGIN);
            writeString(out, session.id());
            out.writeLong(session.revision());
            if (mask == null) {
                out.writeBoolean(false);
            } else {
                out.writeBoolean(true);
                out.writeInt(mask.originX());
                out.writeInt(mask.originY());
                out.writeInt(mask.originZ());
                out.writeInt(mask.width());
                out.writeInt(mask.height());
                out.writeInt(mask.length());
                out.writeInt(mask.includedCount());
                out.writeInt(totalBytes);
                out.writeInt(chunkCount);
            }
        });
    }

    static byte[] maskSnapshotChunk(String session, long revision, int index, int offset, byte[] bytes, int length) {
        return write(out -> {
            out.writeInt(S2C_MASK_SNAPSHOT_CHUNK);
            writeString(out, session);
            out.writeLong(revision);
            out.writeInt(index);
            out.writeInt(offset);
            out.writeInt(length);
            // The chunk is the slice [offset, offset + length) of the payload, not its first bytes.
            out.write(bytes, offset, length);
        });
    }

    static byte[] labelIndex(Iterable<LabelSummary> labels) {
        try {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            DataOutputStream out = new DataOutputStream(bytes);
            out.writeInt(S2C_LABEL_INDEX);
            ByteArrayOutputStream entries = new ByteArrayOutputStream();
            DataOutputStream entryOut = new DataOutputStream(entries);
            int count = 0;
            for (LabelSummary label : labels) {
                writeString(entryOut, label.id());
                writeString(entryOut, label.category());
                writeString(entryOut, label.sourceType());
                writeString(entryOut, label.reviewStatus());
                writeString(entryOut, label.tags());
                writeString(entryOut, label.visualLayer());
                entryOut.writeLong(label.revision());
                entryOut.writeBoolean(label.hasMask());
                entryOut.writeInt(label.originX());
                entryOut.writeInt(label.originY());
                entryOut.writeInt(label.originZ());
                entryOut.writeInt(label.width());
                entryOut.writeInt(label.height());
                entryOut.writeInt(label.length());
                entryOut.writeInt(label.includedCount());
                count++;
            }
            entryOut.flush();
            out.writeInt(count);
            out.write(entries.toByteArray());
            out.flush();
            return bytes.toByteArray();
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }

    static byte[] rawMaskConfig(boolean available, String cacheVersion, String mode,
                                int yMin, int yCount, int defaultRadius, int maxRadius) {
        return write(out -> {
            out.writeInt(S2C_RAW_MASK_CONFIG);
            out.writeBoolean(available);
            writeString(out, cacheVersion == null ? "" : cacheVersion);
            writeString(out, mode == null ? "" : mode);
            out.writeInt(yMin);
            out.writeInt(yCount);
            out.writeInt(defaultRadius);
            out.writeInt(maxRadius);
        });
    }

    static byte[] proposalMaskBegin(ProposalMaskResponse response, int compressedBytes, int chunkCount) {
        return write(out -> {
            out.writeInt(S2C_PROPOSAL_MASK_BEGIN);
            writeString(out, response.id());
            out.writeLong(response.revision());
            out.writeBoolean(response.present());
            out.writeInt(response.originX());
            out.writeInt(response.originY());
            out.writeInt(response.originZ());
            out.writeInt(response.width());
            out.writeInt(response.height());
            out.writeInt(response.length());
            out.writeInt(response.includedCount());
            writeString(out, response.visualLayer());
            writeString(out, response.category());
            out.writeInt(response.uncompressedBytes());
            out.writeInt(compressedBytes);
            out.writeInt(chunkCount);
        });
    }

    static byte[] proposalMaskChunk(String id, long revision, int index, int offset, byte[] bytes, int length) {
        return write(out -> {
            out.writeInt(S2C_PROPOSAL_MASK_CHUNK);
            writeString(out, id);
            out.writeLong(revision);
            out.writeInt(index);
            out.writeInt(offset);
            out.writeInt(length);
            // The chunk is the slice [offset, offset + length) of the payload, not its first bytes.
            out.write(bytes, offset, length);
        });
    }

    static byte[] rawMaskTile(RawMaskTile tile) {
        return write(out -> {
            out.writeInt(S2C_RAW_MASK_TILE);
            writeString(out, tile.cacheVersion());
            writeString(out, tile.mode());
            out.writeInt(tile.chunkX());
            out.writeInt(tile.chunkZ());
            out.writeInt(tile.yMin());
            out.writeInt(tile.yCount());
            out.writeBoolean(tile.present());
            out.writeInt(tile.includedCount());
            out.writeInt(tile.uncompressedBytes());
            byte[] bytes = tile.compressedBytes();
            out.writeInt(bytes.length);
            out.write(bytes);
        });
    }

    static String readString(DataInputStream in) throws IOException {
        int len = in.readUnsignedShort();
        byte[] bytes = in.readNBytes(len);
        return new String(bytes, StandardCharsets.UTF_8);
    }

    static void writeString(DataOutputStream out, String value) throws IOException {
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        if (bytes.length > 65535) {
            throw new IOException("String too long for MCwiz protocol");
        }
        out.writeShort(bytes.length);
        out.write(bytes);
    }

    static void writeBox(DataOutputStream out, int x0, int y0, int z0, int x1, int y1, int z1) throws IOException {
        out.writeInt(x0);
        out.writeInt(y0);
        out.writeInt(z0);
        out.writeInt(x1);
        out.writeInt(y1);
        out.writeInt(z1);
    }

    static byte[] write(Writer writer) {
        try {
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            DataOutputStream out = new DataOutputStream(bytes);
            writer.write(out);
            out.flush();
            return bytes.toByteArray();
        } catch (IOException e) {
            throw new IllegalStateException(e);
        }
    }

    interface Writer {
        void write(DataOutputStream out) throws IOException;
    }

    record LabelSummary(String id, String category, String sourceType, String reviewStatus, String tags,
                        String visualLayer, long revision, boolean hasMask,
                        int originX, int originY, int originZ,
                        int width, int height, int length, int includedCount) {
    }

    private CollaborationProtocol() {
    }
}
