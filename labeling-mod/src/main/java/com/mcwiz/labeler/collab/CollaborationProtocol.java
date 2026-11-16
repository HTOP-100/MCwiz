package com.mcwiz.labeler.collab;

import net.minecraft.core.BlockPos;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.List;

public final class CollaborationProtocol {
    public static final int C2S_JOIN = 1;
    public static final int C2S_LEAVE = 2;
    public static final int C2S_BEGIN_MASK = 3;
    public static final int C2S_SET_BOX = 4;
    public static final int C2S_SET_BLOCK_TYPE = 5;
    public static final int C2S_EXPAND = 6;
    public static final int C2S_UNMASK_FACE = 7;
    public static final int C2S_INCLUDE_ONE = 8;
    public static final int C2S_EXPORT = 9;
    public static final int C2S_SELECTION = 10;
    public static final int C2S_SET_METADATA = 11;
    public static final int C2S_REQUEST_LABEL_INDEX = 12;
    public static final int C2S_SET_REVIEW = 13;
    public static final int C2S_RAW_MASK_CONFIG_REQUEST = 14;
    public static final int C2S_RAW_MASK_TILE_REQUEST = 15;
    public static final int C2S_PROPOSAL_MASK_REQUEST = 16;

    public static final int S2C_STATUS = 101;
    public static final int S2C_ERROR = 102;
    public static final int S2C_SELECTION = 103;
    public static final int S2C_MASK_SUMMARY = 104;
    public static final int S2C_MASK_SNAPSHOT_BEGIN = 105;
    public static final int S2C_MASK_SNAPSHOT_CHUNK = 106;
    public static final int S2C_LABEL_INDEX = 107;
    public static final int S2C_RAW_MASK_CONFIG = 108;
    public static final int S2C_RAW_MASK_TILE = 109;
    public static final int S2C_PROPOSAL_MASK_BEGIN = 110;
    public static final int S2C_PROPOSAL_MASK_CHUNK = 111;

    public static DataInputStream input(byte[] payload) {
        return new DataInputStream(new ByteArrayInputStream(payload));
    }

    public static byte[] join(String session) {
        return write(out -> {
            out.writeInt(C2S_JOIN);
            writeString(out, session);
        });
    }

    public static byte[] leave() {
        return write(out -> out.writeInt(C2S_LEAVE));
    }

    public static byte[] beginMask(BlockPos origin, int width, int height, int length, boolean filled) {
        return write(out -> {
            out.writeInt(C2S_BEGIN_MASK);
            out.writeInt(origin.getX());
            out.writeInt(origin.getY());
            out.writeInt(origin.getZ());
            out.writeInt(width);
            out.writeInt(height);
            out.writeInt(length);
            out.writeBoolean(filled);
        });
    }

    public static byte[] setBox(boolean included, BlockPos min, BlockPos max) {
        return write(out -> {
            out.writeInt(C2S_SET_BOX);
            out.writeBoolean(included);
            writeBox(out, min, max);
        });
    }

    public static byte[] setBlockType(boolean included, String blockKey, BlockPos min, BlockPos max) {
        return write(out -> {
            out.writeInt(C2S_SET_BLOCK_TYPE);
            out.writeBoolean(included);
            writeString(out, blockKey);
            writeBox(out, min, max);
        });
    }

    public static byte[] expand(BlockPos min, BlockPos max) {
        return write(out -> {
            out.writeInt(C2S_EXPAND);
            writeBox(out, min, max);
        });
    }

    public static byte[] unmaskFace(BlockPos min, BlockPos max) {
        return write(out -> {
            out.writeInt(C2S_UNMASK_FACE);
            writeBox(out, min, max);
        });
    }

    public static byte[] includeOne(BlockPos pos) {
        return write(out -> {
            out.writeInt(C2S_INCLUDE_ONE);
            out.writeInt(pos.getX());
            out.writeInt(pos.getY());
            out.writeInt(pos.getZ());
        });
    }

    public static byte[] export(String category, String description) {
        return write(out -> {
            out.writeInt(C2S_EXPORT);
            writeString(out, category);
            writeString(out, description == null ? "" : description);
        });
    }

    public static byte[] setMetadata(String category, String description) {
        return write(out -> {
            out.writeInt(C2S_SET_METADATA);
            writeString(out, category);
            writeString(out, description == null ? "" : description);
        });
    }

    public static byte[] requestLabelIndex() {
        return write(out -> out.writeInt(C2S_REQUEST_LABEL_INDEX));
    }

    public static byte[] setReview(String status, String category, String tags, String note) {
        return write(out -> {
            out.writeInt(C2S_SET_REVIEW);
            writeString(out, status);
            writeString(out, category == null ? "" : category);
            writeString(out, tags == null ? "" : tags);
            writeString(out, note == null ? "" : note);
        });
    }

    public static byte[] selection(BlockPos min, BlockPos max) {
        return write(out -> {
            out.writeInt(C2S_SELECTION);
            writeBox(out, min, max);
        });
    }

    public static byte[] requestRawMaskConfig() {
        return write(out -> out.writeInt(C2S_RAW_MASK_CONFIG_REQUEST));
    }

    public static byte[] requestRawMaskTiles(String cacheVersion, String mode, List<ChunkCoord> chunks) {
        return write(out -> {
            out.writeInt(C2S_RAW_MASK_TILE_REQUEST);
            writeString(out, cacheVersion);
            writeString(out, mode);
            out.writeInt(chunks.size());
            for (ChunkCoord chunk : chunks) {
                out.writeInt(chunk.chunkX());
                out.writeInt(chunk.chunkZ());
            }
        });
    }

    public static byte[] requestProposalMasks(List<ProposalMaskRequest> requests) {
        return write(out -> {
            out.writeInt(C2S_PROPOSAL_MASK_REQUEST);
            out.writeInt(requests.size());
            for (ProposalMaskRequest request : requests) {
                writeString(out, request.id());
                out.writeLong(request.revision());
            }
        });
    }

    public static String readString(DataInputStream in) throws IOException {
        int len = in.readUnsignedShort();
        byte[] bytes = in.readNBytes(len);
        return new String(bytes, StandardCharsets.UTF_8);
    }

    private static void writeString(DataOutputStream out, String value) throws IOException {
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        if (bytes.length > 65535) {
            throw new IOException("String too long for MCwiz collaboration protocol");
        }
        out.writeShort(bytes.length);
        out.write(bytes);
    }

    private static void writeBox(DataOutputStream out, BlockPos min, BlockPos max) throws IOException {
        out.writeInt(min.getX());
        out.writeInt(min.getY());
        out.writeInt(min.getZ());
        out.writeInt(max.getX());
        out.writeInt(max.getY());
        out.writeInt(max.getZ());
    }

    private static byte[] write(Writer writer) {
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

    private interface Writer {
        void write(DataOutputStream out) throws IOException;
    }

    public record ChunkCoord(int chunkX, int chunkZ) {
    }

    public record ProposalMaskRequest(String id, long revision) {
    }

    private CollaborationProtocol() {
    }
}
