package com.mcwiz.labeler.paper;

import org.junit.jupiter.api.Test;

import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class CollaborationProtocolTest {
    private static final int CHUNK_BYTES = 24_000;

    @FunctionalInterface
    private interface ChunkWriter {
        byte[] write(int index, int offset, byte[] payload, int length);
    }

    /** Splits the payload the way the plugin does and puts it together again the way the mod does. */
    private static byte[] roundTrip(byte[] payload, int expectedType, ChunkWriter writer) throws IOException {
        byte[] restored = new byte[payload.length];
        int chunkCount = (payload.length + CHUNK_BYTES - 1) / CHUNK_BYTES;
        for (int index = 0; index < chunkCount; index++) {
            int offset = index * CHUNK_BYTES;
            int length = Math.min(CHUNK_BYTES, payload.length - offset);
            DataInputStream in = new DataInputStream(new ByteArrayInputStream(writer.write(index, offset, payload, length)));
            assertEquals(expectedType, in.readInt());
            assertEquals("some-id", CollaborationProtocol.readString(in));
            assertEquals(7L, in.readLong());
            assertEquals(index, in.readInt());
            int sentOffset = in.readInt();
            byte[] chunk = in.readNBytes(in.readInt());
            assertEquals(length, chunk.length);
            System.arraycopy(chunk, 0, restored, sentOffset, chunk.length);
        }
        return restored;
    }

    private static byte[] payloadOfThreeChunks() {
        // Not a multiple of the chunk size, and no two chunks alike.
        byte[] payload = new byte[2 * CHUNK_BYTES + 12_345];
        new Random(42).nextBytes(payload);
        return payload;
    }

    @Test
    void proposalMaskChunksCarryTheirOwnSliceOfThePayload() throws IOException {
        byte[] payload = payloadOfThreeChunks();

        byte[] restored = roundTrip(payload, CollaborationProtocol.S2C_PROPOSAL_MASK_CHUNK,
                (index, offset, bytes, length) ->
                        CollaborationProtocol.proposalMaskChunk("some-id", 7L, index, offset, bytes, length));

        assertArrayEquals(payload, restored);
    }

    @Test
    void maskSnapshotChunksCarryTheirOwnSliceOfThePayload() throws IOException {
        byte[] payload = payloadOfThreeChunks();

        byte[] restored = roundTrip(payload, CollaborationProtocol.S2C_MASK_SNAPSHOT_CHUNK,
                (index, offset, bytes, length) ->
                        CollaborationProtocol.maskSnapshotChunk("some-id", 7L, index, offset, bytes, length));

        assertArrayEquals(payload, restored);
    }
}
