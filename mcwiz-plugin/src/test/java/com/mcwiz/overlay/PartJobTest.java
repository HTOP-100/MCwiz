package com.mcwiz.overlay;

import com.mcwiz.index.MaskCodec;
import org.bukkit.plugin.messaging.Messenger;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PartJobTest {
    @TempDir
    Path folder;

    /** Puts the pieces of a mask together the way the viewer does ({@code OverlayClient.receive}); null if absent. */
    private static byte[] assemble(OverlayProtocol.PartKey key, List<byte[]> messages) throws Exception {
        byte[] buffer = null;
        int have = 0;
        for (byte[] message : messages) {
            assertEquals(OverlayProtocol.PART, OverlayProtocol.type(message));
            assertTrue(message.length <= OverlaySettings.MAX_MESSAGE_BYTES, "message of " + message.length + " bytes");
            OverlayProtocol.PartPiece piece = OverlayProtocol.readPart(message);
            assertEquals(key, piece.key());
            if (!piece.present()) {
                assertEquals(1, messages.size());
                assertEquals(0, piece.bytes().length);
                return null;
            }
            if (buffer == null) {
                buffer = new byte[piece.totalBytes()];
            }
            assertEquals(buffer.length, piece.totalBytes());
            System.arraycopy(piece.bytes(), 0, buffer, piece.offset(), piece.bytes().length);
            have += piece.bytes().length;
        }
        assertEquals(buffer.length, have);
        return buffer;
    }

    @Test
    void theStoredBlobIsPassedOnUntouchedForTheRevisionAskedFor() throws Exception {
        try (TestIndex index = new TestIndex(folder)) {
            int world = index.world("world", -64);
            index.object(7, world, 300, 1000);
            byte[] stored = index.part(7, world, 2, 1, -3, MaskCodec.voxelBit(3, 6, 5), MaskCodec.voxelBit(63, 0, 63));

            OverlayProtocol.PartKey current = new OverlayProtocol.PartKey(7, 2, 1, -3, 1000);
            OverlayProtocol.PartKey older = new OverlayProtocol.PartKey(7, 2, 1, -3, 999);
            OverlayProtocol.PartKey gone = new OverlayProtocol.PartKey(7, 2, 2, -3, 1000);
            OverlayProtocol.PartKey noObject = new OverlayProtocol.PartKey(8, 2, 1, -3, 1000);
            List<List<byte[]>> answers = PartJob.read(index.store, List.of(current, older, gone, noObject));

            assertEquals(4, answers.size());
            assertArrayEquals(stored, assemble(current, answers.get(0)));
            assertEquals(null, assemble(older, answers.get(1)));
            assertEquals(null, assemble(gone, answers.get(2)));
            assertEquals(null, assemble(noObject, answers.get(3)));
            BitSet mask = MaskCodec.decodeBits(assemble(current, answers.get(0)));
            assertTrue(mask.get(MaskCodec.voxelBit(3, 6, 5)));
            assertTrue(mask.get(MaskCodec.voxelBit(63, 0, 63)));
            assertEquals(2, mask.cardinality());
        }
    }

    @Test
    void aMaskThatDeflatesBadlyComesInPiecesThatFitAPluginMessage() throws Exception {
        // Random voxels hardly compress: the blob is a little over the 32768 bytes of the raw mask.
        BitSet mask = new BitSet(MaskCodec.TILE_VOXELS);
        Random random = new Random(3);
        for (int bit = 0; bit < MaskCodec.TILE_VOXELS; bit++) {
            if (random.nextBoolean()) {
                mask.set(bit);
            }
        }
        byte[] blob = MaskCodec.encodeBits(mask, MaskCodec.TILE_VOXELS);
        assertTrue(blob.length > OverlayProtocol.MAX_PIECE_BYTES, "blob of " + blob.length);
        OverlayProtocol.PartKey key = new OverlayProtocol.PartKey(Long.MAX_VALUE, -30000, 5, 30000, Long.MIN_VALUE);

        List<byte[]> messages = PartJob.messages(key, blob);

        assertEquals(2, messages.size());
        assertArrayEquals(blob, assemble(key, messages));
        assertEquals(mask, MaskCodec.decodeBits(assemble(key, messages)));
    }

    @Test
    void piecesAreAtMostTheProtocolsSizeAndInOrder() throws Exception {
        byte[] blob = new byte[2 * OverlayProtocol.MAX_PIECE_BYTES + 17];
        new Random(5).nextBytes(blob);
        OverlayProtocol.PartKey key = new OverlayProtocol.PartKey(1, 0, 0, 0, 1);

        List<byte[]> messages = PartJob.messages(key, blob);

        List<Integer> offsets = new ArrayList<>();
        for (byte[] message : messages) {
            OverlayProtocol.PartPiece piece = OverlayProtocol.readPart(message);
            offsets.add(piece.offset());
            assertTrue(piece.bytes().length <= OverlayProtocol.MAX_PIECE_BYTES);
        }
        assertEquals(List.of(0, OverlayProtocol.MAX_PIECE_BYTES, 2 * OverlayProtocol.MAX_PIECE_BYTES), offsets);
        assertArrayEquals(blob, assemble(key, messages));
    }

    @Test
    void aBlobTheViewerWouldRefuseIsAnsweredAsAbsent() throws Exception {
        OverlayProtocol.PartKey key = new OverlayProtocol.PartKey(1, 0, 0, 0, 1);

        assertEquals(null, assemble(key, PartJob.messages(key, null)));
        assertEquals(null, assemble(key, PartJob.messages(key, new byte[0])));
        assertEquals(null, assemble(key, PartJob.messages(key, new byte[PartJob.MAX_BLOB_BYTES + 1])));
        assertFalse(PartJob.servable(new byte[PartJob.MAX_BLOB_BYTES + 1]));
        assertTrue(PartJob.servable(new byte[PartJob.MAX_BLOB_BYTES]));
        assertEquals(null, assemble(key, PartJob.read(null, List.of(key)).get(0)));
        assertEquals(null, assemble(key, PartJob.absent(List.of(key)).get(0)));
    }

    @Test
    void theLimitIsTheOneOfTheOldestServerAndTheLargestMessagesFitIt() {
        assertEquals(Messenger.MAX_MESSAGE_SIZE, OverlaySettings.MAX_MESSAGE_BYTES);
        OverlayProtocol.PartKey key = new OverlayProtocol.PartKey(Long.MAX_VALUE, Integer.MIN_VALUE, Integer.MAX_VALUE,
                Integer.MIN_VALUE, Long.MAX_VALUE);
        byte[] piece = OverlayProtocol.part(new OverlayProtocol.PartPiece(key, true, PartJob.MAX_BLOB_BYTES, 0,
                new byte[OverlayProtocol.MAX_PIECE_BYTES]));
        assertTrue(piece.length <= Messenger.MAX_MESSAGE_SIZE, "a full piece is " + piece.length + " bytes");
        List<OverlayProtocol.IndexRow> rows = new ArrayList<>();
        for (int i = 0; i < OverlayProtocol.MAX_ROWS_PER_MESSAGE; i++) {
            rows.add(new OverlayProtocol.IndexRow(key, Integer.MAX_VALUE, Integer.MAX_VALUE));
        }
        byte[] full = OverlayProtocol.indexRows(Integer.MAX_VALUE, rows);
        assertTrue(full.length <= Messenger.MAX_MESSAGE_SIZE, "a full row message is " + full.length + " bytes");
    }
}
