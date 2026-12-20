package com.mcwiz.overlay;

import com.mcwiz.index.IndexStore;

import java.sql.SQLException;
import java.util.ArrayList;
import java.util.List;

/**
 * The answer to a {@code REQUEST}: one {@code PART} per key, its mask cut into pieces.
 *
 * <p>The mask is the blob of {@code object_part.mask} as it is stored, already deflated and in the bit order the
 * viewer reads, so it is passed on untouched. A part that is gone, or whose object has another revision than the
 * one asked for, is answered with {@code present} false and no bytes.
 */
public final class PartJob {
    /** The longest blob the viewer accepts ({@code OverlayProtocol.readPart}); a stored mask is far shorter. */
    public static final int MAX_BLOB_BYTES = 2 * OverlayProtocol.TILE_BYTES;

    private PartJob() {
    }

    /**
     * Reads the masks of {@code keys} from the index; for each key the messages that carry it, in the order of
     * the keys. On the thread that owns {@code store}; a null store answers every key as absent.
     */
    public static List<List<byte[]>> read(IndexStore store, List<OverlayProtocol.PartKey> keys) throws SQLException {
        List<List<byte[]>> answers = new ArrayList<>(keys.size());
        for (OverlayProtocol.PartKey key : keys) {
            byte[] blob = null;
            if (store != null) {
                IndexStore.StoredMask stored = store.storedMask(key.objectId(), key.tx(), key.ty(), key.tz());
                if (stored != null && stored.updatedAt() == key.revision()) {
                    blob = stored.mask();
                }
            }
            answers.add(messages(key, blob));
        }
        return answers;
    }

    /** Every key absent: what a request is answered with when the index cannot be read. */
    public static List<List<byte[]>> absent(List<OverlayProtocol.PartKey> keys) {
        List<List<byte[]>> answers = new ArrayList<>(keys.size());
        for (OverlayProtocol.PartKey key : keys) {
            answers.add(messages(key, null));
        }
        return answers;
    }

    /**
     * The {@code PART} messages of one mask: pieces of at most {@link OverlayProtocol#MAX_PIECE_BYTES} in order, or
     * one message with {@code present} false for a missing blob, an empty one, or one longer than the viewer takes.
     */
    public static List<byte[]> messages(OverlayProtocol.PartKey key, byte[] blob) {
        if (!servable(blob)) {
            return List.of(OverlayProtocol.part(new OverlayProtocol.PartPiece(key, false, 0, 0, new byte[0])));
        }
        int pieces = (blob.length + OverlayProtocol.MAX_PIECE_BYTES - 1) / OverlayProtocol.MAX_PIECE_BYTES;
        List<byte[]> messages = new ArrayList<>(pieces);
        for (int offset = 0; offset < blob.length; offset += OverlayProtocol.MAX_PIECE_BYTES) {
            int length = Math.min(OverlayProtocol.MAX_PIECE_BYTES, blob.length - offset);
            byte[] bytes = new byte[length];
            System.arraycopy(blob, offset, bytes, 0, length);
            messages.add(OverlayProtocol.part(new OverlayProtocol.PartPiece(key, true, blob.length, offset, bytes)));
        }
        return messages;
    }

    /** Whether a stored blob can be sent as it is. */
    public static boolean servable(byte[] blob) {
        return blob != null && blob.length > 0 && blob.length <= MAX_BLOB_BYTES;
    }
}
