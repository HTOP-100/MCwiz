package com.mcwiz.labeler.proposals;

import com.mcwiz.labeler.collab.CollaborationProtocol;
import com.mcwiz.labeler.proposals.ProposalMaskClient.MaskKey;
import com.mcwiz.labeler.proposals.ProposalMaskClient.PendingMask;
import com.mcwiz.labeler.proposals.ProposalMaskClient.ProposalMask;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Snapshot of the last complete mask per id, independent of the recorded player's position and time. */
final class RecordedMasks {
    // Minecraft 1.21.10 clientbound custom payload, followed by the channel's VarInt length and name.
    private static final byte[] PREFIX = "\030\013mcwiz:label".getBytes(StandardCharsets.US_ASCII);
    private static final int MAX_BYTES = 1 << 20;
    private final Map<MaskKey, PendingMask> pending = new HashMap<>();
    private final Map<String, ProposalMask> complete = new LinkedHashMap<>();
    private long bytes;

    static List<ProposalMask> read(InputStream recording) throws IOException {
        RecordedMasks masks = new RecordedMasks();
        DataInputStream in = new DataInputStream(new BufferedInputStream(recording, 65536));
        byte[] prefix = new byte[PREFIX.length];
        while (in.read() != -1) {
            if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException();
            in.skipNBytes(3); // remainder of the timestamp
            int size = in.readInt();
            if (size < 0) throw new IOException("Negative replay packet length");
            if (size < PREFIX.length + 4 || size > PREFIX.length + MAX_BYTES) {
                in.skipNBytes(size);
                continue;
            }
            in.readFully(prefix);
            int remaining = size - prefix.length;
            if (!Arrays.equals(prefix, PREFIX)) {
                in.skipNBytes(remaining);
                continue;
            }
            byte[] payload = new byte[remaining];
            in.readFully(payload);
            masks.accept(CollaborationProtocol.input(payload));
        }
        return List.copyOf(masks.complete.values());
    }

    private void accept(DataInputStream in) throws IOException {
        int type = in.readInt();
        if (type != CollaborationProtocol.S2C_PROPOSAL_MASK_BEGIN
                && type != CollaborationProtocol.S2C_PROPOSAL_MASK_CHUNK) return;
        MaskKey key = new MaskKey(CollaborationProtocol.readString(in), in.readLong());
        if (type == CollaborationProtocol.S2C_PROPOSAL_MASK_BEGIN) {
            pending.remove(key);
            if (!in.readBoolean()) return;
            int x = in.readInt(), y = in.readInt(), z = in.readInt();
            int w = in.readInt(), h = in.readInt(), l = in.readInt(), count = in.readInt();
            String layer = ProposalMaskClient.normalizeLayer(CollaborationProtocol.readString(in));
            String category = CollaborationProtocol.readString(in);
            int raw = in.readInt(), compressed = in.readInt(), chunks = in.readInt();
            if (w <= 0 || h <= 0 || l <= 0 || (long) w * h > MAX_BYTES * 8L
                    || (long) w * h * l > MAX_BYTES * 8L || raw <= 0 || raw > MAX_BYTES
                    || compressed <= 0 || compressed > MAX_BYTES || chunks <= 0 || chunks > 512) return;
            if (pending.size() >= 32) throw new IOException("Too many concurrent replay masks");
            pending.put(key, new PendingMask(key, x, y, z, w, h, l, count, layer, category, raw, compressed, chunks));
            return;
        }
        PendingMask mask = pending.get(key);
        if (mask == null) return; // replay may begin in the middle of a transfer
        int index = in.readInt(), offset = in.readInt(), length = in.readInt();
        if (length != in.available() || offset < 0 || offset > MAX_BYTES
                || !mask.receive(index, offset, in.readNBytes(length))) {
            pending.remove(key);
            return;
        }
        if (!mask.complete()) return;
        pending.remove(key);
        ProposalMask decoded = mask.decode(0);
        if (decoded.nextSetBit(decoded.maxBitIndex()) >= 0) return;
        ProposalMask previous = complete.put(key.id(), decoded);
        bytes += decoded.uncompressedBytes() - (previous == null ? 0 : previous.uncompressedBytes());
        if (complete.size() > 4096 || bytes > (128L << 20)) throw new IOException("Replay exceeds mask budget");
    }
}
