package com.mcwiz.labeler.collab;

import com.mcwiz.labeler.MCwizLabelerClient;
import com.mcwiz.labeler.proposals.ProposalMaskClient;
import com.mcwiz.labeler.rawmask.RawMaskClient;
import com.mcwiz.labeler.selection.SelectionManager;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayNetworking;
import net.fabricmc.fabric.api.networking.v1.PayloadTypeRegistry;
import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;

import java.io.DataInputStream;
import java.util.ArrayList;
import java.util.List;

public final class CollaborationClient {
    private static final int MAX_SNAPSHOT_BYTES = 1_048_576;

    private static boolean active;
    private static String sessionId;
    private static boolean serverHasMask;
    private static boolean waitingForServerSync;
    private static PendingSnapshot pendingSnapshot;
    private static PendingCreate pendingCreate;
    private static PendingReview pendingReview;

    public static void register() {
        PayloadTypeRegistry.playC2S().register(CollaborationPayload.TYPE, CollaborationPayload.CODEC);
        PayloadTypeRegistry.playS2C().register(CollaborationPayload.TYPE, CollaborationPayload.CODEC);
        ClientPlayNetworking.registerGlobalReceiver(CollaborationPayload.TYPE,
                (payload, context) -> context.client().execute(() -> handle(payload.data())));
        ClientPlayConnectionEvents.JOIN.register((handler, sender, client) ->
                client.execute(() -> {
                    requestLabelIndexRaw();
                    RawMaskClient.requestConfig();
                }));
        ClientPlayConnectionEvents.DISCONNECT.register((handler, client) -> {
            resetLocalState();
            RawMaskClient.resetAll();
            ProposalMaskClient.resetAll();
        });
    }

    public static boolean isActive() {
        return active;
    }

    public static boolean hasServerMask() {
        return active && serverHasMask;
    }

    public static boolean isWaitingForServerSync() {
        return active && waitingForServerSync;
    }

    public static String sessionId() {
        return sessionId;
    }

    public static void join(String session) {
        if (isWaitingForServerSync()) {
            message("[MCwL] Waiting for the server mask sync.");
            return;
        }
        pendingCreate = null;
        pendingReview = null;
        joinInternal(session);
    }

    private static void joinInternal(String session) {
        send(CollaborationProtocol.join(session));
        active = true;
        sessionId = session;
        serverHasMask = false;
        waitingForServerSync = true;
    }

    public static void createLabel(String category, String id, String description) {
        if (isWaitingForServerSync()) {
            message("[MCwL] Waiting for the server mask sync.");
            return;
        }
        pendingCreate = null;
        pendingReview = null;
        joinInternal(id);
        send(CollaborationProtocol.setMetadata(category, description));
        requestLabelIndex();
    }

    public static void createLabelFromSelection(String category, String id, String description) {
        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (!selection.isComplete()) {
            message("[MCwL] Select pos1 and pos2 first.");
            return;
        }
        if (isWaitingForServerSync()) {
            message("[MCwL] Waiting for the server mask sync.");
            return;
        }

        pendingReview = null;
        pendingCreate = new PendingCreate(
                id,
                category,
                description,
                selection.getMin(),
                selection.getWidth(),
                selection.getHeight(),
                selection.getLength());
        joinInternal(id);
    }

    public static void switchToLabel(String id) {
        if (isWaitingForServerSync()) {
            message("[MCwL] Waiting for the server mask sync.");
            return;
        }
        pendingCreate = null;
        pendingReview = null;
        joinInternal(id);
    }

    public static void reviewLabel(String id, String status, String category, String tags, String note) {
        if (isWaitingForServerSync()) {
            message("[MCwL] Waiting for the server mask sync.");
            return;
        }
        pendingCreate = null;
        pendingReview = new PendingReview(id, status, category, tags, note);
        joinInternal(id);
    }

    public static void leave() {
        send(CollaborationProtocol.leave());
        resetLocalState();
    }

    public static boolean beginCurrentMask(boolean filled) {
        if (isWaitingForServerSync()) {
            message("Waiting for the server mask sync before starting a new mask.");
            return false;
        }
        if (hasServerMask()) {
            message("Server already owns this session mask; use a new session name for a new label.");
            return false;
        }
        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (!selection.hasExportVolume()) return false;
        send(CollaborationProtocol.beginMask(
                selection.getExportMin(),
                selection.getExportWidth(),
                selection.getExportHeight(),
                selection.getExportLength(),
                filled));
        return true;
    }

    public static void sendSelectionIfActive() {
        if (!active) return;
        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (!selection.isComplete()) return;
        send(CollaborationProtocol.selection(selection.getMin(), selection.getMax()));
    }

    public static void sendSetBox(boolean included, BlockPos min, BlockPos max) {
        if (!active) return;
        send(CollaborationProtocol.setBox(included, min, max));
    }

    public static void sendSetBlockType(boolean included, String blockKey, BlockPos min, BlockPos max) {
        if (!active) return;
        send(CollaborationProtocol.setBlockType(included, blockKey, min, max));
    }

    public static void sendExpand(BlockPos min, BlockPos max) {
        if (!active) return;
        send(CollaborationProtocol.expand(min, max));
    }

    public static void sendUnmask(BlockPos min, BlockPos max) {
        if (!active) return;
        send(CollaborationProtocol.unmaskFace(min, max));
    }

    public static void sendIncludeOne(BlockPos pos) {
        if (!active) return;
        send(CollaborationProtocol.includeOne(pos));
    }

    public static void sendServerExport(String category, String description) {
        if (!active) return;
        send(CollaborationProtocol.export(category, description));
    }

    public static void sendMetadata(String category, String description) {
        if (!active) return;
        send(CollaborationProtocol.setMetadata(category, description));
    }

    public static void sendReview(String status, String category, String tags, String note) {
        if (!active) return;
        send(CollaborationProtocol.setReview(status, category, tags, note));
    }

    public static void requestLabelIndex() {
        requestLabelIndexRaw();
    }

    public static void requestRawMaskConfig() {
        send(CollaborationProtocol.requestRawMaskConfig());
    }

    public static void requestRawMaskTiles(
            String cacheVersion,
            String mode,
            List<CollaborationProtocol.ChunkCoord> chunks) {
        if (chunks.isEmpty()) return;
        send(CollaborationProtocol.requestRawMaskTiles(cacheVersion, mode, chunks));
    }

    public static void requestProposalMasks(List<CollaborationProtocol.ProposalMaskRequest> requests) {
        if (requests.isEmpty()) return;
        send(CollaborationProtocol.requestProposalMasks(requests));
    }

    private static void requestLabelIndexRaw() {
        send(CollaborationProtocol.requestLabelIndex());
    }

    private static void resetLocalState() {
        active = false;
        sessionId = null;
        serverHasMask = false;
        waitingForServerSync = false;
        pendingSnapshot = null;
        pendingCreate = null;
        pendingReview = null;
        CollaborationLabelOverlay.clear();
    }

    private static void send(byte[] bytes) {
        if (!ClientPlayNetworking.canSend(CollaborationPayload.TYPE)) {
            message("MCwiz collaboration server channel is not available");
            return;
        }
        ClientPlayNetworking.send(new CollaborationPayload(bytes));
    }

    private static void handle(byte[] data) {
        try {
            DataInputStream in = CollaborationProtocol.input(data);
            int type = in.readInt();
            switch (type) {
                case CollaborationProtocol.S2C_STATUS -> {
                    String session = CollaborationProtocol.readString(in);
                    long revision = in.readLong();
                    String text = CollaborationProtocol.readString(in);
                    message("[" + session + " rev " + revision + "] " + text);
                }
                case CollaborationProtocol.S2C_ERROR -> {
                    String text = CollaborationProtocol.readString(in);
                    if (waitingForServerSync) {
                        active = false;
                        sessionId = null;
                        serverHasMask = false;
                        waitingForServerSync = false;
                        pendingSnapshot = null;
                        pendingCreate = null;
                    }
                    message("MCwiz collaboration error: " + text);
                }
                case CollaborationProtocol.S2C_SELECTION -> {
                    String session = CollaborationProtocol.readString(in);
                    String player = CollaborationProtocol.readString(in);
                    int x0 = in.readInt(), y0 = in.readInt(), z0 = in.readInt();
                    int x1 = in.readInt(), y1 = in.readInt(), z1 = in.readInt();
                    message("[" + session + "] " + player + " selected "
                            + x0 + "," + y0 + "," + z0 + " -> " + x1 + "," + y1 + "," + z1);
                }
                case CollaborationProtocol.S2C_MASK_SUMMARY -> {
                    String session = CollaborationProtocol.readString(in);
                    long revision = in.readLong();
                    boolean hasMask = in.readBoolean();
                    serverHasMask = hasMask;
                    waitingForServerSync = false;
                    if (!hasMask) {
                        message("[" + session + " rev " + revision + "] no server mask yet");
                        if (pendingReview != null && pendingReview.id().equals(session)) {
                            pendingReview = null;
                            message("[MCwL] Cannot review a label without a server mask.");
                        }
                        completePendingCreate(session);
                        return;
                    }
                    int x = in.readInt(), y = in.readInt(), z = in.readInt();
                    int width = in.readInt(), height = in.readInt(), length = in.readInt();
                    int included = in.readInt();
                    message("[" + session + " rev " + revision + "] server mask "
                            + width + "x" + height + "x" + length + " at "
                            + x + "," + y + "," + z + ", included " + included);
                    completePendingReview(session);
                }
                case CollaborationProtocol.S2C_MASK_SNAPSHOT_BEGIN -> {
                    String session = CollaborationProtocol.readString(in);
                    long revision = in.readLong();
                    boolean hasMask = in.readBoolean();
                    serverHasMask = hasMask;
                    waitingForServerSync = false;
                    if (!hasMask) {
                        pendingSnapshot = null;
                        MCwizLabelerClient.SELECTION.clearMask();
                        completePendingCreate(session);
                        return;
                    }
                    if (pendingCreate != null && pendingCreate.id().equals(session)) {
                        message("[MCwL] Label id already exists: " + session);
                        pendingCreate = null;
                    }

                    int x = in.readInt(), y = in.readInt(), z = in.readInt();
                    int width = in.readInt(), height = in.readInt(), length = in.readInt();
                    int included = in.readInt();
                    int totalBytes = in.readInt();
                    int chunkCount = in.readInt();
                    if (totalBytes < 0 || totalBytes > MAX_SNAPSHOT_BYTES || chunkCount < 0) {
                        throw new IllegalArgumentException("Invalid server mask snapshot size");
                    }
                    pendingSnapshot = new PendingSnapshot(
                            session,
                            revision,
                            new BlockPos(x, y, z),
                            width,
                            height,
                            length,
                            included,
                            totalBytes,
                            chunkCount);
                    applyPendingSnapshotIfComplete();
                }
                case CollaborationProtocol.S2C_MASK_SNAPSHOT_CHUNK -> {
                    String session = CollaborationProtocol.readString(in);
                    long revision = in.readLong();
                    int index = in.readInt();
                    int offset = in.readInt();
                    int length = in.readInt();
                    if (length < 0 || length > MAX_SNAPSHOT_BYTES) {
                        throw new IllegalArgumentException("Invalid server mask chunk size");
                    }
                    byte[] chunk = in.readNBytes(length);
                    if (pendingSnapshot != null && pendingSnapshot.matches(session, revision)) {
                        pendingSnapshot.receive(index, offset, chunk);
                        applyPendingSnapshotIfComplete();
                    }
                }
                case CollaborationProtocol.S2C_LABEL_INDEX -> {
                    int count = in.readInt();
                    List<CollaborationLabelOverlay.RemoteLabel> labels = new ArrayList<>(Math.min(count, 2048));
                    for (int i = 0; i < count; i++) {
                        String id = CollaborationProtocol.readString(in);
                        String category = CollaborationProtocol.readString(in);
                        String sourceType = CollaborationProtocol.readString(in);
                        String reviewStatus = CollaborationProtocol.readString(in);
                        String tags = CollaborationProtocol.readString(in);
                        String visualLayer = CollaborationProtocol.readString(in);
                        long revision = in.readLong();
                        boolean hasMask = in.readBoolean();
                        int x = in.readInt(), y = in.readInt(), z = in.readInt();
                        int width = in.readInt(), height = in.readInt(), length = in.readInt();
                        int included = in.readInt();
                        labels.add(new CollaborationLabelOverlay.RemoteLabel(
                                id, category, sourceType, reviewStatus, tags, visualLayer, revision, hasMask, x, y, z, width, height, length, included));
                    }
                    CollaborationLabelOverlay.replaceLabels(labels);
                    ProposalMaskClient.handleLabelIndex(labels);
                }
                case CollaborationProtocol.S2C_RAW_MASK_CONFIG -> {
                    boolean available = in.readBoolean();
                    String cacheVersion = CollaborationProtocol.readString(in);
                    String mode = CollaborationProtocol.readString(in);
                    int yMin = in.readInt();
                    int yCount = in.readInt();
                    int defaultRadius = in.readInt();
                    int maxRadius = in.readInt();
                    RawMaskClient.handleConfig(available, cacheVersion, mode, yMin, yCount, defaultRadius, maxRadius);
                }
                case CollaborationProtocol.S2C_RAW_MASK_TILE -> {
                    String cacheVersion = CollaborationProtocol.readString(in);
                    String mode = CollaborationProtocol.readString(in);
                    int chunkX = in.readInt();
                    int chunkZ = in.readInt();
                    int yMin = in.readInt();
                    int yCount = in.readInt();
                    boolean present = in.readBoolean();
                    int included = in.readInt();
                    int uncompressedBytes = in.readInt();
                    int compressedBytes = in.readInt();
                    if (compressedBytes < 0 || compressedBytes > 1_048_576) {
                        throw new IllegalArgumentException("Invalid raw mask tile byte count");
                    }
                    RawMaskClient.handleTile(
                            cacheVersion,
                            mode,
                            chunkX,
                            chunkZ,
                            yMin,
                            yCount,
                            present,
                            included,
                            uncompressedBytes,
                            in.readNBytes(compressedBytes));
                }
                case CollaborationProtocol.S2C_PROPOSAL_MASK_BEGIN -> {
                    String id = CollaborationProtocol.readString(in);
                    long revision = in.readLong();
                    boolean present = in.readBoolean();
                    int x = in.readInt(), y = in.readInt(), z = in.readInt();
                    int width = in.readInt(), height = in.readInt(), length = in.readInt();
                    int included = in.readInt();
                    String visualLayer = CollaborationProtocol.readString(in);
                    String category = CollaborationProtocol.readString(in);
                    int uncompressedBytes = in.readInt();
                    int compressedBytes = in.readInt();
                    int chunkCount = in.readInt();
                    ProposalMaskClient.handleMaskBegin(
                            id,
                            revision,
                            present,
                            x,
                            y,
                            z,
                            width,
                            height,
                            length,
                            included,
                            visualLayer,
                            category,
                            uncompressedBytes,
                            compressedBytes,
                            chunkCount);
                }
                case CollaborationProtocol.S2C_PROPOSAL_MASK_CHUNK -> {
                    String id = CollaborationProtocol.readString(in);
                    long revision = in.readLong();
                    int index = in.readInt();
                    int offset = in.readInt();
                    int length = in.readInt();
                    ProposalMaskClient.handleMaskChunk(id, revision, index, offset, in.readNBytes(length));
                }
                default -> message("Unknown MCwiz collaboration packet " + type);
            }
        } catch (Exception e) {
            message("Bad MCwiz collaboration packet: " + e.getMessage());
        }
    }

    private static void completePendingCreate(String session) {
        if (pendingCreate == null || !pendingCreate.id().equals(session)) return;
        PendingCreate create = pendingCreate;
        pendingCreate = null;
        send(CollaborationProtocol.setMetadata(create.category(), create.description()));
        send(CollaborationProtocol.beginMask(
                create.origin(),
                create.width(),
                create.height(),
                create.length(),
                true));
        requestLabelIndexRaw();
    }

    private static void completePendingReview(String session) {
        if (pendingReview == null || !pendingReview.id().equals(session)) return;
        PendingReview review = pendingReview;
        pendingReview = null;
        send(CollaborationProtocol.setReview(review.status(), review.category(), review.tags(), review.note()));
        requestLabelIndexRaw();
    }

    private static void applyPendingSnapshotIfComplete() {
        if (pendingSnapshot == null || !pendingSnapshot.isComplete()) return;

        PendingSnapshot snapshot = pendingSnapshot;
        pendingSnapshot = null;
        MCwizLabelerClient.SELECTION.replaceMaskFromServer(
                snapshot.origin,
                snapshot.width,
                snapshot.height,
                snapshot.length,
                snapshot.bytes);
    }

    private static void message(String text) {
        Minecraft client = Minecraft.getInstance();
        if (client.player != null) {
            client.player.displayClientMessage(Component.literal(text), false);
        }
    }

    private CollaborationClient() {
    }

    private static final class PendingSnapshot {
        private final String session;
        private final long revision;
        private final BlockPos origin;
        private final int width;
        private final int height;
        private final int length;
        private final int included;
        private final int chunkCount;
        private final byte[] bytes;
        private final boolean[] received;
        private int receivedChunks;

        private PendingSnapshot(String session, long revision, BlockPos origin, int width, int height, int length,
                                int included, int totalBytes, int chunkCount) {
            this.session = session;
            this.revision = revision;
            this.origin = origin;
            this.width = width;
            this.height = height;
            this.length = length;
            this.included = included;
            this.chunkCount = chunkCount;
            this.bytes = new byte[totalBytes];
            this.received = new boolean[chunkCount];
        }

        private boolean matches(String session, long revision) {
            return this.session.equals(session) && this.revision == revision;
        }

        private void receive(int index, int offset, byte[] chunk) {
            if (index < 0 || index >= chunkCount || received[index]) return;
            if (offset < 0 || offset + chunk.length > bytes.length) return;
            System.arraycopy(chunk, 0, bytes, offset, chunk.length);
            received[index] = true;
            receivedChunks++;
        }

        private boolean isComplete() {
            return receivedChunks == chunkCount;
        }
    }

    private record PendingCreate(
            String id,
            String category,
            String description,
            BlockPos origin,
            int width,
            int height,
            int length) {
    }

    private record PendingReview(
            String id,
            String status,
            String category,
            String tags,
            String note) {
    }
}
