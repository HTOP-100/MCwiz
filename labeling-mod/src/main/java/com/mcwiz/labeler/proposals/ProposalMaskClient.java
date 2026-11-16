package com.mcwiz.labeler.proposals;

import com.mcwiz.labeler.collab.CollaborationClient;
import com.mcwiz.labeler.collab.CollaborationLabelOverlay;
import com.mcwiz.labeler.collab.CollaborationProtocol;
import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Comparator;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.zip.InflaterInputStream;

public final class ProposalMaskClient {
    private static final int MAX_CLIENT_MASKS = 512;
    private static final int MAX_CLIENT_UNCOMPRESSED_BYTES = 64 * 1024 * 1024;
    private static final int MAX_MASK_REQUESTS_PER_TICK = 12;
    private static final int MAX_PENDING_REQUESTS = 128;
    private static final int MAX_MASK_BYTES = 1_048_576;
    private static final long REQUEST_EXPIRE_TICKS = 20L * 20L;
    private static final long FAILED_RETRY_TICKS = 20L * 10L;
    private static final double PICK_RANGE = 256.0;

    private static boolean enabled;
    private static Style style = Style.MASKS;
    private static int radiusBlocks = 256;
    private static long tick;
    private static int revision;
    private static String selectedId = "";
    private static boolean renderLimitReached;
    private static int cachedBytes;

    private static final Map<String, CollaborationLabelOverlay.RemoteLabel> labels = new LinkedHashMap<>();
    private static final Map<MaskKey, ProposalMask> masks = new LinkedHashMap<>(128, 0.75f, true);
    private static final Map<MaskKey, Long> requested = new HashMap<>();
    private static final Map<MaskKey, Long> failed = new HashMap<>();
    private static final Map<MaskKey, PendingMask> pending = new HashMap<>();

    public static void tick(Minecraft client) {
        tick++;
        expireRequests();
        if (client.level == null || client.player == null) {
            renderLimitReached = false;
            return;
        }
        if (!enabled) return;
        requestNearbyMasks(client.player);
        evictFarMasks(client.player);
    }

    public static void handleLabelIndex(List<CollaborationLabelOverlay.RemoteLabel> newLabels) {
        labels.clear();
        for (CollaborationLabelOverlay.RemoteLabel label : newLabels) {
            labels.put(label.id(), label);
        }
        Iterator<Map.Entry<MaskKey, ProposalMask>> maskIterator = masks.entrySet().iterator();
        while (maskIterator.hasNext()) {
            Map.Entry<MaskKey, ProposalMask> entry = maskIterator.next();
            MaskKey key = entry.getKey();
            CollaborationLabelOverlay.RemoteLabel label = labels.get(key.id());
            boolean remove = label == null || label.revision() != key.revision();
            if (remove) {
                cachedBytes -= entry.getValue().uncompressedBytes();
                maskIterator.remove();
                revision++;
            }
        }
        requested.keySet().removeIf(key -> {
            CollaborationLabelOverlay.RemoteLabel label = labels.get(key.id());
            return label == null || label.revision() != key.revision();
        });
        failed.keySet().removeIf(key -> {
            CollaborationLabelOverlay.RemoteLabel label = labels.get(key.id());
            return label == null || label.revision() != key.revision();
        });
    }

    public static void handleMaskBegin(
            String id,
            long maskRevision,
            boolean present,
            int x,
            int y,
            int z,
            int width,
            int height,
            int length,
            int included,
            String visualLayer,
            String category,
            int uncompressedBytes,
            int compressedBytes,
            int chunkCount) {
        MaskKey key = new MaskKey(id, maskRevision);
        requested.remove(key);
        pending.remove(key);

        if (!present) {
            failed.put(key, tick + FAILED_RETRY_TICKS);
            revision++;
            return;
        }
        if (width <= 0 || height <= 0 || length <= 0
                || uncompressedBytes < 0 || uncompressedBytes > MAX_MASK_BYTES
                || compressedBytes < 0 || compressedBytes > MAX_MASK_BYTES
                || chunkCount < 0 || chunkCount > 512) {
            failed.put(key, tick + FAILED_RETRY_TICKS);
            revision++;
            return;
        }

        PendingMask mask = new PendingMask(
                key,
                x,
                y,
                z,
                width,
                height,
                length,
                included,
                normalizeLayer(visualLayer),
                category == null ? "" : category,
                uncompressedBytes,
                compressedBytes,
                chunkCount);
        pending.put(key, mask);
        applyPendingIfComplete(mask);
    }

    public static void handleMaskChunk(String id, long maskRevision, int index, int offset, byte[] bytes) {
        MaskKey key = new MaskKey(id, maskRevision);
        PendingMask mask = pending.get(key);
        if (mask == null) return;
        if (!mask.receive(index, offset, bytes)) {
            pending.remove(key);
            failed.put(key, tick + FAILED_RETRY_TICKS);
            revision++;
            return;
        }
        applyPendingIfComplete(mask);
    }

    public static boolean isEnabled() {
        return enabled;
    }

    public static void setEnabled(boolean value) {
        enabled = value;
        renderLimitReached = false;
    }

    public static void toggle() {
        setEnabled(!enabled);
    }

    public static int setRadius(int blocks) {
        radiusBlocks = Math.max(16, Math.min(blocks, 1024));
        return radiusBlocks;
    }

    public static int radiusBlocks() {
        return radiusBlocks;
    }

    public static Style style() {
        return style;
    }

    public static void setStyle(Style newStyle) {
        style = newStyle == null ? Style.MASKS : newStyle;
    }

    public static void clearCache() {
        masks.clear();
        requested.clear();
        failed.clear();
        pending.clear();
        cachedBytes = 0;
        renderLimitReached = false;
        revision++;
    }

    public static void resetAll() {
        enabled = false;
        style = Style.MASKS;
        radiusBlocks = 256;
        selectedId = "";
        labels.clear();
        clearCache();
    }

    public static String statusText() {
        int loaded = masks.size();
        int included = 0;
        for (ProposalMask mask : masks.values()) {
            included += mask.includedCount();
        }
        String suffix = renderLimitReached ? " (proposal render limit reached)" : "";
        return "Proposal masks " + (enabled ? "on" : "off")
                + " style=" + style.name().toLowerCase()
                + " radius=" + radiusBlocks
                + " labels=" + labels.size()
                + " loaded=" + loaded
                + " requested=" + requested.size()
                + " failed=" + failed.size()
                + " voxels=" + included
                + " cache=" + (cachedBytes / 1024 / 1024) + " MiB" + suffix;
    }

    public static boolean shouldRenderBox(CollaborationLabelOverlay.RemoteLabel label) {
        if (isRejected(label.reviewStatus())) return false;
        if (!enabled) return true;
        if (!"diff_proposal".equals(label.sourceType())) return true;
        if (style == Style.BOXES || style == Style.BOTH) return true;
        return isSelectedOrActive(label.id());
    }

    public static boolean shouldRenderMasks() {
        return enabled && (style == Style.MASKS || style == Style.BOTH);
    }

    public static boolean isSelectedOrActive(String id) {
        if (id == null) return false;
        if (id.equals(selectedId)) return true;
        return CollaborationClient.isActive() && id.equals(CollaborationClient.sessionId());
    }

    public static void setSelectedId(String id) {
        selectedId = id == null ? "" : id;
    }

    public static void setRenderLimitReached(boolean reached) {
        renderLimitReached = reached;
    }

    public static int revision() {
        return revision;
    }

    public static List<ProposalMask> loadedMasksSnapshot() {
        List<ProposalMask> out = new ArrayList<>();
        for (ProposalMask mask : masks.values()) {
            CollaborationLabelOverlay.RemoteLabel label = labels.get(mask.id());
            if (label == null || label.revision() != mask.revision() || isRejected(label.reviewStatus())) continue;
            if (isSelectedOrActive(mask.id())) continue;
            mask.lastSeenTick = tick;
            out.add(mask);
        }
        return out;
    }

    public static CollaborationLabelOverlay.RemoteLabel label(String id) {
        return labels.get(id);
    }

    public static long exactOverlap(BlockPos min, BlockPos max, CollaborationLabelOverlay.RemoteLabel label) {
        ProposalMask mask = masks.get(new MaskKey(label.id(), label.revision()));
        if (mask == null) return -1L;
        return mask.overlap(min, max);
    }

    public static CollaborationLabelOverlay.RemoteLabel pickProposal(Minecraft client) {
        if (!enabled || client.player == null || client.level == null) return null;
        Vec3 start = client.gameRenderer.getMainCamera().getPosition();
        org.joml.Vector3f look = client.gameRenderer.getMainCamera().getLookVector();
        Vec3 end = start.add(look.x * PICK_RANGE, look.y * PICK_RANGE, look.z * PICK_RANGE);

        List<PickCandidate> candidates = new ArrayList<>();
        for (ProposalMask mask : loadedMasksSnapshot()) {
            Optional<Vec3> hit = mask.box().clip(start, end);
            if (hit.isEmpty()) continue;
            double distSq = hit.get().distanceToSqr(start);
            candidates.add(new PickCandidate(mask, distSq));
        }
        candidates.sort(Comparator.comparingDouble(PickCandidate::distanceSq));
        for (PickCandidate candidate : candidates) {
            ProposalMask mask = candidate.mask();
            double startDist = Math.sqrt(candidate.distanceSq());
            for (double dist = startDist; dist <= PICK_RANGE; dist += 0.35) {
                Vec3 p = start.add(look.x * dist, look.y * dist, look.z * dist);
                if (!mask.box().inflate(0.25).contains(p)) {
                    if (dist > startDist + 2.0) break;
                    continue;
                }
                int x = (int) Math.floor(p.x);
                int y = (int) Math.floor(p.y);
                int z = (int) Math.floor(p.z);
                if (mask.hasWorld(x, y, z)) {
                    setSelectedId(mask.id());
                    return labels.get(mask.id());
                }
            }
        }
        return null;
    }

    private static void requestNearbyMasks(Player player) {
        List<RequestCandidate> candidates = new ArrayList<>();
        for (CollaborationLabelOverlay.RemoteLabel label : labels.values()) {
            if (!label.hasMask() || isRejected(label.reviewStatus()) || isSelectedOrActive(label.id())) continue;
            if (!isNear(label, player.position(), radiusBlocks)) continue;
            MaskKey key = new MaskKey(label.id(), label.revision());
            if (masks.containsKey(key) || requested.containsKey(key) || pending.containsKey(key)) continue;
            Long failedUntil = failed.get(key);
            if (failedUntil != null && failedUntil > tick) continue;
            candidates.add(new RequestCandidate(label, distanceSq(label, player.position())));
        }
        if (candidates.isEmpty()) return;
        candidates.sort(Comparator.comparingDouble(RequestCandidate::distanceSq));

        int budget = Math.min(MAX_MASK_REQUESTS_PER_TICK, MAX_PENDING_REQUESTS - requested.size());
        if (budget <= 0) return;
        List<CollaborationProtocol.ProposalMaskRequest> request = new ArrayList<>(budget);
        for (RequestCandidate candidate : candidates) {
            if (request.size() >= budget) break;
            CollaborationLabelOverlay.RemoteLabel label = candidate.label();
            MaskKey key = new MaskKey(label.id(), label.revision());
            requested.put(key, tick);
            request.add(new CollaborationProtocol.ProposalMaskRequest(label.id(), label.revision()));
        }
        CollaborationClient.requestProposalMasks(request);
    }

    private static void evictFarMasks(Player player) {
        if (masks.size() <= MAX_CLIENT_MASKS && cachedBytes <= MAX_CLIENT_UNCOMPRESSED_BYTES) return;
        Vec3 pos = player.position();
        Iterator<Map.Entry<MaskKey, ProposalMask>> iterator = masks.entrySet().iterator();
        while ((masks.size() > MAX_CLIENT_MASKS || cachedBytes > MAX_CLIENT_UNCOMPRESSED_BYTES) && iterator.hasNext()) {
            ProposalMask mask = iterator.next().getValue();
            if (distanceSq(mask, pos) <= (long) (radiusBlocks + 128) * (radiusBlocks + 128)) continue;
            cachedBytes -= mask.uncompressedBytes();
            iterator.remove();
            revision++;
        }
        iterator = masks.entrySet().iterator();
        while ((masks.size() > MAX_CLIENT_MASKS || cachedBytes > MAX_CLIENT_UNCOMPRESSED_BYTES) && iterator.hasNext()) {
            ProposalMask mask = iterator.next().getValue();
            cachedBytes -= mask.uncompressedBytes();
            iterator.remove();
            revision++;
        }
    }

    private static void applyPendingIfComplete(PendingMask pendingMask) {
        if (!pendingMask.complete()) return;
        pending.remove(pendingMask.key());
        try {
            byte[] packed = inflate(pendingMask.compressed, pendingMask.uncompressedBytes);
            BitSet bits = BitSet.valueOf(packed);
            ProposalMask old = masks.remove(pendingMask.key());
            if (old != null) {
                cachedBytes -= old.uncompressedBytes();
            }
            ProposalMask mask = new ProposalMask(
                    pendingMask.key().id(),
                    pendingMask.key().revision(),
                    pendingMask.originX,
                    pendingMask.originY,
                    pendingMask.originZ,
                    pendingMask.width,
                    pendingMask.height,
                    pendingMask.length,
                    pendingMask.includedCount,
                    pendingMask.visualLayer,
                    pendingMask.category,
                    pendingMask.uncompressedBytes,
                    bits,
                    tick);
            masks.put(pendingMask.key(), mask);
            cachedBytes += pendingMask.uncompressedBytes;
            revision++;
        } catch (Exception e) {
            failed.put(pendingMask.key(), tick + FAILED_RETRY_TICKS);
            revision++;
        }
    }

    private static boolean isNear(CollaborationLabelOverlay.RemoteLabel label, Vec3 pos, int radius) {
        return distanceSq(label, pos) <= (long) radius * radius;
    }

    private static double distanceSq(CollaborationLabelOverlay.RemoteLabel label, Vec3 pos) {
        double closestX = clamp(pos.x, label.x(), label.x() + label.width());
        double closestY = clamp(pos.y, label.y(), label.y() + label.height());
        double closestZ = clamp(pos.z, label.z(), label.z() + label.length());
        double dx = pos.x - closestX;
        double dy = pos.y - closestY;
        double dz = pos.z - closestZ;
        return dx * dx + dy * dy + dz * dz;
    }

    private static double distanceSq(ProposalMask mask, Vec3 pos) {
        double closestX = clamp(pos.x, mask.originX(), mask.originX() + mask.width());
        double closestY = clamp(pos.y, mask.originY(), mask.originY() + mask.height());
        double closestZ = clamp(pos.z, mask.originZ(), mask.originZ() + mask.length());
        double dx = pos.x - closestX;
        double dy = pos.y - closestY;
        double dz = pos.z - closestZ;
        return dx * dx + dy * dy + dz * dz;
    }

    private static void expireRequests() {
        requested.entrySet().removeIf(entry -> tick - entry.getValue() > REQUEST_EXPIRE_TICKS);
        failed.entrySet().removeIf(entry -> entry.getValue() <= tick);
    }

    private static byte[] inflate(byte[] compressed, int expectedBytes) throws IOException {
        try (InflaterInputStream in = new InflaterInputStream(new ByteArrayInputStream(compressed));
             ByteArrayOutputStream out = new ByteArrayOutputStream(expectedBytes)) {
            byte[] buffer = new byte[8192];
            int read;
            while ((read = in.read(buffer)) >= 0) {
                out.write(buffer, 0, read);
                if (out.size() > expectedBytes) {
                    throw new IOException("proposal mask expanded past expected size");
                }
            }
            byte[] result = out.toByteArray();
            if (result.length != expectedBytes) {
                throw new IOException("proposal mask decompressed size mismatch");
            }
            return result;
        }
    }

    private static boolean isRejected(String status) {
        return "rejected_hard".equals(status) || "rejected_ignore".equals(status);
    }

    private static String normalizeLayer(String layer) {
        if ("landscape".equals(layer)) return "landscape";
        if ("manual".equals(layer)) return "manual";
        return "object";
    }

    private static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }

    public enum Style {
        MASKS,
        BOXES,
        BOTH
    }

    public record MaskKey(String id, long revision) {
    }

    public static final class ProposalMask {
        private final String id;
        private final long revision;
        private final int originX;
        private final int originY;
        private final int originZ;
        private final int width;
        private final int height;
        private final int length;
        private final int includedCount;
        private final String visualLayer;
        private final String category;
        private final int uncompressedBytes;
        private final BitSet bits;
        private long lastSeenTick;

        private ProposalMask(String id, long revision, int originX, int originY, int originZ,
                             int width, int height, int length, int includedCount,
                             String visualLayer, String category, int uncompressedBytes,
                             BitSet bits, long lastSeenTick) {
            this.id = id;
            this.revision = revision;
            this.originX = originX;
            this.originY = originY;
            this.originZ = originZ;
            this.width = width;
            this.height = height;
            this.length = length;
            this.includedCount = includedCount;
            this.visualLayer = visualLayer;
            this.category = category;
            this.uncompressedBytes = uncompressedBytes;
            this.bits = bits;
            this.lastSeenTick = lastSeenTick;
        }

        public String id() { return id; }
        public long revision() { return revision; }
        public int originX() { return originX; }
        public int originY() { return originY; }
        public int originZ() { return originZ; }
        public int width() { return width; }
        public int height() { return height; }
        public int length() { return length; }
        public int includedCount() { return includedCount; }
        public String visualLayer() { return visualLayer; }
        public String category() { return category; }
        public int uncompressedBytes() { return uncompressedBytes; }
        public long lastSeenTick() { return lastSeenTick; }

        public AABB box() {
            return new AABB(originX, originY, originZ, originX + width, originY + height, originZ + length);
        }

        public boolean hasLocal(int x, int y, int z) {
            if (x < 0 || x >= width || y < 0 || y >= height || z < 0 || z >= length) return false;
            return bits.get(index(x, y, z, width, length));
        }

        public boolean hasWorld(int x, int y, int z) {
            return hasLocal(x - originX, y - originY, z - originZ);
        }

        public int nextSetBit(int fromIndex) {
            return bits.nextSetBit(fromIndex);
        }

        public int maxBitIndex() {
            return width * height * length;
        }

        public long overlap(BlockPos min, BlockPos max) {
            long count = 0;
            for (int bit = bits.nextSetBit(0); bit >= 0 && bit < maxBitIndex(); bit = bits.nextSetBit(bit + 1)) {
                int x = bit % width;
                int yz = bit / width;
                int z = yz % length;
                int y = yz / length;
                int wx = originX + x;
                int wy = originY + y;
                int wz = originZ + z;
                if (wx >= min.getX() && wx <= max.getX()
                        && wy >= min.getY() && wy <= max.getY()
                        && wz >= min.getZ() && wz <= max.getZ()) {
                    count++;
                }
            }
            return count;
        }

        private static int index(int x, int y, int z, int width, int length) {
            return (y * length + z) * width + x;
        }
    }

    private static final class PendingMask {
        private final MaskKey key;
        private final int originX;
        private final int originY;
        private final int originZ;
        private final int width;
        private final int height;
        private final int length;
        private final int includedCount;
        private final String visualLayer;
        private final String category;
        private final int uncompressedBytes;
        private final byte[] compressed;
        private final boolean[] received;
        private int receivedChunks;

        private PendingMask(MaskKey key, int originX, int originY, int originZ, int width, int height, int length,
                            int includedCount, String visualLayer, String category, int uncompressedBytes,
                            int compressedBytes, int chunkCount) {
            this.key = key;
            this.originX = originX;
            this.originY = originY;
            this.originZ = originZ;
            this.width = width;
            this.height = height;
            this.length = length;
            this.includedCount = includedCount;
            this.visualLayer = visualLayer;
            this.category = category;
            this.uncompressedBytes = uncompressedBytes;
            this.compressed = new byte[compressedBytes];
            this.received = new boolean[chunkCount];
        }

        private MaskKey key() {
            return key;
        }

        private boolean receive(int index, int offset, byte[] bytes) {
            if (index < 0 || index >= received.length || received[index]) return false;
            if (offset < 0 || offset + bytes.length > compressed.length) return false;
            System.arraycopy(bytes, 0, compressed, offset, bytes.length);
            received[index] = true;
            receivedChunks++;
            return true;
        }

        private boolean complete() {
            return receivedChunks == received.length;
        }
    }

    private record RequestCandidate(CollaborationLabelOverlay.RemoteLabel label, double distanceSq) {
    }

    private record PickCandidate(ProposalMask mask, double distanceSq) {
    }

    private ProposalMaskClient() {
    }
}
