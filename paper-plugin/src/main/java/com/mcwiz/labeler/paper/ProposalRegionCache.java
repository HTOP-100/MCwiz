package com.mcwiz.labeler.paper;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.bukkit.Bukkit;
import org.bukkit.World;
import org.bukkit.entity.Player;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.logging.Logger;

class ProposalRegionCache {

    private static final String DIFF_PROPOSAL_FORMAT = "mcwiz_diff_proposal_v1";

    private final MCwizLabelerPaperPlugin plugin;
    private final Map<String, ProposalRecord> proposals = new HashMap<>();
    private final Map<String, RegionKey> proposalToRegion = new HashMap<>();
    private final Map<RegionKey, Set<String>> regionProposalIds = new HashMap<>();
    private final Set<RegionKey> loadedRegions = new HashSet<>();
    private final Logger logger;

    ProposalRegionCache(MCwizLabelerPaperPlugin plugin, Map<String, LabelSession> sessions) {
        this.plugin = plugin;
        this.logger = plugin.getLogger();
    }

    synchronized boolean isRegionLoaded(RegionKey key) {
        return loadedRegions.contains(key);
    }

    synchronized Set<RegionKey> getLoadedRegions() {
        return new HashSet<>(loadedRegions);
    }

    synchronized RegionKey regionForSession(String sessionId) {
        return proposalToRegion.get(sessionId);
    }

    synchronized boolean hasProposal(String sessionId) {
        return proposals.containsKey(sessionId);
    }

    synchronized boolean shouldUseDraftForProposal(String sessionId) {
        return shouldUseDraftMask(plugin.draftPath(sessionId));
    }

    synchronized ProposalRecord summary(String sessionId) {
        return proposals.get(sessionId);
    }

    synchronized int loadedProposalCount() {
        int count = 0;
        for (Set<String> ids : regionProposalIds.values()) {
            count += ids.size();
        }
        return count;
    }

    /**
     * Indexes the proposals of one region file.
     *
     * <p>The file is read and parsed without holding the monitor. The server thread calls
     * {@link #summary} for every mask request, so parsing a file of several megabytes under the
     * lock froze the server for as long as the parse took.
     */
    void loadRegion(RegionKey key, World world, Path jsonlDir) {
        if (isRegionLoaded(key)) return;
        Path file = jsonlDir.resolve(key.jsonlFileName());
        if (!Files.exists(file)) {
            synchronized (this) {
                loadedRegions.add(key);
            }
            return;
        }

        List<ProposalRecord> records = new ArrayList<>();
        int skipped = 0;
        String firstError = null;
        try {
            byte[] data = Files.readAllBytes(file);
            int start = 0;
            while (start < data.length) {
                int end = start;
                while (end < data.length && data[end] != '\n') end++;
                // The offset is the byte position of the line, which readProposalRoot seeks to.
                String line = new String(data, start, end - start, StandardCharsets.UTF_8).trim();
                if (!line.isEmpty()) {
                    try {
                        ProposalRecord record = parseProposalLine(line, world, file, start);
                        if (record != null) {
                            records.add(record);
                        }
                    } catch (Exception e) {
                        skipped++;
                        if (firstError == null) {
                            firstError = e.getMessage();
                        }
                    }
                }
                start = end + 1;
            }
        } catch (IOException e) {
            logger.warning("Could not read " + file + ": " + e.getMessage());
        }

        int count = records.size();
        synchronized (this) {
            // Another task may have indexed the same region while this one was parsing.
            if (loadedRegions.contains(key)) return;
            Set<String> ids = new HashSet<>();
            for (ProposalRecord record : records) {
                proposals.put(record.id(), record);
                proposalToRegion.put(record.id(), key);
                ids.add(record.id());
            }
            regionProposalIds.put(key, ids);
            loadedRegions.add(key);
        }
        logger.info("Indexed region " + key + ": " + count + " proposal summaries");
        if (skipped > 0) {
            logger.warning("Skipped " + skipped + " proposal records in " + file.getFileName()
                    + (firstError == null ? "" : ": " + firstError));
        }
    }

    /**
     * Drops a region's proposals unless a player is within {@code keepRadius} regions of it.
     * The radius must match the radius regions are loaded with, or neighbours loaded for a player
     * are evicted while that player still stands next to them.
     */
    synchronized void evictIfUnoccupied(RegionKey key, int keepRadius) {
        if (!loadedRegions.contains(key)) return;
        for (Player player : Bukkit.getOnlinePlayers()) {
            RegionKey playerRegion = RegionKey.fromBlock(
                    player.getLocation().getBlockX(), player.getLocation().getBlockZ());
            if (Math.abs(playerRegion.rx() - key.rx()) <= keepRadius
                    && Math.abs(playerRegion.rz() - key.rz()) <= keepRadius) return;
        }
        Set<String> ids = regionProposalIds.remove(key);
        if (ids != null) {
            for (String id : ids) {
                proposals.remove(id);
                proposalToRegion.remove(id);
            }
        }
        loadedRegions.remove(key);
        logger.info("Evicted proposal summaries for " + key.jsonlFileName()
                + " (" + (ids == null ? 0 : ids.size()) + " proposals)");
    }

    synchronized void addNearbySummaries(
            Player player,
            List<CollaborationProtocol.LabelSummary> summaries,
            Set<String> existingIds,
            long maxDistanceSq) {
        int px = player.getLocation().getBlockX();
        int pz = player.getLocation().getBlockZ();
        for (ProposalRecord proposal : proposals.values()) {
            if (existingIds.contains(proposal.id())) continue;
            if (!proposal.hasWorld(player.getWorld())) continue;
            if (!proposal.hasMask()) continue;
            int cx = proposal.originX() + proposal.width() / 2;
            int cz = proposal.originZ() + proposal.length() / 2;
            long dx = (long) px - cx;
            long dz = (long) pz - cz;
            if (dx * dx + dz * dz > maxDistanceSq) continue;
            summaries.add(proposal.toSummary());
            existingIds.add(proposal.id());
        }
    }

    synchronized LabelSession loadProposalSession(String sessionId, World world) {
        ProposalRecord proposal = proposals.get(sessionId);
        if (proposal == null) return null;
        Path draft = plugin.draftPath(sessionId);
        if (Files.exists(draft) && shouldUseDraftMask(draft)) {
            return plugin.loadSessionDraft(sessionId);
        }
        JsonObject root = readProposalRoot(proposal);
        if (root == null) return null;
        return sessionFromProposal(root, world);
    }

    synchronized ProposalMaskResponse loadMaskResponse(String sessionId, long expectedRevision, World world, int maxUncompressedBytes) {
        ProposalRecord proposal = proposals.get(sessionId);
        if (proposal == null) {
            return ProposalMaskResponse.missing(sessionId, expectedRevision);
        }
        if (expectedRevision != 0L && expectedRevision != proposal.revision()) {
            return ProposalMaskResponse.missing(sessionId, expectedRevision);
        }
        if (isRejected(proposal.reviewStatus())) {
            return ProposalMaskResponse.missing(sessionId, proposal.revision());
        }

        Path draft = plugin.draftPath(sessionId);
        if (Files.exists(draft) && shouldUseDraftMask(draft)) {
            LabelSession draftSession = plugin.loadSessionDraft(sessionId);
            return responseFromSession(draftSession, maxUncompressedBytes);
        }

        JsonObject root = readProposalRoot(proposal);
        if (root == null) {
            return ProposalMaskResponse.missing(sessionId, proposal.revision());
        }
        LabelSession session = sessionFromProposal(root, world);
        return responseFromSession(session, maxUncompressedBytes);
    }

    private ProposalRecord parseProposalLine(String line, World world, Path file, long offset) {
        JsonElement el = JsonParser.parseString(line);
        if (!el.isJsonObject()) return null;
        JsonObject root = el.getAsJsonObject();
        if (!DIFF_PROPOSAL_FORMAT.equals(optionalString(root, "format"))) return null;

        String proposalId = requireString(root, "id");
        String sessionId = plugin.normalizeSession(proposalId);
        Path draft = plugin.draftPath(sessionId);
        if (Files.exists(draft)) {
            ProposalRecord draftRecord = parseDraftSummary(sessionId, draft, world, file, offset);
            if (draftRecord != null) {
                return draftRecord;
            }
        }

        JsonObject origin = requireObject(root, "origin");
        JsonObject dimensions = requireObject(root, "dimensions");
        String category = optionalString(root, "primary_category");
        if (category == null || category.isBlank()) {
            category = optionalString(root, "category");
        }
        if (category == null || category.isBlank()) {
            category = "unknown_modified";
        }
        String reviewStatus = optionalString(root, "review_status");
        if (reviewStatus == null || reviewStatus.isBlank()) {
            reviewStatus = "pending";
        }
        String visualLayer = visualLayer(root, category, tagsAsString(root), "diff_proposal");
        return new ProposalRecord(
                sessionId,
                category,
                "diff_proposal",
                reviewStatus,
                tagsAsString(root),
                visualLayer,
                root.has("revision") ? root.get("revision").getAsLong() : 1L,
                true,
                requireInt(origin, "x"),
                requireInt(origin, "y"),
                requireInt(origin, "z"),
                requireInt(dimensions, "width"),
                requireInt(dimensions, "height"),
                requireInt(dimensions, "length"),
                root.has("included_blocks") ? root.get("included_blocks").getAsInt() : 0,
                world.getUID().toString(),
                world.getName(),
                file,
                offset);
    }

    private ProposalRecord parseDraftSummary(String sessionId, Path draft, World world, Path proposalFile, long offset) {
        try {
            JsonObject root = JsonParser.parseString(Files.readString(draft)).getAsJsonObject();
            JsonObject origin = requireObject(root, "origin");
            JsonObject dimensions = requireObject(root, "dimensions");
            String category = optionalString(root, "category");
            if (category == null || category.isBlank()) {
                category = optionalString(root, "primary_category");
            }
            if (category == null || category.isBlank()) {
                category = "unknown_modified";
            }
            String sourceType = optionalString(root, "source_type");
            if (sourceType == null || sourceType.isBlank()) {
                sourceType = "diff_proposal";
            }
            String visualLayer = visualLayer(root, category, tagsAsString(root), sourceType);
            return new ProposalRecord(
                    sessionId,
                    category,
                    sourceType,
                    optionalString(root, "review_status") == null ? "pending" : optionalString(root, "review_status"),
                    tagsAsString(root),
                    visualLayer,
                    root.has("revision") ? root.get("revision").getAsLong() : 1L,
                    true,
                    requireInt(origin, "x"),
                    requireInt(origin, "y"),
                    requireInt(origin, "z"),
                    requireInt(dimensions, "width"),
                    requireInt(dimensions, "height"),
                    requireInt(dimensions, "length"),
                    root.has("included_blocks") ? root.get("included_blocks").getAsInt() : 0,
                    world.getUID().toString(),
                    world.getName(),
                    proposalFile,
                    offset);
        } catch (Exception e) {
            logger.warning("Could not read draft summary " + draft.getFileName() + ": " + e.getMessage());
            return null;
        }
    }

    private JsonObject readProposalRoot(ProposalRecord proposal) {
        try (RandomAccessFile raf = new RandomAccessFile(proposal.file().toFile(), "r")) {
            raf.seek(proposal.offset());
            // RandomAccessFile.readLine reads one byte per call, which takes seconds for a large mask.
            ByteArrayOutputStream bytes = new ByteArrayOutputStream(1 << 16);
            byte[] buffer = new byte[1 << 16];
            boolean lineEnded = false;
            int read;
            while (!lineEnded && (read = raf.read(buffer)) > 0) {
                int end = 0;
                while (end < read && buffer[end] != '\n') end++;
                bytes.write(buffer, 0, end);
                lineEnded = end < read;
            }
            String line = bytes.toString(StandardCharsets.UTF_8).trim();
            if (line.isEmpty()) return null;
            JsonElement el = JsonParser.parseString(line);
            return el.isJsonObject() ? el.getAsJsonObject() : null;
        } catch (Exception e) {
            logger.warning("Could not load proposal " + proposal.id() + ": " + e.getMessage());
            return null;
        }
    }

    private static boolean shouldUseDraftMask(Path draft) {
        try {
            JsonObject root = JsonParser.parseString(Files.readString(draft)).getAsJsonObject();
            String sourceType = optionalString(root, "source_type");
            String status = optionalString(root, "review_status");
            long revision = root.has("revision") ? root.get("revision").getAsLong() : 0L;
            boolean untouchedPendingProposal = "diff_proposal".equals(sourceType)
                    && (status == null || status.isBlank() || "pending".equals(status))
                    && revision <= 1L
                    && optionalString(root, "reviewer") == null
                    && optionalString(root, "reviewed_at") == null;
            return !untouchedPendingProposal;
        } catch (Exception e) {
            return true;
        }
    }

    private LabelSession sessionFromProposal(JsonObject root, World world) {
        JsonObject origin = requireObject(root, "origin");
        JsonObject dimensions = requireObject(root, "dimensions");
        int width = requireInt(dimensions, "width");
        int height = requireInt(dimensions, "height");
        int length = requireInt(dimensions, "length");
        byte[] maskBytes = Base64.getDecoder().decode(requireString(root, "mask_bits_base64"));
        MaskState mask = MaskState.fromPythonXyzBytes(
                requireInt(origin, "x"),
                requireInt(origin, "y"),
                requireInt(origin, "z"),
                width,
                height,
                length,
                maskBytes);

        String proposalId = requireString(root, "id");
        String sessionId = plugin.normalizeSession(proposalId);
        String category = optionalString(root, "primary_category");
        if (category == null || category.isBlank()) {
            category = optionalString(root, "category");
        }
        if (category == null || category.isBlank()) {
            category = "unknown_modified";
        }
        String status = optionalString(root, "review_status");
        LabelSession session = new LabelSession(sessionId);
        session.restore(
                world.getUID(),
                world.getName(),
                root.has("revision") ? root.get("revision").getAsLong() : 1L,
                mask,
                category,
                optionalString(root, "description"),
                "diff_proposal",
                proposalId,
                optionalString(root, "parent_id"),
                status == null || status.isBlank() ? "pending" : status,
                tagsAsString(root),
                optionalString(root, "reviewer"),
                optionalString(root, "reviewed_at"),
                optionalString(root, "review_note"),
                visualLayer(root, category, tagsAsString(root), "diff_proposal"));
        return session;
    }

    private static ProposalMaskResponse responseFromSession(LabelSession session, int maxUncompressedBytes) {
        if (session == null || !session.hasMask() || isRejected(session.reviewStatus())) {
            return ProposalMaskResponse.missing(session == null ? "" : session.id(), session == null ? 0L : session.revision());
        }
        MaskState mask = session.mask();
        byte[] bytes = mask.maskBytes();
        if (bytes.length > maxUncompressedBytes) {
            return ProposalMaskResponse.missing(session.id(), session.revision());
        }
        return new ProposalMaskResponse(
                session.id(),
                session.revision(),
                true,
                mask.originX(),
                mask.originY(),
                mask.originZ(),
                mask.width(),
                mask.height(),
                mask.length(),
                mask.includedCount(),
                session.visualLayer(),
                session.category(),
                bytes.length,
                MCwizLabelerPaperPlugin.compressZlib(bytes));
    }

    private static boolean isRejected(String status) {
        return "rejected_hard".equals(status) || "rejected_ignore".equals(status);
    }

    private static String visualLayer(JsonObject root, String category, String tags, String sourceType) {
        String direct = optionalString(root, "visual_layer");
        if (isKnownLayer(direct)) return direct.trim().toLowerCase();
        JsonElement stats = root.get("stats");
        if (stats != null && stats.isJsonObject()) {
            String layer = optionalString(stats.getAsJsonObject(), "component_layer");
            if (isKnownLayer(layer)) return layer.trim().toLowerCase();
        }
        if ("landscape".equals(category)) return "landscape";
        if (tags != null && tags.contains("landscape")) return "landscape";
        return "diff_proposal".equals(sourceType) ? "object" : "manual";
    }

    private static boolean isKnownLayer(String value) {
        if (value == null) return false;
        String normalized = value.trim().toLowerCase();
        return normalized.equals("object") || normalized.equals("landscape") || normalized.equals("manual");
    }

    private static JsonObject requireObject(JsonObject obj, String key) {
        if (!obj.has(key) || !obj.get(key).isJsonObject()) {
            throw new IllegalArgumentException("Missing object: " + key);
        }
        return obj.getAsJsonObject(key);
    }

    private static int requireInt(JsonObject obj, String key) {
        if (!obj.has(key) || !obj.get(key).isJsonPrimitive()) {
            throw new IllegalArgumentException("Missing number: " + key);
        }
        return obj.get(key).getAsInt();
    }

    private static String requireString(JsonObject obj, String key) {
        String value = optionalString(obj, key);
        if (value == null) {
            throw new IllegalArgumentException("Missing string: " + key);
        }
        return value;
    }

    private static String optionalString(JsonObject obj, String key) {
        JsonElement e = obj.get(key);
        if (e == null || e.isJsonNull() || !e.isJsonPrimitive()) {
            return null;
        }
        return e.getAsString();
    }

    private static String tagsAsString(JsonObject root) {
        JsonElement tags = root.get("tags");
        if (tags == null || tags.isJsonNull()) {
            return "";
        }
        if (tags.isJsonArray()) {
            List<String> out = new ArrayList<>();
            for (JsonElement item : tags.getAsJsonArray()) {
                if (!item.isJsonPrimitive()) continue;
                String value = item.getAsString().trim();
                if (!value.isEmpty()) out.add(value);
            }
            return String.join(",", out);
        }
        if (!tags.isJsonPrimitive()) {
            return "";
        }
        return tags.getAsString().trim();
    }

    record ProposalRecord(
            String id,
            String category,
            String sourceType,
            String reviewStatus,
            String tags,
            String visualLayer,
            long revision,
            boolean hasMask,
            int originX,
            int originY,
            int originZ,
            int width,
            int height,
            int length,
            int includedCount,
            String worldId,
            String worldName,
            Path file,
            long offset) {

        boolean hasWorld(World world) {
            return worldId == null || worldId.isBlank() || world.getUID().toString().equals(worldId)
                    || worldName == null || worldName.isBlank() || world.getName().equals(worldName);
        }

        CollaborationProtocol.LabelSummary toSummary() {
            return new CollaborationProtocol.LabelSummary(
                    id,
                    category,
                    sourceType,
                    reviewStatus,
                    tags,
                    visualLayer,
                    revision,
                    hasMask,
                    originX,
                    originY,
                    originZ,
                    width,
                    height,
                    length,
                    includedCount);
        }
    }
}
