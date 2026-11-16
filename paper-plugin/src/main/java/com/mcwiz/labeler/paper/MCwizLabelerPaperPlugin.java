package com.mcwiz.labeler.paper;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.bukkit.Bukkit;
import org.bukkit.ChatColor;
import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.command.Command;
import org.bukkit.command.CommandSender;
import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.player.PlayerJoinEvent;
import org.bukkit.event.player.PlayerMoveEvent;
import org.bukkit.event.player.PlayerQuitEvent;
import org.bukkit.plugin.java.JavaPlugin;
import org.bukkit.plugin.messaging.PluginMessageListener;
import org.jetbrains.annotations.NotNull;

import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.util.Base64;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.zip.DeflaterOutputStream;

public final class MCwizLabelerPaperPlugin extends JavaPlugin implements PluginMessageListener {
    private static final int SNAPSHOT_CHUNK_BYTES = 24_000;
    private static final int MAX_RAW_MASK_QUEUED_TILES_PER_PLAYER = 2048;
    private static final int MAX_PROPOSAL_MASK_QUEUED_PER_PLAYER = 512;
    private static final String DRAFT_FORMAT = "mcwiz_label_session_draft_v1";
    private static final String DIFF_PROPOSAL_FORMAT = "mcwiz_diff_proposal_v1";
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();

    private final Map<String, LabelSession> sessions = new HashMap<>();
    private final Map<UUID, String> playerSessions = new HashMap<>();
    private final Map<UUID, RegionKey> playerRegions = new HashMap<>();
    /** Block X/Z each player's label index was last built for. */
    private final Map<UUID, int[]> labelIndexPositions = new HashMap<>();
    private static final int LABEL_INDEX_REFRESH_BLOCKS = 128;
    private final Map<UUID, Deque<RawMaskTile>> rawMaskTileQueues = new HashMap<>();
    private final Map<UUID, Deque<ProposalMaskResponse>> proposalMaskQueues = new HashMap<>();
    private ProposalRegionCache regionCache;
    private RawMaskCache rawMaskCache;
    private Path proposalsDir;
    private int rawMaskDefaultRadiusChunks;
    private int rawMaskMaxRadiusChunks;
    private int rawMaskMaxTileResponsesPerTick;
    private int proposalMaskMaxResponsesPerTick;
    private int proposalMaskMaxUncompressedBytes;
    private int proposalRegionLoadRadius;
    private Map<ProposalMaskCacheKey, ProposalMaskResponse> proposalMaskCache;

    @Override
    public void onEnable() {
        getServer().getMessenger().registerIncomingPluginChannel(this, CollaborationProtocol.CHANNEL, this);
        getServer().getMessenger().registerOutgoingPluginChannel(this, CollaborationProtocol.CHANNEL);
        getDataFolder().mkdirs();

        saveDefaultConfig();
        String proposalsDirName = getConfig().getString("proposals-dir", "proposals-jsonl");
        proposalsDir = getDataFolder().toPath().resolve(proposalsDirName);
        regionCache = new ProposalRegionCache(this, sessions);
        String rawMaskCacheDirName = getConfig().getString("raw-mask-cache-dir", "raw-mask-cache");
        rawMaskDefaultRadiusChunks = Math.max(0, getConfig().getInt("raw-mask-default-radius-chunks", 6));
        rawMaskMaxRadiusChunks = Math.max(rawMaskDefaultRadiusChunks, getConfig().getInt("raw-mask-max-radius-chunks", 10));
        rawMaskMaxTileResponsesPerTick = Math.max(1, getConfig().getInt("raw-mask-max-tile-responses-per-tick", 12));
        int rawMaskServerCacheTiles = Math.max(0, getConfig().getInt("raw-mask-server-cache-tiles", 2048));
        proposalMaskMaxResponsesPerTick = Math.max(1, getConfig().getInt("proposal-mask-max-responses-per-tick", 16));
        proposalMaskMaxUncompressedBytes = Math.max(1024, getConfig().getInt("proposal-mask-max-uncompressed-bytes", 1_048_576));
        proposalRegionLoadRadius = Math.max(0, getConfig().getInt("proposal-region-load-radius", 0));
        int proposalMaskServerCacheMasks = Math.max(0, getConfig().getInt("proposal-mask-server-cache-masks", 512));
        proposalMaskCache = new LinkedHashMap<>(256, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<ProposalMaskCacheKey, ProposalMaskResponse> eldest) {
                return proposalMaskServerCacheMasks > 0 && size() > proposalMaskServerCacheMasks;
            }
        };
        rawMaskCache = new RawMaskCache(
                getDataFolder().toPath().resolve(rawMaskCacheDirName),
                rawMaskServerCacheTiles,
                getLogger());
        getServer().getPluginManager().registerEvents(new PlayerRegionTracker(), this);
        long sweepInterval = 6000L;
        getServer().getScheduler().runTaskTimer(this, () -> {
            for (RegionKey key : regionCache.getLoadedRegions()) {
                regionCache.evictIfUnoccupied(key, proposalRegionLoadRadius);
            }
        }, sweepInterval, sweepInterval);
        getServer().getScheduler().runTaskTimer(this, this::sendQueuedRawMaskTiles, 1L, 1L);
        getServer().getScheduler().runTaskTimer(this, this::sendQueuedProposalMasks, 1L, 1L);

        getLogger().info("MCwiz Labeler collaboration layer enabled");
    }

    @Override
    public void onDisable() {
        for (LabelSession session : sessions.values()) {
            if (session.isDirty()) {
                saveSessionDraft(session);
            }
        }
        rawMaskTileQueues.clear();
        proposalMaskQueues.clear();
        getServer().getMessenger().unregisterIncomingPluginChannel(this);
        getServer().getMessenger().unregisterOutgoingPluginChannel(this);
    }

    @Override
    public void onPluginMessageReceived(@NotNull String channel, @NotNull Player player, byte @NotNull [] message) {
        if (!CollaborationProtocol.CHANNEL.equals(channel)) return;
        if (!player.hasPermission("mcwizlabeler.use")) {
            sendError(player, "You do not have permission to use MCwiz Labeler collaboration.");
            return;
        }

        try {
            DataInputStream in = CollaborationProtocol.input(message);
            int type = in.readInt();
            handleMessage(player, in, type);
        } catch (Exception e) {
            getLogger().warning("Bad MCwiz collaboration packet from " + player.getName() + ": " + e.getMessage());
            sendError(player, e.getMessage());
        }
    }

    @Override
    public boolean onCommand(@NotNull CommandSender sender, @NotNull Command command, @NotNull String label, String @NotNull [] args) {
        if (args.length == 0 || args[0].equalsIgnoreCase("sessions")) {
            sender.sendMessage(ChatColor.AQUA + "MCwiz sessions:");
            if (sessions.isEmpty()) {
                sender.sendMessage(ChatColor.GRAY + "  none");
            }
            for (LabelSession session : sessions.values()) {
                MaskState mask = session.mask();
                String maskText = mask == null
                        ? "no mask"
                        : mask.width() + "x" + mask.height() + "x" + mask.length() + ", included " + mask.includedCount();
                sender.sendMessage(ChatColor.GRAY + "  " + session.id()
                        + " rev " + session.revision()
                        + " players " + session.participants().size()
                        + " (" + maskText + ")");
            }
            return true;
        }

        if (args[0].equalsIgnoreCase("leave") && sender instanceof Player player) {
            leaveSession(player);
            player.sendMessage(ChatColor.YELLOW + "Left MCwiz label session");
            return true;
        }

        if (args[0].equalsIgnoreCase("export") && sender instanceof Player player) {
            String sessionId = playerSessions.get(player.getUniqueId());
            if (sessionId == null) {
                player.sendMessage(ChatColor.RED + "You are not in a label session");
                return true;
            }
            LabelSession session = requireSession(sessionId);
            String category = args.length >= 2 ? args[1] : session.category();
            String description = args.length >= 3 ? joinArgs(args, 2) : null;
            exportSession(player, session, category, description);
            return true;
        }

        if (args[0].equalsIgnoreCase("export-all")) {
            WorldTarget target = resolveWorld(sender, args.length >= 2 ? args[1] : null);
            if (target == null) return true;
            int exported = exportAllDrafts(sender, target.world());
            sender.sendMessage(ChatColor.GREEN + "Exported " + exported + " MCwiz draft labels for " + target.world().getName());
            return true;
        }

        if (args[0].equalsIgnoreCase("diff-import")) {
            if (args.length < 2) {
                sender.sendMessage(ChatColor.RED + "Usage: /mcwizlabel diff-import <proposal-file-or-dir> [world]");
                return true;
            }
            WorldTarget target = resolveWorld(sender, args.length >= 3 ? args[2] : null);
            if (target == null) return true;
            Path importPath = resolveImportPath(args[1]);
            sender.sendMessage(ChatColor.YELLOW + "Starting async diff-import for " + target.world().getName() + "...");
            getServer().getScheduler().runTaskAsynchronously(this, () -> {
                int imported = importDiffProposals(sender, target.world(), importPath);
                getServer().getScheduler().runTask(this, () -> {
                    sendLabelIndexToCollabPlayers(target.world());
                    sender.sendMessage(ChatColor.GREEN + "Imported " + imported + " MCwiz diff proposals for " + target.world().getName());
                });
            });
            return true;
        }

        if (args[0].equalsIgnoreCase("review-export")) {
            WorldTarget target = resolveWorld(sender, args.length >= 2 ? args[1] : null);
            if (target == null) return true;
            int exported = exportReviewManifest(sender, target.world());
            sender.sendMessage(ChatColor.GREEN + "Wrote " + exported + " reviewed diff records for " + target.world().getName());
            return true;
        }

        if (args[0].equalsIgnoreCase("raw-mask-status")) {
            if (rawMaskCache == null || !rawMaskCache.available()) {
                sender.sendMessage(ChatColor.YELLOW + "Raw mask cache unavailable");
            } else {
                sender.sendMessage(ChatColor.AQUA + "Raw mask cache " + rawMaskCache.cacheVersion()
                        + " mode=" + rawMaskCache.mode()
                        + " y=" + rawMaskCache.yMin() + ".." + (rawMaskCache.yMin() + rawMaskCache.yCount() - 1)
                        + " cachedTiles=" + rawMaskCache.cachedTileCount()
                        + " dir=" + rawMaskCache.cacheDir());
            }
            return true;
        }

        return false;
    }

    private void handleMessage(Player player, DataInputStream in, int type) throws IOException {
        switch (type) {
            case CollaborationProtocol.C2S_JOIN -> {
                String sessionId = normalizeSession(CollaborationProtocol.readString(in));
                LabelSession session = getOrLoadSessionForJoin(sessionId, player.getWorld());
                if (!session.hasWorld(player.getWorld())) {
                    sendError(player, "Session belongs to another world");
                    return;
                }
                leaveSession(player);
                session.join(player);
                playerSessions.put(player.getUniqueId(), sessionId);
                sendStatus(player, session, "Joined session " + sessionId);
                sendToPlayer(player, CollaborationProtocol.maskSummary(session));
                sendSnapshotToPlayer(player, session);
                sendLabelIndex(player);
            }
            case CollaborationProtocol.C2S_LEAVE -> leaveSession(player);
            case CollaborationProtocol.C2S_BEGIN_MASK -> {
                LabelSession session = currentSession(player);
                int x = in.readInt(), y = in.readInt(), z = in.readInt();
                int width = in.readInt(), height = in.readInt(), length = in.readInt();
                boolean filled = in.readBoolean();
                if (session.hasMask()) {
                    sendError(player, "Session already has a server mask. Join synced the current mask; use a new session name for a new label.");
                    sendSnapshotToPlayer(player, session);
                    return;
                }
                session.beginMask(player.getWorld(), x, y, z, width, height, length, filled);
                saveSessionDraft(session);
                broadcast(session, "Began mask " + width + "x" + height + "x" + length + " (" + (filled ? "filled" : "empty") + ")");
            }
            case CollaborationProtocol.C2S_SET_BOX -> {
                LabelSession session = currentSession(player);
                boolean included = in.readBoolean();
                int[] box = readBox(in);
                int changed = session.requireMaskAndSetBox(box[0], box[1], box[2], box[3], box[4], box[5], included);
                if (changed > 0) saveSessionDraft(session);
                broadcast(session, player.getName() + (included ? " included " : " excluded ") + changed + " blocks");
            }
            case CollaborationProtocol.C2S_SET_BLOCK_TYPE -> {
                LabelSession session = currentSession(player);
                boolean included = in.readBoolean();
                String blockKey = CollaborationProtocol.readString(in);
                int[] box = readBox(in);
                int changed = session.requireMaskAndSetBlockType(player.getWorld(), normalizeBlockKey(blockKey), box[0], box[1], box[2], box[3], box[4], box[5], included);
                if (changed > 0) saveSessionDraft(session);
                broadcast(session, player.getName() + (included ? " included " : " excluded ") + changed + " " + normalizeBlockKey(blockKey) + " blocks");
            }
            case CollaborationProtocol.C2S_EXPAND -> {
                LabelSession session = currentSession(player);
                int[] box = readBox(in);
                int added = session.requireMaskAndExpandTo(box[0], box[1], box[2], box[3], box[4], box[5]);
                if (added > 0) saveSessionDraft(session);
                broadcast(session, player.getName() + " expanded the mask by " + added + " cells");
            }
            case CollaborationProtocol.C2S_UNMASK_FACE -> {
                LabelSession session = currentSession(player);
                int[] box = readBox(in);
                int removed = session.requireMaskAndUnmaskFace(box[0], box[1], box[2], box[3], box[4], box[5]);
                if (removed > 0) saveSessionDraft(session);
                broadcast(session, player.getName() + " unmasked a face and removed " + removed + " included blocks");
            }
            case CollaborationProtocol.C2S_INCLUDE_ONE -> {
                LabelSession session = currentSession(player);
                int x = in.readInt(), y = in.readInt(), z = in.readInt();
                int changed = session.requireMaskAndIncludeBlockExpanding(x, y, z);
                if (changed > 0) saveSessionDraft(session);
                broadcast(session, player.getName() + " included block " + x + "," + y + "," + z + " (" + changed + ")");
            }
            case CollaborationProtocol.C2S_EXPORT -> {
                LabelSession session = currentSession(player);
                String category = CollaborationProtocol.readString(in);
                String description = CollaborationProtocol.readString(in);
                exportSession(player, session, category, description.isEmpty() ? null : description);
            }
            case CollaborationProtocol.C2S_SET_METADATA -> {
                LabelSession session = currentSession(player);
                String category = CollaborationProtocol.readString(in);
                String description = CollaborationProtocol.readString(in);
                session.setMetadata(category, description);
                saveSessionDraft(session);
                broadcast(session, player.getName() + " set label category to " + session.category());
                sendLabelIndexToCollabPlayers(player.getWorld());
            }
            case CollaborationProtocol.C2S_REQUEST_LABEL_INDEX -> sendLabelIndex(player);
            case CollaborationProtocol.C2S_SET_REVIEW -> {
                LabelSession session = currentSession(player);
                String status = normalizeReviewStatus(CollaborationProtocol.readString(in));
                String category = CollaborationProtocol.readString(in);
                String tags = CollaborationProtocol.readString(in);
                String note = CollaborationProtocol.readString(in);
                session.setReview(status, category, tags, player.getName(), Instant.now().toString(), note);
                saveSessionDraft(session);
                broadcast(session, player.getName() + " marked review " + session.reviewStatus()
                        + (session.category().isBlank() ? "" : " as " + session.category()));
                sendLabelIndexToCollabPlayers(player.getWorld());
            }
            case CollaborationProtocol.C2S_SELECTION -> {
                LabelSession session = currentSession(player);
                int[] box = readBox(in);
                byte[] packet = CollaborationProtocol.selection(session.id(), player.getName(), box[0], box[1], box[2], box[3], box[4], box[5]);
                sendToParticipants(session, packet, player.getUniqueId());
            }
            case CollaborationProtocol.C2S_RAW_MASK_CONFIG_REQUEST -> sendRawMaskConfig(player);
            case CollaborationProtocol.C2S_RAW_MASK_TILE_REQUEST -> handleRawMaskTileRequest(player, in);
            case CollaborationProtocol.C2S_PROPOSAL_MASK_REQUEST -> handleProposalMaskRequest(player, in);
            default -> sendError(player, "Unknown MCwiz packet type " + type);
        }
    }

    private void sendRawMaskConfig(Player player) {
        boolean available = rawMaskCache != null && rawMaskCache.available();
        sendToPlayer(player, CollaborationProtocol.rawMaskConfig(
                available,
                available ? rawMaskCache.cacheVersion() : "",
                available ? rawMaskCache.mode() : "",
                available ? rawMaskCache.yMin() : 0,
                available ? rawMaskCache.yCount() : 0,
                rawMaskDefaultRadiusChunks,
                rawMaskMaxRadiusChunks));
    }

    private void handleRawMaskTileRequest(Player player, DataInputStream in) throws IOException {
        String cacheVersion = CollaborationProtocol.readString(in);
        String mode = CollaborationProtocol.readString(in);
        int count = in.readInt();
        int maxTiles = Math.min(512, square(2 * rawMaskMaxRadiusChunks + 1));
        if (count < 0 || count > maxTiles) {
            throw new IllegalArgumentException("Invalid raw mask tile request count: " + count);
        }

        int playerChunkX = Math.floorDiv(player.getLocation().getBlockX(), 16);
        int playerChunkZ = Math.floorDiv(player.getLocation().getBlockZ(), 16);
        List<ChunkRequest> requests = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            int chunkX = in.readInt();
            int chunkZ = in.readInt();
            if (Math.abs(chunkX - playerChunkX) <= rawMaskMaxRadiusChunks
                    && Math.abs(chunkZ - playerChunkZ) <= rawMaskMaxRadiusChunks) {
                requests.add(new ChunkRequest(chunkX, chunkZ));
            }
        }

        if (rawMaskCache == null || !rawMaskCache.available()
                || !rawMaskCache.cacheVersion().equals(cacheVersion)
                || !rawMaskCache.mode().equals(mode)) {
            sendRawMaskConfig(player);
            return;
        }

        UUID playerId = player.getUniqueId();
        getServer().getScheduler().runTaskAsynchronously(this, () -> {
            List<RawMaskTile> loaded = new ArrayList<>(requests.size());
            for (ChunkRequest request : requests) {
                try {
                    loaded.add(rawMaskCache.loadTile(request.chunkX(), request.chunkZ()));
                } catch (IOException e) {
                    getLogger().warning("Could not read raw mask tile "
                            + request.chunkX() + "," + request.chunkZ() + ": " + e.getMessage());
                    loaded.add(RawMaskTile.missing(
                            rawMaskCache.cacheVersion(),
                            rawMaskCache.mode(),
                            request.chunkX(),
                            request.chunkZ(),
                            rawMaskCache.yMin(),
                            rawMaskCache.yCount()));
                }
            }
            getServer().getScheduler().runTask(this, () -> {
                Player target = Bukkit.getPlayer(playerId);
                if (target == null || !target.isOnline()) {
                    return;
                }
                Deque<RawMaskTile> queue = rawMaskTileQueues.computeIfAbsent(playerId, ignored -> new ArrayDeque<>());
                queue.addAll(loaded);
                while (queue.size() > MAX_RAW_MASK_QUEUED_TILES_PER_PLAYER) {
                    queue.removeFirst();
                }
            });
        });
    }

    private void sendQueuedRawMaskTiles() {
        var iterator = rawMaskTileQueues.entrySet().iterator();
        while (iterator.hasNext()) {
            Map.Entry<UUID, Deque<RawMaskTile>> entry = iterator.next();
            Player player = Bukkit.getPlayer(entry.getKey());
            if (player == null || !player.isOnline()
                    || !player.getListeningPluginChannels().contains(CollaborationProtocol.CHANNEL)) {
                iterator.remove();
                continue;
            }

            Deque<RawMaskTile> queue = entry.getValue();
            int sent = 0;
            int processed = 0;
            int maxProcessed = Math.max(rawMaskMaxTileResponsesPerTick, 256);
            int playerChunkX = Math.floorDiv(player.getLocation().getBlockX(), 16);
            int playerChunkZ = Math.floorDiv(player.getLocation().getBlockZ(), 16);
            while (sent < rawMaskMaxTileResponsesPerTick && processed < maxProcessed && !queue.isEmpty()) {
                RawMaskTile tile = queue.removeFirst();
                processed++;
                if (!isRawMaskTileNearPlayer(tile, playerChunkX, playerChunkZ)) {
                    continue;
                }
                sendToPlayer(player, CollaborationProtocol.rawMaskTile(tile));
                sent++;
            }
            if (queue.isEmpty()) {
                iterator.remove();
            }
        }
    }

    private boolean isRawMaskTileNearPlayer(RawMaskTile tile, int playerChunkX, int playerChunkZ) {
        return Math.abs((long) tile.chunkX() - playerChunkX) <= rawMaskMaxRadiusChunks
                && Math.abs((long) tile.chunkZ() - playerChunkZ) <= rawMaskMaxRadiusChunks;
    }

    private void handleProposalMaskRequest(Player player, DataInputStream in) throws IOException {
        int count = in.readInt();
        if (count < 0 || count > 128) {
            throw new IllegalArgumentException("Invalid proposal mask request count: " + count);
        }

        List<ProposalMaskRequest> requests = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            String id = normalizeSession(CollaborationProtocol.readString(in));
            long revision = in.readLong();
            if (isProposalMaskRequestNearPlayer(player, id)) {
                requests.add(new ProposalMaskRequest(id, revision));
            }
        }
        if (requests.isEmpty()) return;

        UUID playerId = player.getUniqueId();
        World world = player.getWorld();
        getServer().getScheduler().runTaskAsynchronously(this, () -> {
            List<ProposalMaskResponse> loaded = new ArrayList<>(requests.size());
            for (ProposalMaskRequest request : requests) {
                try {
                    loaded.add(loadProposalMaskResponse(request.id(), request.revision(), world));
                } catch (Exception e) {
                    getLogger().warning("Could not read proposal mask " + request.id() + ": " + e.getMessage());
                    loaded.add(ProposalMaskResponse.missing(request.id(), request.revision()));
                }
            }
            getServer().getScheduler().runTask(this, () -> {
                Player target = Bukkit.getPlayer(playerId);
                if (target == null || !target.isOnline()) {
                    return;
                }
                Deque<ProposalMaskResponse> queue = proposalMaskQueues.computeIfAbsent(playerId, ignored -> new ArrayDeque<>());
                queue.addAll(loaded);
                while (queue.size() > MAX_PROPOSAL_MASK_QUEUED_PER_PLAYER) {
                    queue.removeFirst();
                }
            });
        });
    }

    private ProposalMaskResponse loadProposalMaskResponse(String id, long expectedRevision, World world) {
        LabelSession session = sessions.get(id);
        if (session != null && session.hasMask()) {
            ProposalMaskCacheKey key = new ProposalMaskCacheKey(id, session.revision());
            ProposalMaskResponse cached = proposalMaskCache.get(key);
            if (cached != null) return cached;
            ProposalMaskResponse response = responseFromSession(session);
            if (response.present()) {
                proposalMaskCache.put(key, response);
            }
            return response;
        }

        ProposalRegionCache.ProposalRecord summary = regionCache.summary(id);
        if (summary == null) {
            return ProposalMaskResponse.missing(id, expectedRevision);
        }
        if (expectedRevision != 0L && expectedRevision != summary.revision()) {
            return ProposalMaskResponse.missing(id, expectedRevision);
        }
        ProposalMaskCacheKey key = new ProposalMaskCacheKey(id, summary.revision());
        ProposalMaskResponse cached = proposalMaskCache.get(key);
        if (cached != null) return cached;
        ProposalMaskResponse response = regionCache.loadMaskResponse(id, expectedRevision, world, proposalMaskMaxUncompressedBytes);
        if (response.present()) {
            proposalMaskCache.put(key, response);
        }
        return response;
    }

    private ProposalMaskResponse responseFromSession(LabelSession session) {
        if (!session.hasMask() || isRejectedReview(session.reviewStatus())) {
            return ProposalMaskResponse.missing(session.id(), session.revision());
        }
        MaskState mask = session.mask();
        byte[] bytes = mask.maskBytes();
        if (bytes.length > proposalMaskMaxUncompressedBytes) {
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
                compressZlib(bytes));
    }

    private boolean isProposalMaskRequestNearPlayer(Player player, String id) {
        MaskState mask = null;
        LabelSession session = sessions.get(id);
        if (session != null && session.hasWorld(player.getWorld()) && session.hasMask()) {
            mask = session.mask();
        }
        int cx;
        int cz;
        if (mask != null) {
            cx = mask.originX() + mask.width() / 2;
            cz = mask.originZ() + mask.length() / 2;
        } else {
            ProposalRegionCache.ProposalRecord proposal = regionCache.summary(id);
            if (proposal == null || !proposal.hasWorld(player.getWorld())) return false;
            cx = proposal.originX() + proposal.width() / 2;
            cz = proposal.originZ() + proposal.length() / 2;
        }
        long dx = (long) player.getLocation().getBlockX() - cx;
        long dz = (long) player.getLocation().getBlockZ() - cz;
        return dx * dx + dz * dz <= 640L * 640L;
    }

    private void sendQueuedProposalMasks() {
        var iterator = proposalMaskQueues.entrySet().iterator();
        while (iterator.hasNext()) {
            Map.Entry<UUID, Deque<ProposalMaskResponse>> entry = iterator.next();
            Player player = Bukkit.getPlayer(entry.getKey());
            if (player == null || !player.isOnline()
                    || !player.getListeningPluginChannels().contains(CollaborationProtocol.CHANNEL)) {
                iterator.remove();
                continue;
            }

            Deque<ProposalMaskResponse> queue = entry.getValue();
            int sent = 0;
            while (sent < proposalMaskMaxResponsesPerTick && !queue.isEmpty()) {
                ProposalMaskResponse response = queue.removeFirst();
                sendProposalMaskResponse(player, response);
                sent++;
            }
            if (queue.isEmpty()) {
                iterator.remove();
            }
        }
    }

    private void sendProposalMaskResponse(Player player, ProposalMaskResponse response) {
        byte[] bytes = response.compressedBytes();
        int chunkCount = response.present()
                ? (bytes.length + SNAPSHOT_CHUNK_BYTES - 1) / SNAPSHOT_CHUNK_BYTES
                : 0;
        sendToPlayer(player, CollaborationProtocol.proposalMaskBegin(response, bytes.length, chunkCount));
        for (int index = 0; index < chunkCount; index++) {
            int offset = index * SNAPSHOT_CHUNK_BYTES;
            int length = Math.min(SNAPSHOT_CHUNK_BYTES, bytes.length - offset);
            sendToPlayer(player, CollaborationProtocol.proposalMaskChunk(response.id(), response.revision(), index, offset, bytes, length));
        }
    }

    private void broadcast(LabelSession session, String message) {
        byte[] status = CollaborationProtocol.status(session.id(), session.revision(), message);
        byte[] summary = CollaborationProtocol.maskSummary(session);
        sendToParticipants(session, status, null);
        sendToParticipants(session, summary, null);
        sendSnapshotToParticipants(session);
        World world = findWorld(session.worldId());
        if (world != null) {
            sendLabelIndexToCollabPlayers(world);
        }
    }

    private void sendStatus(Player player, LabelSession session, String message) {
        sendToPlayer(player, CollaborationProtocol.status(session.id(), session.revision(), message));
    }

    private void sendError(Player player, String message) {
        sendToPlayer(player, CollaborationProtocol.error(message == null ? "Unknown error" : message));
    }

    private void sendToParticipants(LabelSession session, byte[] payload, UUID except) {
        for (UUID playerId : session.participants()) {
            if (except != null && except.equals(playerId)) continue;
            Player target = Bukkit.getPlayer(playerId);
            if (target != null && target.isOnline()) {
                sendToPlayer(target, payload);
            }
        }
    }

    private void sendToPlayer(Player player, byte[] payload) {
        player.sendPluginMessage(this, CollaborationProtocol.CHANNEL, payload);
    }

    private void sendSnapshotToParticipants(LabelSession session) {
        for (UUID playerId : session.participants()) {
            Player target = Bukkit.getPlayer(playerId);
            if (target != null && target.isOnline()) {
                sendSnapshotToPlayer(target, session);
            }
        }
    }

    private void sendSnapshotToPlayer(Player player, LabelSession session) {
        MaskState mask = session.mask();
        if (mask == null) {
            sendToPlayer(player, CollaborationProtocol.maskSnapshotBegin(session, 0, 0));
            return;
        }

        byte[] bytes = mask.maskBytes();
        int chunkCount = (bytes.length + SNAPSHOT_CHUNK_BYTES - 1) / SNAPSHOT_CHUNK_BYTES;
        sendToPlayer(player, CollaborationProtocol.maskSnapshotBegin(session, bytes.length, chunkCount));
        for (int index = 0; index < chunkCount; index++) {
            int offset = index * SNAPSHOT_CHUNK_BYTES;
            int length = Math.min(SNAPSHOT_CHUNK_BYTES, bytes.length - offset);
            sendToPlayer(player, CollaborationProtocol.maskSnapshotChunk(session.id(), session.revision(), index, offset, bytes, length));
        }
    }

    private void sendLabelIndex(Player player) {
        sendToPlayer(player, CollaborationProtocol.labelIndex(collectNearbyLabelSummaries(player)));
    }

    private void sendLabelIndexToCollabPlayers(World world) {
        for (Player player : Bukkit.getOnlinePlayers()) {
            if (player.getWorld().equals(world) && player.getListeningPluginChannels().contains(CollaborationProtocol.CHANNEL)) {
                sendToPlayer(player, CollaborationProtocol.labelIndex(collectNearbyLabelSummaries(player)));
            }
        }
    }

    private List<CollaborationProtocol.LabelSummary> collectNearbyLabelSummaries(Player player) {
        List<CollaborationProtocol.LabelSummary> summaries = new ArrayList<>();
        Set<String> ids = new HashSet<>();
        int px = player.getLocation().getBlockX();
        int pz = player.getLocation().getBlockZ();
        labelIndexPositions.put(player.getUniqueId(), new int[]{px, pz});
        for (LabelSession session : sessions.values()) {
            if (!session.hasWorld(player.getWorld()) || !session.hasMask()) continue;
            MaskState mask = session.mask();
            int cx = mask.originX() + mask.width() / 2;
            int cz = mask.originZ() + mask.length() / 2;
            int dx = px - cx;
            int dz = pz - cz;
            if (dx * dx + dz * dz > 512 * 512) continue;
            summaries.add(labelSummary(session));
            ids.add(session.id());
        }
        regionCache.addNearbySummaries(player, summaries, ids, 512L * 512L);
        return summaries;
    }

    /**
     * The label index only lists labels near the position it was built for, so a player who flies on inside
     * the same region needs a fresh one before the labels ahead show up.
     */
    private void refreshLabelIndexIfMoved(Player player, Location to) {
        int[] last = labelIndexPositions.get(player.getUniqueId());
        if (last == null) return;
        long dx = to.getBlockX() - last[0];
        long dz = to.getBlockZ() - last[1];
        if (dx * dx + dz * dz < (long) LABEL_INDEX_REFRESH_BLOCKS * LABEL_INDEX_REFRESH_BLOCKS) return;
        if (!player.getListeningPluginChannels().contains(CollaborationProtocol.CHANNEL)) return;
        sendLabelIndex(player);
    }

    private List<CollaborationProtocol.LabelSummary> collectLabelSummaries(World world) {
        Map<String, CollaborationProtocol.LabelSummary> summaries = new LinkedHashMap<>();
        for (LabelSession session : sessions.values()) {
            if (session.hasWorld(world) && session.hasMask()) {
                summaries.put(session.id(), labelSummary(session));
            }
        }
        return new ArrayList<>(summaries.values());
    }

    private CollaborationProtocol.LabelSummary labelSummary(LabelSession session) {
        MaskState mask = session.mask();
        return new CollaborationProtocol.LabelSummary(
                session.id(),
                session.category(),
                session.sourceType(),
                session.reviewStatus(),
                session.tags(),
                session.visualLayer(),
                session.revision(),
                mask != null,
                mask == null ? 0 : mask.originX(),
                mask == null ? 0 : mask.originY(),
                mask == null ? 0 : mask.originZ(),
                mask == null ? 0 : mask.width(),
                mask == null ? 0 : mask.height(),
                mask == null ? 0 : mask.length(),
                mask == null ? 0 : mask.includedCount());
    }

    private CollaborationProtocol.LabelSummary labelSummary(JsonObject root) {
        JsonObject origin = requireObject(root, "origin");
        JsonObject dimensions = requireObject(root, "dimensions");
        return new CollaborationProtocol.LabelSummary(
                requireString(root, "session"),
                optionalString(root, "category") == null ? "uncategorized" : optionalString(root, "category"),
                optionalString(root, "source_type") == null ? "manual" : optionalString(root, "source_type"),
                optionalString(root, "review_status") == null ? "accepted" : optionalString(root, "review_status"),
                tagsAsString(root),
                visualLayer(root),
                root.has("revision") ? root.get("revision").getAsLong() : 0L,
                true,
                requireInt(origin, "x"),
                requireInt(origin, "y"),
                requireInt(origin, "z"),
                requireInt(dimensions, "width"),
                requireInt(dimensions, "height"),
                requireInt(dimensions, "length"),
                root.has("included_blocks") ? root.get("included_blocks").getAsInt() : 0);
    }

    LabelSession loadSessionDraft(String sessionId) {
        Path path = draftPath(sessionId);
        if (!Files.exists(path)) {
            return new LabelSession(sessionId);
        }

        try {
            JsonObject root = JsonParser.parseString(Files.readString(path)).getAsJsonObject();
            String format = optionalString(root, "format");
            if (!DRAFT_FORMAT.equals(format)) {
                throw new IllegalArgumentException("Unsupported draft format: " + format);
            }

            JsonObject origin = requireObject(root, "origin");
            JsonObject dimensions = requireObject(root, "dimensions");
            byte[] maskBytes = Base64.getDecoder().decode(requireString(root, "mask_bits_base64"));
            MaskState mask = MaskState.fromBytes(
                    requireInt(origin, "x"),
                    requireInt(origin, "y"),
                    requireInt(origin, "z"),
                    requireInt(dimensions, "width"),
                    requireInt(dimensions, "height"),
                    requireInt(dimensions, "length"),
                    maskBytes);

            UUID worldId = null;
            String worldName = null;
            if (root.has("world") && root.get("world").isJsonObject()) {
                JsonObject world = root.getAsJsonObject("world");
                String worldIdText = optionalString(world, "uuid");
                if (worldIdText != null && !worldIdText.isBlank()) {
                    worldId = UUID.fromString(worldIdText);
                }
                worldName = optionalString(world, "name");
            }

            LabelSession session = new LabelSession(sessionId);
            session.restore(
                    worldId,
                    worldName,
                    root.has("revision") ? root.get("revision").getAsLong() : 0L,
                    mask,
                    optionalString(root, "category"),
                    optionalString(root, "description"),
                    optionalString(root, "source_type"),
                    optionalString(root, "source_proposal_id"),
                    optionalString(root, "parent_id"),
                    optionalString(root, "review_status"),
                    tagsAsString(root),
                    optionalString(root, "reviewer"),
                    optionalString(root, "reviewed_at"),
                    optionalString(root, "review_note"),
                    visualLayer(root));
            getLogger().info("Loaded MCwiz label session draft " + sessionId + " with " + mask.includedCount() + " blocks");
            return session;
        } catch (Exception e) {
            getLogger().warning("Could not load MCwiz label session draft " + sessionId + " from " + path + ": " + e.getMessage());
            return new LabelSession(sessionId);
        }
    }

    void saveSessionDraft(LabelSession session) {
        MaskState mask = session.mask();
        if (mask == null) return;

        try {
            Path path = draftPath(session.id());
            Files.createDirectories(path.getParent());

            JsonObject root = new JsonObject();
            root.addProperty("format", DRAFT_FORMAT);
            root.addProperty("session", session.id());
            root.addProperty("category", session.category());
            root.addProperty("primary_category", session.category());
            root.addProperty("source_type", session.sourceType());
            root.addProperty("visual_layer", session.visualLayer());
            if (!session.sourceProposalId().isEmpty()) {
                root.addProperty("source_proposal_id", session.sourceProposalId());
            }
            if (!session.parentId().isEmpty()) {
                root.addProperty("parent_id", session.parentId());
            }
            root.addProperty("review_status", session.reviewStatus());
            addTags(root, session.tags());
            if (!session.reviewer().isEmpty()) {
                root.addProperty("reviewer", session.reviewer());
            }
            if (!session.reviewedAt().isEmpty()) {
                root.addProperty("reviewed_at", session.reviewedAt());
            }
            if (!session.reviewNote().isEmpty()) {
                root.addProperty("review_note", session.reviewNote());
            }
            if (!session.description().isEmpty()) {
                root.addProperty("description", session.description());
            }
            root.addProperty("revision", session.revision());
            root.addProperty("updated_at", Instant.now().toString());

            JsonObject world = new JsonObject();
            if (session.worldId() != null) {
                world.addProperty("uuid", session.worldId().toString());
            }
            if (session.worldName() != null) {
                world.addProperty("name", session.worldName());
            }
            root.add("world", world);

            JsonObject origin = new JsonObject();
            origin.addProperty("x", mask.originX());
            origin.addProperty("y", mask.originY());
            origin.addProperty("z", mask.originZ());
            root.add("origin", origin);

            JsonObject dimensions = new JsonObject();
            dimensions.addProperty("width", mask.width());
            dimensions.addProperty("height", mask.height());
            dimensions.addProperty("length", mask.length());
            root.add("dimensions", dimensions);

            root.addProperty("included_blocks", mask.includedCount());
            root.addProperty("mask_bit_order", "(y * length + z) * width + x");
            root.addProperty("mask_bits_base64", Base64.getEncoder().encodeToString(mask.maskBytes()));
            root.add("column_mask", JsonParser.parseString(mask.columnMaskJson()).getAsJsonObject());

            writeAtomically(path, GSON.toJson(root) + "\n");
        } catch (Exception e) {
            getLogger().warning("Could not save MCwiz label session draft " + session.id() + ": " + e.getMessage());
        }
    }

    private void writeAtomically(Path path, String content) throws IOException {
        Path temp = path.resolveSibling(path.getFileName().toString() + ".tmp");
        Files.writeString(temp, content);
        try {
            Files.move(temp, path, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException e) {
            Files.move(temp, path, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    Path draftPath(String sessionId) {
        return sessionsDirectory()
                .resolve(draftFileName(sessionId))
                .toAbsolutePath()
                .normalize();
    }

    private Path sessionsDirectory() {
        return getDataFolder().toPath().resolve("sessions");
    }

    private boolean draftBelongsToWorld(JsonObject root, World world) {
        if (!root.has("world") || !root.get("world").isJsonObject()) {
            return true;
        }
        JsonObject worldObj = root.getAsJsonObject("world");
        String uuid = optionalString(worldObj, "uuid");
        if (uuid != null && !uuid.isBlank()) {
            return world.getUID().toString().equals(uuid);
        }
        String name = optionalString(worldObj, "name");
        return name == null || name.isBlank() || world.getName().equals(name);
    }

    private static String draftFileName(String sessionId) {
        String trimmed = sessionId == null ? "" : sessionId.trim();
        StringBuilder safe = new StringBuilder();
        for (int i = 0; i < trimmed.length(); i++) {
            char c = trimmed.charAt(i);
            if ((c >= 'a' && c <= 'z')
                    || (c >= 'A' && c <= 'Z')
                    || (c >= '0' && c <= '9')
                    || c == '_' || c == '-' || c == '.') {
                safe.append(c);
            } else {
                safe.append('_');
            }
        }

        String core = safe.length() == 0 ? "default" : safe.toString();
        if (core.length() > 64) {
            core = core.substring(0, 64) + "-" + Integer.toUnsignedString(trimmed.hashCode(), 36);
        }
        return "session-" + core + ".json";
    }

    private LabelSession currentSession(Player player) {
        String sessionId = playerSessions.get(player.getUniqueId());
        if (sessionId == null) {
            throw new IllegalStateException("Join a session first");
        }
        return requireSession(sessionId);
    }

    private LabelSession getOrLoadSessionForJoin(String sessionId, World world) {
        LabelSession session = sessions.get(sessionId);
        if (session != null) {
            return session;
        }
        Path draft = draftPath(sessionId);
        if (Files.exists(draft) && (!regionCache.hasProposal(sessionId) || regionCache.shouldUseDraftForProposal(sessionId))) {
            session = loadSessionDraft(sessionId);
            sessions.put(sessionId, session);
            return session;
        }
        if (regionCache.hasProposal(sessionId)) {
            session = regionCache.loadProposalSession(sessionId, world);
            if (session != null) {
                sessions.put(sessionId, session);
                return session;
            }
        }
        session = loadSessionDraft(sessionId);
        sessions.put(sessionId, session);
        return session;
    }

    private LabelSession requireSession(String sessionId) {
        LabelSession session = sessions.get(sessionId);
        if (session == null) {
            throw new IllegalStateException("Unknown session " + sessionId);
        }
        return session;
    }

    private World findWorld(UUID worldId) {
        if (worldId == null) return null;
        for (World world : Bukkit.getWorlds()) {
            if (world.getUID().equals(worldId)) return world;
        }
        return null;
    }

    private WorldTarget resolveWorld(CommandSender sender, String worldName) {
        if (worldName != null && !worldName.isBlank()) {
            World world = Bukkit.getWorld(worldName);
            if (world == null) {
                sender.sendMessage(ChatColor.RED + "Unknown world: " + worldName);
                return null;
            }
            return new WorldTarget(world);
        }
        if (sender instanceof Player player) {
            return new WorldTarget(player.getWorld());
        }
        sender.sendMessage(ChatColor.RED + "Console usage: /mcwizlabel export-all <world>");
        return null;
    }

    private void leaveSession(Player player) {
        String previous = playerSessions.remove(player.getUniqueId());
        if (previous == null) return;
        LabelSession session = sessions.get(previous);
        if (session == null) return;
        session.leave(player);
        if (session.isEmpty()) {
            sessions.remove(previous);
        } else {
            broadcast(session, player.getName() + " left session " + previous);
        }
    }

    private void exportSession(Player player, LabelSession session, String category, String description) {
        MaskState mask = session.mask();
        if (mask == null) {
            sendError(player, "Session has no mask to export");
            return;
        }
        try {
            ExportResult export = exportSessionFiles(player.getWorld(), session, category, description);
            broadcast(session, player.getName() + " exported server label " + category + "/" + export.litematicFileName()
                    + " (" + export.result().totalNonAirBlocks() + " blocks)");
        } catch (IOException e) {
            getLogger().warning("Failed to export MCwiz session " + session.id() + ": " + e.getMessage());
            sendError(player, "Export failed: " + e.getMessage());
        }
    }

    private int exportAllDrafts(CommandSender sender, World world) {
        Map<String, LabelSession> all;
        try {
            all = collectAllSessionsForWorld(world);
        } catch (IOException e) {
            sender.sendMessage(ChatColor.RED + "Could not list MCwiz drafts: " + e.getMessage());
            return 0;
        }

        int exported = 0;
        for (LabelSession session : all.values()) {
            if (!session.hasMask() || !session.hasWorld(world)) continue;
            if ("diff_proposal".equals(session.sourceType()) && !"accepted".equals(session.reviewStatus())) {
                continue;
            }
            String category = session.category() == null || session.category().isBlank()
                    ? "uncategorized"
                    : session.category();
            String description = session.description().isBlank() ? null : session.description();
            try {
                exportSessionFiles(world, session, category, description);
                exported++;
            } catch (IOException e) {
                sender.sendMessage(ChatColor.RED + "Failed to export " + session.id() + ": " + e.getMessage());
            }
        }
        return exported;
    }

    private int importDiffProposals(CommandSender sender, World world, Path input) {
        if (!Files.exists(input)) {
            sender.sendMessage(ChatColor.RED + "Diff proposal path does not exist: " + input);
            return 0;
        }

        int imported = 0;
        List<Path> jsonlFiles = new ArrayList<>();
        List<Path> jsonFiles = new ArrayList<>();

        try {
            collectProposalFiles(input, jsonFiles, jsonlFiles);
        } catch (IOException e) {
            sender.sendMessage(ChatColor.RED + "Could not list diff proposals: " + e.getMessage());
            return 0;
        }

        for (Path file : jsonFiles) {
            try {
                if (importDiffProposal(world, file)) {
                    imported++;
                }
            } catch (Exception e) {
                sender.sendMessage(ChatColor.RED + "Skipped " + file.getFileName() + ": " + e.getMessage());
            }
        }

        for (Path file : jsonlFiles) {
            try {
                imported += importDiffProposalsFromJsonl(world, file, sender);
                sender.sendMessage(ChatColor.GRAY + "  " + file.getFileName() + " done (" + imported + " total)");
            } catch (Exception e) {
                sender.sendMessage(ChatColor.RED + "Skipped " + file.getFileName() + ": " + e.getMessage());
            }
        }

        return imported;
    }

    private int importDiffProposalsFromJsonl(World world, Path file, CommandSender sender) throws IOException {
        int imported = 0;
        for (String line : Files.readAllLines(file)) {
            line = line.trim();
            if (line.isEmpty()) continue;
            try {
                JsonElement parsed = JsonParser.parseString(line);
                if (!parsed.isJsonObject()) continue;
                if (importDiffProposalFromJson(world, parsed.getAsJsonObject())) {
                    imported++;
                }
            } catch (Exception e) {
                // skip corrupt lines
            }
        }
        return imported;
    }

    private boolean importDiffProposal(World world, Path file) throws IOException {
        JsonElement parsed = JsonParser.parseString(Files.readString(file));
        if (!parsed.isJsonObject()) {
            return false;
        }
        return importDiffProposalFromJson(world, parsed.getAsJsonObject());
    }

    private boolean importDiffProposalFromJson(World world, JsonObject root) {
        if (!DIFF_PROPOSAL_FORMAT.equals(optionalString(root, "format"))) {
            return false;
        }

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
        String sessionId = normalizeSession(proposalId);
        LabelSession session = sessions.computeIfAbsent(sessionId, this::loadSessionDraft);
        long revision = root.has("revision") ? root.get("revision").getAsLong() : Math.max(1L, session.revision() + 1L);
        String category = optionalString(root, "primary_category");
        if (category == null || category.isBlank()) {
            category = optionalString(root, "category");
        }
        if (category == null || category.isBlank()) {
            category = "unknown_modified";
        }
        String status = optionalString(root, "review_status");
        session.restore(
                world.getUID(),
                world.getName(),
                revision,
                mask,
                category,
                optionalString(root, "description"),
                "diff_proposal",
                proposalId,
                optionalString(root, "parent_id"),
                normalizeReviewStatus(status == null ? "pending" : status),
                tagsAsString(root),
                optionalString(root, "reviewer"),
                optionalString(root, "reviewed_at"),
                optionalString(root, "review_note"),
                visualLayer(root));
        saveSessionDraft(session);
        return true;
    }

    private void collectProposalFiles(Path input, List<Path> jsonFiles, List<Path> jsonlFiles) throws IOException {
        if (Files.isRegularFile(input)) {
            String name = input.getFileName().toString();
            if (name.endsWith(".jsonl")) {
                jsonlFiles.add(input);
            } else {
                List<Path> manifest = new ArrayList<>();
                collectManifestProposalFiles(input, manifest);
                if (manifest.isEmpty()) {
                    jsonFiles.add(input);
                } else {
                    jsonFiles.addAll(manifest);
                }
            }
            return;
        }
        try (var paths = Files.walk(input)) {
            paths.filter(Files::isRegularFile)
                    .sorted()
                    .forEach(path -> {
                        String fname = path.getFileName().toString();
                        if (fname.endsWith(".jsonl")) {
                            jsonlFiles.add(path);
                        } else if (fname.endsWith(".json")) {
                            jsonFiles.add(path);
                        }
                    });
        }
    }

    private List<Path> proposalInputFiles(Path input) throws IOException {
        List<Path> files = new ArrayList<>();
        if (Files.isRegularFile(input)) {
            collectManifestProposalFiles(input, files);
            if (files.isEmpty()) {
                files.add(input);
            }
            return files;
        }
        try (var paths = Files.walk(input)) {
            paths.filter(path -> Files.isRegularFile(path) && path.getFileName().toString().endsWith(".json"))
                    .sorted()
                    .forEach(files::add);
        }
        return files;
    }

    private void collectManifestProposalFiles(Path manifestFile, List<Path> files) {
        try {
            JsonElement parsed = JsonParser.parseString(Files.readString(manifestFile));
            if (parsed.isJsonArray()) {
                collectManifestProposalFiles(manifestFile.getParent(), parsed.getAsJsonArray(), files);
            } else if (parsed.isJsonObject()) {
                JsonObject root = parsed.getAsJsonObject();
                if (root.has("proposals") && root.get("proposals").isJsonArray()) {
                    collectManifestProposalFiles(manifestFile.getParent(), root.getAsJsonArray("proposals"), files);
                }
            }
        } catch (Exception ignored) {
            // If this is not a manifest, the caller will try importing it as a proposal.
        }
    }

    private void collectManifestProposalFiles(Path baseDir, JsonArray entries, List<Path> files) {
        for (JsonElement entry : entries) {
            if (!entry.isJsonObject()) continue;
            String file = optionalString(entry.getAsJsonObject(), "file");
            if (file == null || file.isBlank()) continue;
            Path path = Path.of(file);
            if (!path.isAbsolute() && baseDir != null) {
                path = baseDir.resolve(path);
            }
            files.add(path.toAbsolutePath().normalize());
        }
    }

    private int exportReviewManifest(CommandSender sender, World world) {
        Map<String, LabelSession> all;
        try {
            all = collectAllSessionsForWorld(world);
        } catch (IOException e) {
            sender.sendMessage(ChatColor.RED + "Could not list MCwiz drafts: " + e.getMessage());
            return 0;
        }

        StringBuilder lines = new StringBuilder();
        int exported = 0;
        for (LabelSession session : all.values()) {
            if (!session.hasMask() || !session.hasWorld(world)) continue;
            if (!"diff_proposal".equals(session.sourceType())) continue;
            if (!isFinalReviewStatus(session.reviewStatus())) continue;
            lines.append(reviewRecordJson(session)).append('\n');
            exported++;
        }

        try {
            Path output = getDataFolder().toPath()
                    .resolve("reviewed_diffs")
                    .resolve(safeFileName(world.getName()) + ".jsonl");
            Files.createDirectories(output.getParent());
            writeAtomically(output, lines.toString());
            sender.sendMessage(ChatColor.GRAY + "Review manifest: " + output);
        } catch (IOException e) {
            sender.sendMessage(ChatColor.RED + "Could not write review manifest: " + e.getMessage());
            return 0;
        }
        return exported;
    }

    private String reviewRecordJson(LabelSession session) {
        MaskState mask = session.mask();
        JsonObject root = new JsonObject();
        root.addProperty("format", "mcwiz_reviewed_diff_v1");
        root.addProperty("id", session.sourceProposalId().isEmpty() ? session.id() : session.sourceProposalId());
        root.addProperty("session", session.id());
        root.addProperty("category", session.category());
        root.addProperty("primary_category", session.category());
        root.addProperty("source_type", session.sourceType());
        if (!session.sourceProposalId().isEmpty()) {
            root.addProperty("source_proposal_id", session.sourceProposalId());
        }
        if (!session.parentId().isEmpty()) {
            root.addProperty("parent_id", session.parentId());
        }
        root.addProperty("review_status", session.reviewStatus());
        addTags(root, session.tags());
        if (!session.reviewer().isEmpty()) {
            root.addProperty("reviewer", session.reviewer());
        }
        if (!session.reviewedAt().isEmpty()) {
            root.addProperty("reviewed_at", session.reviewedAt());
        }
        if (!session.reviewNote().isEmpty()) {
            root.addProperty("review_note", session.reviewNote());
        }

        JsonObject origin = new JsonObject();
        origin.addProperty("x", mask.originX());
        origin.addProperty("y", mask.originY());
        origin.addProperty("z", mask.originZ());
        root.add("origin", origin);

        JsonObject dimensions = new JsonObject();
        dimensions.addProperty("width", mask.width());
        dimensions.addProperty("height", mask.height());
        dimensions.addProperty("length", mask.length());
        root.add("dimensions", dimensions);

        root.addProperty("included_blocks", mask.includedCount());
        root.addProperty("mask_bit_order", "(y * length + z) * width + x");
        root.addProperty("mask_bits_base64", Base64.getEncoder().encodeToString(mask.maskBytes()));
        root.add("column_mask", JsonParser.parseString(mask.columnMaskJson()).getAsJsonObject());
        return GSON.toJson(root);
    }

    private Map<String, LabelSession> collectAllSessionsForWorld(World world) throws IOException {
        Map<String, LabelSession> all = new LinkedHashMap<>();
        for (LabelSession session : sessions.values()) {
            if (session.hasMask() && session.hasWorld(world)) {
                all.put(session.id(), session);
            }
        }

        Path dir = sessionsDirectory();
        if (!Files.isDirectory(dir)) {
            return all;
        }
        try (var paths = Files.list(dir)) {
            paths.filter(path -> path.getFileName().toString().endsWith(".json")).forEach(path -> {
                try {
                    JsonObject root = JsonParser.parseString(Files.readString(path)).getAsJsonObject();
                    if (!draftBelongsToWorld(root, world)) return;
                    String id = requireString(root, "session");
                    all.computeIfAbsent(id, this::loadSessionDraft);
                } catch (Exception e) {
                    getLogger().warning("Could not load MCwiz draft " + path + ": " + e.getMessage());
                }
            });
        }
        return all;
    }

    private ExportResult exportSessionFiles(World world, LabelSession session, String category, String description) throws IOException {
        MaskState mask = session.mask();
        Path outputDir = getDataFolder().toPath().resolve("labeled_data").resolve(category);
        Files.createDirectories(outputDir);
        String timestamp = String.valueOf(Instant.now().toEpochMilli()) + "-" + draftFileName(session.id()).replace(".json", "");
        String litematicFileName = timestamp + ".litematic";
        String jsonFileName = timestamp + ".json";
        Path litematicFile = outputDir.resolve(litematicFileName);
        ServerLitematicExporter.Result result = ServerLitematicExporter.export(
                world, mask, category, description, litematicFile);
        Path jsonFile = outputDir.resolve(jsonFileName);
        Files.writeString(jsonFile, sessionJson(
                session, category, description, world.getName(),
                litematicFileName, result));
        appendManifest(session, category, litematicFileName, jsonFileName, mask, result, description);
        return new ExportResult(litematicFileName, result);
    }

    private String sessionJson(LabelSession session, String category, String description, String worldName,
                               String litematicFileName, ServerLitematicExporter.Result result) {
        MaskState mask = session.mask();
        return "{\n"
                + "  \"format\": \"mcwiz_server_label_v1\",\n"
                + "  \"session\": \"" + escape(session.id()) + "\",\n"
                + "  \"category\": \"" + escape(category) + "\",\n"
                + "  \"primary_category\": \"" + escape(category) + "\",\n"
                + "  \"source_type\": \"" + escape(session.sourceType()) + "\",\n"
                + (session.sourceProposalId().isEmpty() ? "" : "  \"source_proposal_id\": \"" + escape(session.sourceProposalId()) + "\",\n")
                + (session.parentId().isEmpty() ? "" : "  \"parent_id\": \"" + escape(session.parentId()) + "\",\n")
                + "  \"review_status\": \"" + escape(session.reviewStatus()) + "\",\n"
                + "  \"tags\": " + tagsJson(session.tags()) + ",\n"
                + (session.reviewer().isEmpty() ? "" : "  \"reviewer\": \"" + escape(session.reviewer()) + "\",\n")
                + (session.reviewedAt().isEmpty() ? "" : "  \"reviewed_at\": \"" + escape(session.reviewedAt()) + "\",\n")
                + (session.reviewNote().isEmpty() ? "" : "  \"review_note\": \"" + escape(session.reviewNote()) + "\",\n")
                + "  \"litematic_file\": \"" + escape(litematicFileName) + "\",\n"
                + "  \"world\": \"" + escape(worldName) + "\",\n"
                + "  \"timestamp\": \"" + Instant.now() + "\",\n"
                + (description == null ? "" : "  \"description\": \"" + escape(description) + "\",\n")
                + "  \"origin\": {\"x\":" + mask.originX() + ",\"y\":" + mask.originY() + ",\"z\":" + mask.originZ() + "},\n"
                + "  \"dimensions\": {\"width\":" + mask.width() + ",\"height\":" + mask.height() + ",\"length\":" + mask.length() + "},\n"
                + "  \"included_blocks\": " + mask.includedCount() + ",\n"
                + "  \"exported_non_air_blocks\": " + result.totalNonAirBlocks() + ",\n"
                + "  \"palette_size\": " + result.paletteSize() + ",\n"
                + "  \"mask_bit_order\": \"(y * length + z) * width + x\",\n"
                + "  \"mask_bits_base64\": \"" + Base64.getEncoder().encodeToString(mask.maskBytes()) + "\",\n"
                + "  \"column_mask\": " + result.columnMaskJson() + "\n"
                + "}\n";
    }

    private void appendManifest(LabelSession session, String category, String litematicFileName, String jsonFileName, MaskState mask,
                                ServerLitematicExporter.Result result, String description) throws IOException {
        Path manifest = getDataFolder().toPath().resolve("labeled_data").resolve("labels.jsonl");
        Files.createDirectories(manifest.getParent());
        String line = "{\"file\":\"" + escape(category + "/" + litematicFileName) + "\","
                + "\"metadata_file\":\"" + escape(category + "/" + jsonFileName) + "\","
                + "\"category\":\"" + escape(category) + "\","
                + "\"primary_category\":\"" + escape(category) + "\","
                + "\"source_type\":\"" + escape(session.sourceType()) + "\","
                + "\"review_status\":\"" + escape(session.reviewStatus()) + "\","
                + "\"timestamp\":\"" + Instant.now() + "\","
                + "\"origin\":{\"x\":" + mask.originX() + ",\"y\":" + mask.originY() + ",\"z\":" + mask.originZ() + "},"
                + "\"dimensions\":{\"width\":" + mask.width() + ",\"height\":" + mask.height() + ",\"length\":" + mask.length() + "},"
                + "\"included_blocks\":" + mask.includedCount()
                + ",\"exported_non_air_blocks\":" + result.totalNonAirBlocks()
                + ",\"palette_size\":" + result.paletteSize()
                + (description == null ? "" : ",\"description\":\"" + escape(description) + "\"")
                + "}\n";
        Files.writeString(manifest, line, Files.exists(manifest)
                ? java.nio.file.StandardOpenOption.APPEND
                : java.nio.file.StandardOpenOption.CREATE);
        appendLabelsJson(session, category, litematicFileName, jsonFileName, mask, result, description);
    }

    private void appendLabelsJson(LabelSession session, String category, String litematicFileName, String jsonFileName, MaskState mask,
                                  ServerLitematicExporter.Result result, String description) throws IOException {
        Path manifest = getDataFolder().toPath().resolve("labeled_data").resolve("labels.json");
        Files.createDirectories(manifest.getParent());

        JsonArray labels;
        if (Files.exists(manifest)) {
            labels = JsonParser.parseString(Files.readString(manifest)).getAsJsonArray();
        } else {
            labels = new JsonArray();
        }

        JsonObject entry = new JsonObject();
        entry.addProperty("file", category + "/" + litematicFileName);
        entry.addProperty("metadata_file", category + "/" + jsonFileName);
        entry.addProperty("category", category);
        entry.addProperty("primary_category", category);
        entry.addProperty("source_type", session.sourceType());
        if (!session.sourceProposalId().isEmpty()) {
            entry.addProperty("source_proposal_id", session.sourceProposalId());
        }
        if (!session.parentId().isEmpty()) {
            entry.addProperty("parent_id", session.parentId());
        }
        entry.addProperty("review_status", session.reviewStatus());
        addTags(entry, session.tags());
        if (!session.reviewer().isEmpty()) {
            entry.addProperty("reviewer", session.reviewer());
        }
        if (!session.reviewedAt().isEmpty()) {
            entry.addProperty("reviewed_at", session.reviewedAt());
        }
        if (!session.reviewNote().isEmpty()) {
            entry.addProperty("review_note", session.reviewNote());
        }
        entry.addProperty("timestamp", Instant.now().toString());

        JsonObject origin = new JsonObject();
        origin.addProperty("x", mask.originX());
        origin.addProperty("y", mask.originY());
        origin.addProperty("z", mask.originZ());
        entry.add("origin", origin);

        JsonObject dimensions = new JsonObject();
        dimensions.addProperty("width", mask.width());
        dimensions.addProperty("height", mask.height());
        dimensions.addProperty("length", mask.length());
        entry.add("dimensions", dimensions);

        entry.addProperty("included_blocks", mask.includedCount());
        entry.addProperty("exported_non_air_blocks", result.totalNonAirBlocks());
        entry.addProperty("palette_size", result.paletteSize());
        if (description != null && !description.isEmpty()) {
            entry.addProperty("description", description);
        }
        entry.add("column_mask", JsonParser.parseString(result.columnMaskJson()).getAsJsonObject());

        labels.add(entry);
        writeAtomically(manifest, GSON.toJson(labels) + "\n");
    }

    private static JsonObject requireObject(JsonObject parent, String key) {
        if (!parent.has(key) || !parent.get(key).isJsonObject()) {
            throw new IllegalArgumentException("Missing object: " + key);
        }
        return parent.getAsJsonObject(key);
    }

    private static int requireInt(JsonObject parent, String key) {
        if (!parent.has(key) || !parent.get(key).isJsonPrimitive()) {
            throw new IllegalArgumentException("Missing number: " + key);
        }
        return parent.get(key).getAsInt();
    }

    private static String requireString(JsonObject parent, String key) {
        String value = optionalString(parent, key);
        if (value == null) {
            throw new IllegalArgumentException("Missing string: " + key);
        }
        return value;
    }

    private static String optionalString(JsonObject parent, String key) {
        if (!parent.has(key) || parent.get(key).isJsonNull()) {
            return null;
        }
        if (parent.get(key).isJsonArray()) {
            return null;
        }
        return parent.get(key).getAsString();
    }

    private static String tagsAsString(JsonObject root) {
        if (!root.has("tags") || root.get("tags").isJsonNull()) {
            return "";
        }
        JsonElement tags = root.get("tags");
        if (tags.isJsonArray()) {
            List<String> out = new ArrayList<>();
            for (JsonElement item : tags.getAsJsonArray()) {
                if (!item.isJsonPrimitive()) continue;
                String value = item.getAsString().trim();
                if (!value.isEmpty()) out.add(value);
            }
            return String.join(",", out);
        }
        return tags.getAsString().trim();
    }

    private static void addTags(JsonObject root, String tags) {
        JsonArray array = new JsonArray();
        for (String tag : splitTags(tags)) {
            array.add(tag);
        }
        root.add("tags", array);
    }

    private static String tagsJson(String tags) {
        JsonArray array = new JsonArray();
        for (String tag : splitTags(tags)) {
            array.add(tag);
        }
        return GSON.toJson(array);
    }

    private static String visualLayer(JsonObject root) {
        String direct = optionalString(root, "visual_layer");
        if (isKnownVisualLayer(direct)) return direct.trim().toLowerCase();
        JsonElement stats = root.get("stats");
        if (stats != null && stats.isJsonObject()) {
            String layer = optionalString(stats.getAsJsonObject(), "component_layer");
            if (isKnownVisualLayer(layer)) return layer.trim().toLowerCase();
        }
        String category = optionalString(root, "primary_category");
        if (category == null || category.isBlank()) {
            category = optionalString(root, "category");
        }
        if ("landscape".equals(category)) return "landscape";
        String sourceType = optionalString(root, "source_type");
        return "diff_proposal".equals(sourceType) ? "object" : "manual";
    }

    private static boolean isKnownVisualLayer(String value) {
        if (value == null) return false;
        String normalized = value.trim().toLowerCase();
        return normalized.equals("object") || normalized.equals("landscape") || normalized.equals("manual");
    }

    private static List<String> splitTags(String tags) {
        List<String> out = new ArrayList<>();
        if (tags == null || tags.isBlank()) {
            return out;
        }
        for (String raw : tags.split("[,\\s]+")) {
            String tag = raw.trim();
            if (!tag.isEmpty()) {
                out.add(tag);
            }
        }
        return out;
    }

    private static String normalizeReviewStatus(String value) {
        String normalized = value == null ? "" : value.trim().toLowerCase().replace('-', '_');
        if (normalized.isEmpty() || "pending".equals(normalized)) return "pending";
        if ("accept".equals(normalized) || "accepted".equals(normalized)) return "accepted";
        if ("hard".equals(normalized)
                || "hard_negative".equals(normalized)
                || "reject_hard".equals(normalized)
                || "rejected_hard".equals(normalized)
                || "hard_reject".equals(normalized)) {
            return "rejected_hard";
        }
        if ("ignore".equals(normalized)
                || "reject_ignore".equals(normalized)
                || "rejected_ignore".equals(normalized)) {
            return "rejected_ignore";
        }
        throw new IllegalArgumentException("Unknown review status: " + value);
    }

    private static boolean isFinalReviewStatus(String value) {
        String status = normalizeReviewStatus(value);
        return "accepted".equals(status) || "rejected_hard".equals(status) || "rejected_ignore".equals(status);
    }

    private static boolean isRejectedReview(String value) {
        return "rejected_hard".equals(value) || "rejected_ignore".equals(value);
    }

    static byte[] compressZlib(byte[] bytes) {
        try {
            ByteArrayOutputStream out = new ByteArrayOutputStream(Math.max(128, bytes.length / 2));
            try (DeflaterOutputStream deflater = new DeflaterOutputStream(out)) {
                deflater.write(bytes);
            }
            return out.toByteArray();
        } catch (IOException e) {
            throw new IllegalStateException("Could not compress proposal mask", e);
        }
    }

    private static int[] readBox(DataInputStream in) throws IOException {
        return new int[]{in.readInt(), in.readInt(), in.readInt(), in.readInt(), in.readInt(), in.readInt()};
    }

    static String normalizeSession(String value) {
        String trimmed = value == null ? "" : value.trim();
        return trimmed.isEmpty() ? "default" : trimmed;
    }

    private static String normalizeBlockKey(String value) {
        String trimmed = value.trim();
        return trimmed.contains(":") ? trimmed : "minecraft:" + trimmed;
    }

    private static String joinArgs(String[] args, int from) {
        StringBuilder builder = new StringBuilder();
        for (int i = from; i < args.length; i++) {
            if (i > from) builder.append(' ');
            builder.append(args[i]);
        }
        return builder.toString();
    }

    private static int square(int value) {
        return value * value;
    }

    private Path resolveImportPath(String value) {
        Path path = Path.of(value);
        if (!path.isAbsolute()) {
            path = getDataFolder().toPath().resolve(path);
        }
        return path.toAbsolutePath().normalize();
    }

    private static String safeFileName(String value) {
        return draftFileName(value).replace("session-", "").replace(".json", "");
    }

    private static String escape(String value) {
        return value.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    private record WorldTarget(World world) {
    }

    private record ExportResult(String litematicFileName, ServerLitematicExporter.Result result) {
    }

    private record ChunkRequest(int chunkX, int chunkZ) {
    }

    private record ProposalMaskRequest(String id, long revision) {
    }

    private record ProposalMaskCacheKey(String id, long revision) {
    }

    private void loadProposalRegionsAroundAsync(Player player, RegionKey center) {
        UUID playerId = player.getUniqueId();
        World world = player.getWorld();
        List<RegionKey> regions = proposalRegionsAround(center);
        getServer().getScheduler().runTaskAsynchronously(this, () -> {
            boolean loadedAny = false;
            for (RegionKey key : regions) {
                if (regionCache.isRegionLoaded(key)) continue;
                if (!Files.exists(proposalsDir.resolve(key.jsonlFileName()))) continue;
                regionCache.loadRegion(key, world, proposalsDir);
                loadedAny = true;
            }
            if (!loadedAny) return;
            getServer().getScheduler().runTask(this, () -> {
                Player target = Bukkit.getPlayer(playerId);
                if (target != null && target.isOnline()) {
                    sendLabelIndexToCollabPlayers(target.getWorld());
                }
            });
        });
    }

    private List<RegionKey> proposalRegionsAround(RegionKey center) {
        List<RegionKey> regions = new ArrayList<>();
        for (int dz = -proposalRegionLoadRadius; dz <= proposalRegionLoadRadius; dz++) {
            for (int dx = -proposalRegionLoadRadius; dx <= proposalRegionLoadRadius; dx++) {
                regions.add(new RegionKey(center.rx() + dx, center.rz() + dz));
            }
        }
        return regions;
    }

    private class PlayerRegionTracker implements Listener {
        @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
        public void onPlayerMove(PlayerMoveEvent event) {
            if (!event.hasChangedBlock()) return;
            Location to = event.getTo();
            RegionKey toRegion = RegionKey.fromBlock(to.getBlockX(), to.getBlockZ());
            UUID playerId = event.getPlayer().getUniqueId();
            RegionKey prev = playerRegions.put(playerId, toRegion);
            if (toRegion.equals(prev)) {
                refreshLabelIndexIfMoved(event.getPlayer(), to);
                return;
            }

            loadProposalRegionsAroundAsync(event.getPlayer(), toRegion);

            if (prev != null) {
                long delay = getConfig().getInt("eviction-delay-seconds", 60) * 20L;
                RegionKey evictKey = prev;
                getServer().getScheduler().runTaskLater(MCwizLabelerPaperPlugin.this,
                        () -> regionCache.evictIfUnoccupied(evictKey, proposalRegionLoadRadius), delay);
            }
        }

        @EventHandler
        public void onPlayerJoin(PlayerJoinEvent event) {
            Location loc = event.getPlayer().getLocation();
            RegionKey region = RegionKey.fromBlock(loc.getBlockX(), loc.getBlockZ());
            playerRegions.put(event.getPlayer().getUniqueId(), region);
            loadProposalRegionsAroundAsync(event.getPlayer(), region);
            getServer().getScheduler().runTaskLater(MCwizLabelerPaperPlugin.this, () -> {
                if (event.getPlayer().isOnline()) {
                    sendLabelIndexToCollabPlayers(event.getPlayer().getWorld());
                }
            }, 20L);
        }

        @EventHandler
        public void onPlayerQuit(PlayerQuitEvent event) {
            UUID playerId = event.getPlayer().getUniqueId();
            labelIndexPositions.remove(playerId);
            RegionKey region = playerRegions.remove(playerId);
            if (region != null) {
                long delay = getConfig().getInt("eviction-delay-seconds", 60) * 20L;
                getServer().getScheduler().runTaskLater(MCwizLabelerPaperPlugin.this,
                        () -> regionCache.evictIfUnoccupied(region, proposalRegionLoadRadius), delay);
            }
        }
    }
}
