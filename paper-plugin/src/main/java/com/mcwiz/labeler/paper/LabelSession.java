package com.mcwiz.labeler.paper;

import org.bukkit.World;
import org.bukkit.entity.Player;

import java.util.LinkedHashSet;
import java.util.Set;
import java.util.UUID;

final class LabelSession {
    private final String id;
    private final Set<UUID> participants = new LinkedHashSet<>();
    private MaskState mask;
    private long revision;
    private UUID worldId;
    private String worldName;
    private String category = "uncategorized";
    private String description = "";
    private String sourceType = "manual";
    private String sourceProposalId = "";
    private String parentId = "";
    private String reviewStatus = "accepted";
    private String tags = "";
    private String reviewer = "";
    private String reviewedAt = "";
    private String reviewNote = "";
    private String visualLayer = "manual";
    private boolean dirty = false;

    LabelSession(String id) {
        this.id = id;
    }

    String id() { return id; }
    long revision() { return revision; }
    MaskState mask() { return mask; }
    Set<UUID> participants() { return participants; }
    boolean hasMask() { return mask != null; }
    UUID worldId() { return worldId; }
    String worldName() { return worldName; }
    String category() { return category; }
    String description() { return description; }
    String sourceType() { return sourceType; }
    String sourceProposalId() { return sourceProposalId; }
    String parentId() { return parentId; }
    String reviewStatus() { return reviewStatus; }
    String tags() { return tags; }
    String reviewer() { return reviewer; }
    String reviewedAt() { return reviewedAt; }
    String reviewNote() { return reviewNote; }
    String visualLayer() { return visualLayer; }
    boolean isDirty() { return dirty; }
    void markDirty() { dirty = true; }

    void restore(UUID worldId, String worldName, long revision, MaskState mask, String category, String description,
                 String sourceType, String sourceProposalId, String parentId, String reviewStatus,
                 String tags, String reviewer, String reviewedAt, String reviewNote) {
        restore(worldId, worldName, revision, mask, category, description, sourceType, sourceProposalId, parentId,
                reviewStatus, tags, reviewer, reviewedAt, reviewNote, null);
    }

    void restore(UUID worldId, String worldName, long revision, MaskState mask, String category, String description,
                 String sourceType, String sourceProposalId, String parentId, String reviewStatus,
                 String tags, String reviewer, String reviewedAt, String reviewNote, String visualLayer) {
        this.worldId = worldId;
        this.worldName = worldName;
        this.revision = revision;
        this.mask = mask;
        setMetadata(category, description);
        setSourceMetadata(sourceType, sourceProposalId, parentId);
        setReviewMetadata(reviewStatus, tags, reviewer, reviewedAt, reviewNote);
        setVisualLayer(visualLayer);
        this.revision = revision;
    }

    void join(Player player) {
        participants.add(player.getUniqueId());
        if (worldId == null) {
            worldId = player.getWorld().getUID();
        }
        if (worldName == null) {
            worldName = player.getWorld().getName();
        }
    }

    void leave(Player player) {
        participants.remove(player.getUniqueId());
    }

    boolean isEmpty() {
        return participants.isEmpty();
    }

    boolean hasWorld(World world) {
        return worldId == null || worldId.equals(world.getUID());
    }

    void beginMask(World world, int x, int y, int z, int width, int height, int length, boolean filled) {
        worldId = world.getUID();
        worldName = world.getName();
        mask = new MaskState(x, y, z, width, height, length, filled);
        revision++;
        markDirty();
    }

    void setMetadata(String category, String description) {
        if (category != null && !category.isBlank()) {
            this.category = category.trim();
        }
        this.description = description == null ? "" : description.trim();
        revision++;
        markDirty();
    }

    void setSourceMetadata(String sourceType, String sourceProposalId, String parentId) {
        if (sourceType != null && !sourceType.isBlank()) {
            this.sourceType = sourceType.trim();
        }
        this.sourceProposalId = sourceProposalId == null ? "" : sourceProposalId.trim();
        this.parentId = parentId == null ? "" : parentId.trim();
    }

    void setVisualLayer(String visualLayer) {
        String normalized = visualLayer == null ? "" : visualLayer.trim().toLowerCase();
        if (normalized.equals("object") || normalized.equals("landscape") || normalized.equals("manual")) {
            this.visualLayer = normalized;
        } else if ("diff_proposal".equals(sourceType)) {
            this.visualLayer = "object";
        } else {
            this.visualLayer = "manual";
        }
    }

    void setReviewMetadata(String reviewStatus, String tags, String reviewer, String reviewedAt, String reviewNote) {
        if (reviewStatus != null && !reviewStatus.isBlank()) {
            this.reviewStatus = reviewStatus.trim();
        }
        this.tags = tags == null ? "" : tags.trim();
        this.reviewer = reviewer == null ? "" : reviewer.trim();
        this.reviewedAt = reviewedAt == null ? "" : reviewedAt.trim();
        this.reviewNote = reviewNote == null ? "" : reviewNote.trim();
    }

    void setReview(String status, String category, String tags, String reviewer, String reviewedAt, String note) {
        if (status != null && !status.isBlank()) {
            this.reviewStatus = status.trim();
        }
        if (category != null && !category.isBlank()) {
            this.category = category.trim();
        }
        this.tags = tags == null ? "" : tags.trim();
        this.reviewer = reviewer == null ? "" : reviewer.trim();
        this.reviewedAt = reviewedAt == null ? "" : reviewedAt.trim();
        this.reviewNote = note == null ? "" : note.trim();
        revision++;
        markDirty();
    }

    int requireMaskAndSetBox(int x0, int y0, int z0, int x1, int y1, int z1, boolean included) {
        requireMask();
        int changed = mask.setBox(x0, y0, z0, x1, y1, z1, included);
        if (changed > 0) { revision++; markDirty(); }
        return changed;
    }

    int requireMaskAndSetBlockType(World world, String blockKey, int x0, int y0, int z0, int x1, int y1, int z1, boolean included) {
        requireMask();
        int changed = mask.setBlockType(world, blockKey, x0, y0, z0, x1, y1, z1, included);
        if (changed > 0) { revision++; markDirty(); }
        return changed;
    }

    int requireMaskAndIncludeBlockExpanding(int x, int y, int z) {
        requireMask();
        int changed = mask.includeBlockExpanding(x, y, z);
        if (changed > 0) { revision++; markDirty(); }
        return changed;
    }

    int requireMaskAndExpandTo(int x0, int y0, int z0, int x1, int y1, int z1) {
        requireMask();
        int added = mask.expandTo(x0, y0, z0, x1, y1, z1);
        if (added > 0) { revision++; markDirty(); }
        return added;
    }

    int requireMaskAndUnmaskFace(int x0, int y0, int z0, int x1, int y1, int z1) {
        requireMask();
        int removed = mask.unmaskFace(x0, y0, z0, x1, y1, z1);
        if (removed > 0) { revision++; markDirty(); }
        return removed;
    }

    private void requireMask() {
        if (mask == null) throw new IllegalStateException("Session has no mask yet");
    }
}
