package com.mcwiz.overlay;

/**
 * What the server allows the viewers, from the {@code overlay} section of the config. Out-of-range values are
 * pulled into range rather than refused.
 *
 * @param maxRadius       the largest radius a viewer gets parts within, in blocks
 * @param minObjectVoxels objects with fewer blocks are left out of the snapshots
 * @param maxParts        the most rows a snapshot holds, the nearest tiles first
 * @param partsPerTick    the most masks sent to one viewer per tick; the rest wait their turn
 * @param refreshSeconds  how often the index is checked for changes around each viewer
 */
public record OverlaySettings(int maxRadius, int minObjectVoxels, int maxParts, int partsPerTick, int refreshSeconds) {
    /**
     * The largest plugin message sent, in bytes: {@code Messenger.MAX_MESSAGE_SIZE} of the oldest server the plugin
     * runs on (paper-api 1.18.2). Newer servers allow more; nothing the overlay sends comes near either.
     */
    public static final int MAX_MESSAGE_BYTES = 32_766;

    public static final OverlaySettings DEFAULTS = new OverlaySettings(256, 4, 4096, 16, 5);

    public OverlaySettings {
        maxRadius = clamp(maxRadius, 0, 4096);
        minObjectVoxels = clamp(minObjectVoxels, 1, Integer.MAX_VALUE);
        maxParts = clamp(maxParts, 1, 100_000);
        partsPerTick = clamp(partsPerTick, 1, 256);
        refreshSeconds = clamp(refreshSeconds, 1, 3600);
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(value, max));
    }
}
