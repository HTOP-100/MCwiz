package com.mcwiz.bukkit;

import com.mcwiz.index.IndexStore;
import com.mcwiz.index.MaskCodec;
import org.bukkit.Location;
import org.bukkit.Particle;
import org.bukkit.entity.Player;
import org.bukkit.scheduler.BukkitTask;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ThreadLocalRandom;

/**
 * Draws the blocks of a build with particles, for the one player who asked.
 *
 * <p>Only blocks on the outside of the build are drawn, only those near the player, and no more
 * per pulse than the config allows: a large build has hundreds of thousands of blocks, and the
 * client is what has to draw them.
 */
final class Highlighter {
    /** The outside blocks of a build, sorted into chunks so that the ones near a player are found fast. */
    static final class Surface {
        final String world;
        final long objectId;
        final Map<Long, int[]> byChunk = new HashMap<>();
        int blocks;

        Surface(String world, long objectId) {
            this.world = world;
            this.objectId = objectId;
        }
    }

    private static final int[][] FACES = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    private static final long PULSE_TICKS = 20;

    private final McwizPlugin plugin;
    private final Map<UUID, BukkitTask> drawing = new HashMap<>();
    private final Particle particle;

    Highlighter(McwizPlugin plugin) {
        this.plugin = plugin;
        this.particle = findParticle("END_ROD", "FLAME");
    }

    /**
     * A particle by name. The constants were renamed between the versions this plugin serves, so
     * none is referred to in code; the two asked for here have kept their names.
     */
    private static Particle findParticle(String... names) {
        for (String name : names) {
            try {
                return Particle.valueOf(name);
            } catch (Throwable ignored) {
                // Not on this server; try the next.
            }
        }
        return null;
    }

    boolean available() {
        return particle != null;
    }

    /**
     * The blocks of an object that have a side not covered by another of its blocks. Runs on the
     * index thread: for a large build this takes a moment.
     */
    static Surface surfaceOf(String world, long objectId, List<IndexStore.Part> parts, int yMin) {
        Map<Long, BitSet> masks = new HashMap<>();
        for (IndexStore.Part part : parts) {
            masks.put(tileKey(part.tx(), part.ty(), part.tz()), part.mask());
        }
        Map<Long, List<int[]>> found = new HashMap<>();
        Surface surface = new Surface(world, objectId);
        for (IndexStore.Part part : parts) {
            BitSet mask = part.mask();
            for (int bit = mask.nextSetBit(0); bit >= 0; bit = mask.nextSetBit(bit + 1)) {
                int x = MaskCodec.bitX(bit);
                int y = MaskCodec.bitY(bit);
                int z = MaskCodec.bitZ(bit);
                boolean open = false;
                for (int[] face : FACES) {
                    int nx = x + face[0];
                    int ny = y + face[1];
                    int nz = z + face[2];
                    BitSet other = mask;
                    if (nx < 0 || nx >= MaskCodec.TILE || ny < 0 || ny >= MaskCodec.TILE
                            || nz < 0 || nz >= MaskCodec.TILE) {
                        other = masks.get(tileKey(part.tx() + Math.floorDiv(nx, MaskCodec.TILE),
                                part.ty() + Math.floorDiv(ny, MaskCodec.TILE),
                                part.tz() + Math.floorDiv(nz, MaskCodec.TILE)));
                        nx = Math.floorMod(nx, MaskCodec.TILE);
                        ny = Math.floorMod(ny, MaskCodec.TILE);
                        nz = Math.floorMod(nz, MaskCodec.TILE);
                    }
                    if (other == null || !other.get(MaskCodec.voxelBit(nx, ny, nz))) {
                        open = true;
                        break;
                    }
                }
                if (!open) {
                    continue;
                }
                int worldX = part.tx() * MaskCodec.TILE + x;
                int worldY = yMin + part.ty() * MaskCodec.TILE + y;
                int worldZ = part.tz() * MaskCodec.TILE + z;
                found.computeIfAbsent(chunkKey(worldX >> 4, worldZ >> 4), key -> new ArrayList<>())
                        .add(new int[]{worldX, worldY, worldZ});
                surface.blocks++;
            }
        }
        found.forEach((chunk, blocks) -> {
            int[] flat = new int[blocks.size() * 3];
            for (int i = 0; i < blocks.size(); i++) {
                System.arraycopy(blocks.get(i), 0, flat, i * 3, 3);
            }
            surface.byChunk.put(chunk, flat);
        });
        return surface;
    }

    private static long tileKey(int tx, int ty, int tz) {
        return ((long) (tx & 0x1FFFFF) << 42) | ((long) (ty & 0x1FFFFF) << 21) | (tz & 0x1FFFFF);
    }

    private static long chunkKey(int cx, int cz) {
        return ((long) cx << 32) | (cz & 0xFFFFFFFFL);
    }

    /** Starts drawing a build for a player, replacing whatever was drawn for them before. */
    void show(Player player, Surface surface) {
        stop(player);
        int seconds = Math.max(plugin.getConfig().getInt("show.seconds", 30), 1);
        int maxParticles = Math.max(plugin.getConfig().getInt("show.max-particles", 1500), 1);
        int radius = Math.max(plugin.getConfig().getInt("show.radius", 48), 8);
        UUID id = player.getUniqueId();
        long[] pulsesLeft = {seconds * 20L / PULSE_TICKS};
        BukkitTask task = plugin.getServer().getScheduler().runTaskTimer(plugin, () -> {
            Player online = plugin.getServer().getPlayer(id);
            if (online == null || pulsesLeft[0]-- <= 0) {
                stop(id);
                return;
            }
            if (!online.getWorld().getName().equals(surface.world)) {
                return;
            }
            pulse(online, surface, radius, maxParticles);
        }, 0L, PULSE_TICKS);
        drawing.put(id, task);
    }

    private void pulse(Player player, Surface surface, int radius, int maxParticles) {
        Location at = player.getLocation();
        int chunkRadius = (radius >> 4) + 1;
        int centreX = at.getBlockX() >> 4;
        int centreZ = at.getBlockZ() >> 4;
        List<int[]> near = new ArrayList<>();
        int total = 0;
        for (int cx = centreX - chunkRadius; cx <= centreX + chunkRadius; cx++) {
            for (int cz = centreZ - chunkRadius; cz <= centreZ + chunkRadius; cz++) {
                int[] blocks = surface.byChunk.get(chunkKey(cx, cz));
                if (blocks != null) {
                    near.add(blocks);
                    total += blocks.length / 3;
                }
            }
        }
        if (total == 0) {
            return;
        }
        // Over the limit, each block is drawn with the probability that keeps the pulse within it.
        double keep = Math.min(1.0, (double) maxParticles / total);
        double radiusSquared = (double) radius * radius;
        ThreadLocalRandom random = ThreadLocalRandom.current();
        for (int[] blocks : near) {
            for (int i = 0; i < blocks.length; i += 3) {
                if (keep < 1.0 && random.nextDouble() > keep) {
                    continue;
                }
                double dx = blocks[i] + 0.5 - at.getX();
                double dy = blocks[i + 1] + 0.5 - at.getY();
                double dz = blocks[i + 2] + 0.5 - at.getZ();
                if (dx * dx + dy * dy + dz * dz > radiusSquared) {
                    continue;
                }
                player.spawnParticle(particle, blocks[i] + 0.5, blocks[i + 1] + 0.5, blocks[i + 2] + 0.5, 1, 0, 0, 0, 0);
            }
        }
    }

    boolean stop(Player player) {
        return stop(player.getUniqueId());
    }

    private boolean stop(UUID id) {
        BukkitTask task = drawing.remove(id);
        if (task != null) {
            task.cancel();
        }
        return task != null;
    }

    void stopAll() {
        drawing.values().forEach(BukkitTask::cancel);
        drawing.clear();
    }
}
