package com.mcwiz.bukkit;

import net.coreprotect.CoreProtect;
import net.coreprotect.CoreProtectAPI;
import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.plugin.Plugin;

import java.util.ArrayList;
import java.util.List;

/**
 * CoreProtect as a {@link BlockLog}, through its public API (version 10, CoreProtect 22.4 on).
 *
 * <p>This is the only class that names CoreProtect's classes, and the plugin loads it only when
 * CoreProtect is there. The API reads the log whatever database it is kept in, which is why it is
 * used instead of the tables themselves. What it cannot do shapes what MCwiz does with it: a
 * lookup goes back from now by a number of seconds, never from one time to another, and a lookup
 * of a whole world must name the players it is about.
 */
final class CoreProtectLog implements BlockLog {
    /** Blocks removed (0) and placed (1). CoreProtect edits the lists it is handed, so each call gets its own. */
    private static List<Integer> blockActions() {
        return new ArrayList<>(List.of(0, 1));
    }

    private final McwizPlugin plugin;
    private final CoreProtectAPI api;

    private CoreProtectLog(McwizPlugin plugin, CoreProtectAPI api) {
        this.plugin = plugin;
        this.api = api;
    }

    /** CoreProtect's log, or null when the server has no CoreProtect that can be asked. */
    static BlockLog find(McwizPlugin plugin) {
        Plugin found = plugin.getServer().getPluginManager().getPlugin("CoreProtect");
        if (!(found instanceof CoreProtect) || !found.isEnabled()) {
            return null;
        }
        CoreProtectAPI api = ((CoreProtect) found).getAPI();
        if (api == null || !api.isEnabled() || api.APIVersion() < 10) {
            plugin.getLogger().warning("CoreProtect is installed, but its API is off or older than version 10 (CoreProtect 22.4);"
                    + " MCwiz goes on without it");
            return null;
        }
        return new CoreProtectLog(plugin, api);
    }

    @Override
    public String name() {
        return "CoreProtect";
    }

    @Override
    public List<Change> recent(int seconds, List<String> users) {
        if (users.isEmpty()) {
            // A lookup without a place must name its users.
            return List.of();
        }
        return parse(api.performLookup(seconds, new ArrayList<>(users), null, null, null, blockActions(), 0, null));
    }

    @Override
    public List<Change> history(String worldName, int x, int z, int radius) {
        World world = plugin.getServer().getWorld(worldName);
        if (world == null) {
            return List.of();
        }
        // "As far back as the log goes": the lookup counts seconds back from now.
        int everything = (int) Math.min(System.currentTimeMillis() / 1000, Integer.MAX_VALUE);
        return parse(api.performLookup(everything, null, null, null, null, blockActions(), radius,
                new Location(world, x, 64, z)));
    }

    private List<Change> parse(List<String[]> rows) {
        List<Change> changes = new ArrayList<>();
        if (rows == null) {
            return changes;
        }
        for (String[] row : rows) {
            CoreProtectAPI.ParseResult result = api.parseResult(row);
            int action = result.getActionId();
            if (action != 0 && action != 1) {
                continue;
            }
            // Milliseconds in the versions that have this method at all; seconds are told apart by size.
            long at = result.getTimestamp();
            if (at > 100_000_000_000L) {
                at /= 1000;
            }
            changes.add(new Change(result.worldName(), result.getX(), result.getY(), result.getZ(), at,
                    result.getPlayer(), action == 1, result.isRolledBack()));
        }
        return changes;
    }
}
