package com.mcwiz.bukkit;

import com.mcwiz.index.IndexObject;
import com.mcwiz.index.IndexStore;
import com.mcwiz.index.MaskCodec;
import org.bukkit.Location;
import org.bukkit.configuration.ConfigurationSection;
import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.player.PlayerCommandPreprocessEvent;
import org.bukkit.event.player.PlayerJoinEvent;
import org.bukkit.event.server.ServerCommandEvent;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.logging.Level;

/**
 * What MCwiz does with a block log when the server has one. All of it is optional.
 *
 * <ul>
 * <li><b>Who built it.</b> For each build the log is asked about the blocks of the build: the
 * player who placed a block last is its builder. Blocks the log knows nothing about, placed
 * before it was installed or by something it does not record, count as unknown.</li>
 * <li><b>Changes without an event.</b> WorldEdit changes blocks without the server telling
 * anybody. A log that records such edits is asked every minute what the players who were online
 * changed, and the scanner reads those tiles again.</li>
 * <li><b>Rollbacks.</b> A rollback changes blocks without an event and without a new entry in
 * the log, so the command itself is watched for, and the area it names is read again.</li>
 * </ul>
 *
 * <p>The log does not replace the detector. It goes back only as far as it was installed, it
 * misses what it does not record ({@code /fill}, other plugins), and "a player placed this block"
 * is not yet "this is a build". It tells where to look and whom to credit.
 */
final class LogService implements Listener {
    private final McwizPlugin plugin;
    private final BlockLog log;
    private final ScanService scanner;
    private final Set<String> online = ConcurrentHashMap.newKeySet();
    private final List<String> alsoUsers;
    private final boolean followChanges;
    private final boolean findAuthors;
    private final int pollSeconds;
    private final int minBlocks;
    private final int maxBlocks;
    private final long restMillis;
    private final int rollbackLimit;
    private volatile boolean running = true;
    private volatile long polledAt = System.currentTimeMillis() / 1000;
    private volatile String state = "starting";
    private volatile long attributed;
    private Thread thread;

    LogService(McwizPlugin plugin, BlockLog log, ScanService scanner) {
        this.plugin = plugin;
        this.log = log;
        this.scanner = scanner;
        ConfigurationSection config = plugin.getConfig();
        followChanges = config.getBoolean("block-log.follow-changes", true) && scanner != null;
        findAuthors = config.getBoolean("block-log.authors", true);
        pollSeconds = Math.max(config.getInt("block-log.poll-seconds", 60), 10);
        alsoUsers = config.getStringList("block-log.also-users");
        minBlocks = Math.max(config.getInt("block-log.min-blocks", 16), 1);
        maxBlocks = Math.max(config.getInt("block-log.max-blocks", 200_000), minBlocks);
        restMillis = Math.max(config.getLong("block-log.rest-millis", 250), 0);
        rollbackLimit = config.getInt("scan.max-request-radius", 512);
    }

    /** On the server thread. */
    void start(Path indexFile) {
        for (Player player : plugin.getServer().getOnlinePlayers()) {
            online.add(player.getName());
        }
        plugin.getServer().getPluginManager().registerEvents(this, plugin);
        if (followChanges) {
            plugin.getServer().getScheduler().runTaskTimerAsynchronously(plugin, this::poll, pollSeconds * 20L,
                    pollSeconds * 20L);
        }
        if (findAuthors) {
            thread = new Thread(() -> authors(indexFile), "MCwiz-authors");
            thread.setDaemon(true);
            thread.setPriority(Thread.MIN_PRIORITY);
            thread.start();
        }
        plugin.getLogger().info("Block log: " + log.name() + (findAuthors ? ", builders are looked up" : "")
                + (followChanges ? ", its changes are followed" : ""));
    }

    void stop() {
        running = false;
        if (thread != null) {
            thread.interrupt();
        }
    }

    String report() {
        return log.name() + ": " + state + (findAuthors ? "; " + attributed + " builds asked about since the server started" : "");
    }

    @EventHandler(priority = EventPriority.MONITOR)
    public void onJoin(PlayerJoinEvent event) {
        online.add(event.getPlayer().getName());
    }

    // ---- Changes the server raises no event for ------------------------------------------------

    /** Every {@code pollSeconds}, off the server thread. */
    private void poll() {
        long now = System.currentTimeMillis() / 1000;
        long since = polledAt;
        // Everybody who was online at some point since the last poll, and those online now.
        List<String> users = new ArrayList<>(online);
        users.addAll(alsoUsers);
        online.clear();
        plugin.getServer().getScheduler().runTask(plugin, () -> {
            for (Player player : plugin.getServer().getOnlinePlayers()) {
                online.add(player.getName());
            }
        });
        if (users.isEmpty()) {
            polledAt = now;
            return;
        }
        try {
            // The log writes its entries with a delay, so each poll looks back over the one
            // before it too. A change reported twice costs nothing: the scanner drops changes
            // older than its last reading of the place.
            int found = 0;
            for (BlockLog.Change change : log.recent((int) (now - since) + pollSeconds, users)) {
                scanner.blockChanged(change.world(), change.x(), change.y(), change.z(), change.at());
                found++;
            }
            polledAt = now;
            if (!findAuthors) {
                state = found + " changes in the last poll";
            }
        } catch (Exception e) {
            plugin.getLogger().log(Level.WARNING, "Asking " + log.name() + " for recent changes failed", e);
        }
    }

    // ---- Rollbacks ------------------------------------------------------------------------------

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onCommand(PlayerCommandPreprocessEvent event) {
        rollback(event.getMessage().substring(1), event.getPlayer());
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onConsole(ServerCommandEvent event) {
        rollback(event.getCommand(), null);
    }

    /**
     * {@code /co rollback}, {@code restore}, and {@code undo} change blocks without telling anybody.
     * With a radius around the player the area is known, and its tiles are read again: once now,
     * and once a few minutes later, since a large rollback takes its time.
     */
    private void rollback(String command, Player player) {
        if (scanner == null) {
            return;
        }
        String[] words = command.trim().toLowerCase(Locale.ROOT).split("\\s+");
        if (words.length < 2 || !(words[0].equals("co") || words[0].equals("core") || words[0].equals("coreprotect")
                || words[0].equals("coreprotect:co"))) {
            return;
        }
        if (!(words[1].equals("rollback") || words[1].equals("rb") || words[1].equals("restore")
                || words[1].equals("rs") || words[1].equals("undo"))) {
            return;
        }
        Integer radius = null;
        for (String word : words) {
            String value = word.startsWith("r:") ? word.substring(2) : word.startsWith("radius:") ? word.substring(7) : null;
            if (value != null && value.matches("\\d+")) {
                radius = Integer.parseInt(value);
            }
        }
        if (player == null || radius == null || radius > rollbackLimit) {
            plugin.getLogger().info("A " + log.name() + " " + words[1] + " without a radius MCwiz can follow."
                    + " If it changed builds, read the area again: /mcwiz scan here <radius>, or /mcwiz scan world.");
            return;
        }
        Location at = player.getLocation();
        String world = player.getWorld().getName();
        int x = at.getBlockX(), z = at.getBlockZ(), r = radius;
        Runnable mark = () -> scanner.areaChanged(world, x - r, z - r, x + r, z + r, System.currentTimeMillis() / 1000);
        plugin.getServer().getScheduler().runTaskLater(plugin, mark, 20L);
        plugin.getServer().getScheduler().runTaskLater(plugin, mark, 20L * 180);
    }

    // ---- Who built it ---------------------------------------------------------------------------

    private void authors(Path indexFile) {
        try (IndexStore index = IndexStore.open(indexFile)) {
            while (running) {
                Long next = index.unattributed(minBlocks, maxBlocks);
                if (next == null) {
                    state = "every build has been asked about";
                    Thread.sleep(15_000);
                    continue;
                }
                IndexObject object = index.object(next);
                if (object == null) {
                    continue;
                }
                state = "asking who built #" + object.id();
                List<IndexStore.Author> found = authorsOf(index, object);
                index.setAuthors(object.id(), object.updatedAt(), found);
                attributed++;
            }
        } catch (InterruptedException e) {
            // Stopping.
        } catch (Throwable e) {
            state = "stopped: " + e;
            plugin.getLogger().log(Level.WARNING, "Looking up builders stopped", e);
        }
    }

    /**
     * Who placed the blocks of an object, by the log. The log is asked column stack by column
     * stack, since that is the size of a lookup it answers in one piece; for every block of the
     * object the entry that counts is the last one that was not rolled back.
     */
    private List<IndexStore.Author> authorsOf(IndexStore index, IndexObject object) throws Exception {
        int yMin = index.yMin(object.worldId());
        Map<Long, List<IndexStore.Part>> stacks = new LinkedHashMap<>();
        for (IndexStore.Part part : index.parts(object.id())) {
            stacks.computeIfAbsent(((long) part.tx() << 32) ^ (part.tz() & 0xFFFFFFFFL), key -> new ArrayList<>()).add(part);
        }
        Map<String, long[]> perUser = new HashMap<>();   // user -> {blocks, first, last}
        int unknown = 0;
        for (List<IndexStore.Part> parts : stacks.values()) {
            if (!running) {
                throw new InterruptedException();
            }
            int tx = parts.get(0).tx(), tz = parts.get(0).tz();
            // Position in the stack -> {time, placed or not, index of the user}.
            Map<Long, long[]> last = new HashMap<>();
            List<String> users = new ArrayList<>();
            Map<String, Integer> userIndex = new HashMap<>();
            for (BlockLog.Change change : log.history(object.world(), tx * MaskCodec.TILE + MaskCodec.TILE / 2,
                    tz * MaskCodec.TILE + MaskCodec.TILE / 2, MaskCodec.TILE / 2)) {
                if (change.rolledBack() || !object.world().equals(change.world())
                        || Math.floorDiv(change.x(), MaskCodec.TILE) != tx || Math.floorDiv(change.z(), MaskCodec.TILE) != tz) {
                    continue;
                }
                long position = ((long) (change.y() - yMin) << 12) | ((long) (change.x() & 63) << 6) | (change.z() & 63);
                long[] known = last.get(position);
                // Of two entries of the same second, a block placed counts: breaking and placing
                // in one go leaves a block there.
                if (known == null || change.at() > known[0] || (change.at() == known[0] && change.placed())) {
                    Integer user = userIndex.get(change.user());
                    if (user == null) {
                        user = users.size();
                        users.add(change.user());
                        userIndex.put(change.user(), user);
                    }
                    last.put(position, new long[]{change.at(), change.placed() ? 1 : 0, user});
                }
            }
            for (IndexStore.Part part : parts) {
                for (int bit = part.mask().nextSetBit(0); bit >= 0; bit = part.mask().nextSetBit(bit + 1)) {
                    long position = ((long) (part.ty() * MaskCodec.TILE + MaskCodec.bitY(bit)) << 12)
                            | ((long) MaskCodec.bitX(bit) << 6) | MaskCodec.bitZ(bit);
                    long[] entry = last.get(position);
                    if (entry == null || entry[1] == 0) {
                        unknown++;
                        continue;
                    }
                    long[] total = perUser.computeIfAbsent(users.get((int) entry[2]), user -> new long[]{0, Long.MAX_VALUE, 0});
                    total[0]++;
                    total[1] = Math.min(total[1], entry[0]);
                    total[2] = Math.max(total[2], entry[0]);
                }
            }
            Thread.sleep(restMillis);
        }
        List<IndexStore.Author> authors = new ArrayList<>();
        for (Map.Entry<String, long[]> entry : perUser.entrySet()) {
            authors.add(new IndexStore.Author(entry.getKey(), null, (int) entry.getValue()[0], entry.getValue()[1],
                    entry.getValue()[2]));
        }
        // Always there, also with 0: it says that the log was asked.
        authors.add(new IndexStore.Author(IndexStore.UNKNOWN_AUTHOR, null, unknown, 0, 0));
        return authors;
    }
}
