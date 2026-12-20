package com.mcwiz.bukkit;

import com.mcwiz.index.IndexStore;
import com.mcwiz.overlay.OverlayProtocol;
import com.mcwiz.overlay.OverlaySettings;
import com.mcwiz.overlay.PartJob;
import com.mcwiz.overlay.SnapshotJob;
import com.mcwiz.overlay.ViewerSession;
import com.mcwiz.scan.Bundle;
import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.configuration.ConfigurationSection;
import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.player.PlayerQuitEvent;
import org.bukkit.plugin.IllegalPluginAccessException;
import org.bukkit.plugin.messaging.Messenger;
import org.bukkit.plugin.messaging.PluginMessageListener;
import org.bukkit.scheduler.BukkitTask;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.logging.Level;

/**
 * The server's side of the overlay channel {@code mcwiz:overlay}: tells the viewer mod of each player who asks
 * which parts of which builds lie around them, and sends the masks it asks for. See {@link OverlayProtocol} for
 * the messages and {@link ViewerSession} for what is sent when.
 *
 * <p>The server thread never touches the index. The overlay has an index connection of its own and one thread
 * that uses it ({@code MCwiz-overlay}), so that a burst of mask requests neither waits behind a lookup nor holds
 * one up; everything it reads comes back to the server thread as finished messages, and only the server thread
 * sends. All state of the sessions belongs to the server thread.
 */
final class OverlayService implements PluginMessageListener, Listener {
    static final String PERMISSION = "mcwiz.overlay";
    /** How often a failure is written to the log at most. */
    private static final long WARN_EVERY_MILLIS = 60_000;

    private final McwizPlugin plugin;

    // The server thread's.
    private final Map<UUID, ViewerSession> sessions = new HashMap<>();
    /** Players told they lack the permission, so that the HELLO their viewer repeats is not answered again. */
    private final Set<UUID> refused = new HashSet<>();
    /** Players whose viewer speaks another protocol version. */
    private final Set<UUID> foreign = new HashSet<>();
    private BukkitTask task;
    private long ticks;

    private volatile OverlaySettings settings = OverlaySettings.DEFAULTS;
    private volatile Path bundleDir;
    private volatile boolean running;
    /** Why the overlay's index connection is not open, null when it is or is about to be. */
    private volatile String storeProblem;
    private volatile String lastBundle = "";
    private ExecutorService worker;

    // The overlay thread's.
    private IndexStore store;
    private Path bundleFile;
    private long bundleModified;
    private String bundleName = "";

    private long warnedAt;
    private int unwarned;

    OverlayService(McwizPlugin plugin) {
        this.plugin = plugin;
    }

    /** Opens the channel; on the server thread. The index is opened by {@link #open}. */
    void start() {
        readSettings();
        worker = Executors.newSingleThreadExecutor(runnable -> {
            Thread thread = new Thread(runnable, "MCwiz-overlay");
            thread.setDaemon(true);
            thread.setPriority(Thread.NORM_PRIORITY - 1);
            return thread;
        });
        Messenger messenger = plugin.getServer().getMessenger();
        messenger.registerOutgoingPluginChannel(plugin, OverlayProtocol.CHANNEL);
        messenger.registerIncomingPluginChannel(plugin, OverlayProtocol.CHANNEL, this);
        plugin.getServer().getPluginManager().registerEvents(this, plugin);
        task = plugin.getServer().getScheduler().runTaskTimer(plugin, this::tick, 1L, 1L);
        running = true;
    }

    /** Closes the channel and ends every session; on the server thread. */
    void stop() {
        running = false;
        if (task != null) {
            task.cancel();
        }
        Messenger messenger = plugin.getServer().getMessenger();
        messenger.unregisterIncomingPluginChannel(plugin, OverlayProtocol.CHANNEL);
        messenger.unregisterOutgoingPluginChannel(plugin, OverlayProtocol.CHANNEL);
        sessions.clear();
        refused.clear();
        foreign.clear();
        if (worker != null) {
            try {
                worker.execute(this::closeStore);
            } catch (RejectedExecutionException e) {
                // Already shut down.
            }
            worker.shutdown();
            try {
                if (!worker.awaitTermination(5, TimeUnit.SECONDS)) {
                    plugin.getLogger().warning("The overlay was still reading the index after 5 seconds; leaving it");
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
    }

    /** Reads the {@code overlay} section of the config again; on the server thread. */
    void readSettings() {
        ConfigurationSection config = plugin.getConfig();
        OverlaySettings defaults = OverlaySettings.DEFAULTS;
        settings = new OverlaySettings(
                config.getInt("overlay.max-radius", defaults.maxRadius()),
                config.getInt("overlay.min-object-voxels", defaults.minObjectVoxels()),
                config.getInt("overlay.max-parts", defaults.maxParts()),
                config.getInt("overlay.parts-per-tick", defaults.partsPerTick()),
                config.getInt("overlay.refresh-seconds", defaults.refreshSeconds()));
        bundleDir = plugin.getDataFolder().toPath().resolve(config.getString("scan.bundle-dir", "bundle"));
    }

    /**
     * Opens the overlay's own connection to the index, closing the one before; every viewer is greeted again
     * once it is open, since the file may have been replaced. Any thread.
     */
    void open(Path file) {
        try {
            worker.execute(() -> {
                closeStore();
                try {
                    store = IndexStore.open(file);
                    storeProblem = null;
                } catch (Exception e) {
                    storeProblem = e.getMessage() == null ? e.toString() : e.getMessage();
                    plugin.getLogger().log(Level.WARNING, "The overlay cannot open the index " + file, e);
                }
                onServerThread(() -> {
                    for (ViewerSession session : sessions.values()) {
                        session.want(SnapshotJob.Kind.ANNOUNCE);
                    }
                });
            });
        } catch (RejectedExecutionException e) {
            // Stopping.
        }
    }

    private void closeStore() {
        IndexStore open = store;
        store = null;
        if (open != null) {
            try {
                open.close();
            } catch (Exception e) {
                plugin.getLogger().log(Level.WARNING, "Closing the overlay's index connection failed", e);
            }
        }
    }

    /** One line for {@code /mcwiz status}; on the server thread. */
    String report() {
        int viewers = sessions.size();
        String problem = storeProblem;
        return "channel " + OverlayProtocol.CHANNEL + " on, "
                + (viewers == 0 ? "no viewers" : viewers + (viewers == 1 ? " viewer" : " viewers")) + " connected"
                + (problem == null ? "" : "; its index is not open: " + problem);
    }

    // ---- Messages from viewers ------------------------------------------------------------------

    @Override
    public void onPluginMessageReceived(String channel, Player player, byte[] message) {
        if (!running || !OverlayProtocol.CHANNEL.equals(channel)) {
            return;
        }
        if (!plugin.getServer().isPrimaryThread()) {
            // The sessions belong to the server thread.
            byte[] copy = message.clone();
            UUID id = player.getUniqueId();
            onServerThread(() -> {
                Player online = plugin.getServer().getPlayer(id);
                if (online != null && running) {
                    receive(online, copy);
                }
            });
            return;
        }
        receive(player, message);
    }

    private void receive(Player player, byte[] message) {
        try {
            switch (OverlayProtocol.type(message)) {
                case OverlayProtocol.HELLO -> hello(player, message);
                case OverlayProtocol.REQUEST -> request(player, OverlayProtocol.readRequest(message));
                case OverlayProtocol.BYE -> sessions.remove(player.getUniqueId());
                default -> {
                    // Not for the server, or from a later protocol: dropped, as the viewer drops such messages.
                }
            }
        } catch (IOException | RuntimeException e) {
            // A message that cannot be read is dropped.
        }
    }

    private void hello(Player player, byte[] message) throws IOException {
        UUID id = player.getUniqueId();
        OverlaySettings current = settings;
        int version = OverlayProtocol.body(message).readInt();
        if (version != OverlayProtocol.VERSION) {
            // Greeted with this server's version, the viewer tells its player that the two do not match, and
            // stops asking.
            sessions.remove(id);
            foreign.add(id);
            send(player, OverlayProtocol.welcome(new OverlayProtocol.Welcome(OverlayProtocol.VERSION,
                    player.getWorld().getMinHeight(), current.maxRadius(), lastBundle)));
            return;
        }
        int asked = OverlayProtocol.readHelloRadius(message);
        foreign.remove(id);
        if (!player.hasPermission(PERMISSION)) {
            sessions.remove(id);
            // The viewer repeats its HELLO every few seconds until it is welcomed; it is told once.
            if (refused.add(id)) {
                send(player, OverlayProtocol.notice("MCwiz: you do not have the permission " + PERMISSION
                        + " to see the overlay on this server"));
            }
            return;
        }
        refused.remove(id);
        int radius = Math.max(0, Math.min(asked, current.maxRadius()));
        ViewerSession session = sessions.get(id);
        if (session == null) {
            sessions.put(id, new ViewerSession(id, radius));
            if (!player.getListeningPluginChannels().contains(OverlayProtocol.CHANNEL)) {
                plugin.getLogger().info(player.getName() + "'s viewer said HELLO but has not registered "
                        + OverlayProtocol.CHANNEL + " for receiving; what the server sends it will not arrive");
            }
        } else if (!(session.greeting() && session.radius() == radius)) {
            // A HELLO repeated while the WELCOME is on its way needs no answer of its own.
            session.hello(radius);
        }
    }

    private void request(Player player, List<OverlayProtocol.PartKey> keys) {
        UUID id = player.getUniqueId();
        ViewerSession session = sessions.get(id);
        if (session == null) {
            // A viewer that asks for masks without a session was welcomed before this plugin was reloaded, or
            // before it lost the permission: it gets a session at the largest radius, and a WELCOME.
            if (foreign.contains(id) || refused.contains(id) || !player.hasPermission(PERMISSION)) {
                return;
            }
            session = new ViewerSession(id, settings.maxRadius());
            sessions.put(id, session);
        }
        session.parts().offer(keys);
    }

    @EventHandler(priority = EventPriority.MONITOR)
    public void onQuit(PlayerQuitEvent event) {
        UUID id = event.getPlayer().getUniqueId();
        sessions.remove(id);
        refused.remove(id);
        foreign.remove(id);
    }

    // ---- Every tick, on the server thread -------------------------------------------------------

    private void tick() {
        long now = ++ticks;
        OverlaySettings current = settings;
        int refreshTicks = current.refreshSeconds() * 20;
        for (Iterator<ViewerSession> iterator = sessions.values().iterator(); iterator.hasNext(); ) {
            ViewerSession session = iterator.next();
            Player player = plugin.getServer().getPlayer(session.player());
            if (player == null || !player.isOnline()) {
                iterator.remove();
                continue;
            }
            if (now % 20 == 0 && !player.hasPermission(PERMISSION)) {
                // The permission was taken away: what the viewer shows goes with it.
                iterator.remove();
                for (byte[] message : SnapshotJob.messages(0, List.of())) {
                    send(player, message);
                }
                send(player, OverlayProtocol.notice("MCwiz: you no longer have the permission " + PERMISSION));
                continue;
            }
            Location at = player.getLocation();
            World world = player.getWorld();
            session.observe(world.getName(), at.getX(), at.getZ(), now);
            SnapshotJob.Request request = session.start(world.getName(), world.getMinHeight(), at.getX(), at.getY(),
                    at.getZ(), now, refreshTicks, current);
            if (request != null) {
                submitSnapshot(session, request);
            }
            for (List<byte[]> part : session.parts().take(current.partsPerTick())) {
                for (byte[] message : part) {
                    send(player, message);
                }
            }
            List<OverlayProtocol.PartKey> batch = session.parts().nextBatch(current.partsPerTick());
            if (!batch.isEmpty()) {
                submitRead(session, batch);
            }
        }
    }

    private boolean current(ViewerSession session) {
        return sessions.get(session.player()) == session;
    }

    private void submitSnapshot(ViewerSession session, SnapshotJob.Request request) {
        try {
            worker.execute(() -> {
                SnapshotJob.Result result;
                try {
                    result = SnapshotJob.run(store, storeProblem, request, this::bundleName);
                } catch (Throwable e) {
                    warn("Making a snapshot for a viewer failed", e);
                    onServerThread(() -> {
                        if (current(session)) {
                            session.lost();
                        }
                    });
                    return;
                }
                if (result.failure() != null) {
                    warn("Reading the index for a viewer failed: " + result.failure(), null);
                }
                onServerThread(() -> {
                    if (!current(session) || !session.finish(result)) {
                        return;
                    }
                    Player player = plugin.getServer().getPlayer(session.player());
                    if (player != null) {
                        for (byte[] message : result.messages()) {
                            send(player, message);
                        }
                    }
                });
            });
        } catch (RejectedExecutionException e) {
            session.lost();
        }
    }

    private void submitRead(ViewerSession session, List<OverlayProtocol.PartKey> keys) {
        try {
            worker.execute(() -> {
                List<List<byte[]>> answers;
                try {
                    answers = PartJob.read(store, keys);
                } catch (Throwable e) {
                    warn("Reading masks for a viewer failed", e);
                    answers = PartJob.absent(keys);
                }
                List<List<byte[]>> read = answers;
                onServerThread(() -> {
                    if (current(session)) {
                        session.parts().delivered(read);
                    }
                });
            });
        } catch (RejectedExecutionException e) {
            session.parts().lost();
        }
    }

    private void send(Player player, byte[] message) {
        // Nothing the overlay builds comes near the limit (a mask piece is at most 24 KB); this keeps it so.
        if (message.length > Messenger.MAX_MESSAGE_SIZE) {
            warn("An overlay message of " + message.length + " bytes was not sent", null);
            return;
        }
        try {
            player.sendPluginMessage(plugin, OverlayProtocol.CHANNEL, message);
        } catch (RuntimeException e) {
            warn("Sending to " + player.getName() + " on " + OverlayProtocol.CHANNEL + " failed", e);
        }
    }

    private void onServerThread(Runnable runnable) {
        if (!plugin.isEnabled()) {
            return;
        }
        try {
            plugin.getServer().getScheduler().runTask(plugin, runnable);
        } catch (IllegalPluginAccessException e) {
            // Disabled in between.
        }
    }

    // ---- On the overlay thread ------------------------------------------------------------------

    /**
     * The name of the bundle the scanner serves, "" when it serves none: scanning is off, the detector could
     * not be loaded, or its models are still being unpacked.
     */
    private String bundleName() {
        ScanService scanner = plugin.scanner();
        Path dir = bundleDir;
        if (scanner == null || scanner.problem() != null || dir == null) {
            return lastBundle = "";
        }
        Path file = dir.resolve("bundle.json");
        try {
            long modified = Files.getLastModifiedTime(file).toMillis();
            if (!file.equals(bundleFile) || modified != bundleModified) {
                bundleName = Bundle.load(dir).name;
                bundleFile = file;
                bundleModified = modified;
            }
            return lastBundle = bundleName;
        } catch (Exception e) {
            return lastBundle = "";
        }
    }

    // ---- Either thread --------------------------------------------------------------------------

    private synchronized void warn(String what, Throwable cause) {
        long now = System.currentTimeMillis();
        if (now - warnedAt < WARN_EVERY_MILLIS) {
            unwarned++;
            return;
        }
        String more = unwarned == 0 ? "" : " (" + unwarned + " more problems since the last note)";
        warnedAt = now;
        unwarned = 0;
        plugin.getLogger().log(Level.WARNING, "Overlay: " + what + more, cause);
    }
}
