package com.mcwiz.bukkit;

import com.mcwiz.index.IndexStore;
import com.mcwiz.query.Materials;
import org.bukkit.command.CommandSender;
import org.bukkit.command.PluginCommand;
import org.bukkit.plugin.java.JavaPlugin;

import java.nio.file.Path;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;
import java.util.logging.Level;

/**
 * MCwiz for a server: looks builds up in the index of what the detector found.
 *
 * <p>The server thread never touches the index. Everything that reads or writes the database goes
 * through {@link #ask}, which runs it on one background thread and brings the answer back to the
 * server thread.
 */
public final class McwizPlugin extends JavaPlugin {
    private ExecutorService indexThread;
    private volatile IndexStore index;
    private volatile String indexError;
    private Materials materials;
    private Highlighter highlighter;
    private Inspector inspector;
    private ScanService scanner;
    private LogService blockLog;
    private OverlayService overlay;

    @Override
    public void onEnable() {
        saveDefaultConfig();
        try {
            materials = Materials.load();
        } catch (Exception e) {
            getLogger().log(Level.SEVERE, "Cannot read the block table; disabling", e);
            getServer().getPluginManager().disablePlugin(this);
            return;
        }
        indexThread = Executors.newSingleThreadExecutor(runnable -> {
            Thread thread = new Thread(runnable, "MCwiz-index");
            thread.setDaemon(true);
            thread.setPriority(Thread.NORM_PRIORITY - 1);
            return thread;
        });
        highlighter = new Highlighter(this);
        inspector = new Inspector(this);
        getServer().getPluginManager().registerEvents(inspector, this);

        McwizCommand command = new McwizCommand(this);
        PluginCommand registered = getCommand("mcwiz");
        if (registered != null) {
            registered.setExecutor(command);
            registered.setTabCompleter(command);
        }
        openIndex();
        if (getConfig().getBoolean("scan.enabled", true)) {
            // The scanner has an index connection of its own, so the index must exist before it
            // starts: the opening above is first in line on the index thread.
            LiveChunks live = new LiveChunks(this);
            live.start(getConfig().getInt("scan.snapshots-per-tick", 8));
            scanner = new ScanService(this, live);
            getServer().getPluginManager().registerEvents(new ChangeListener(scanner), this);
            Path file = getDataFolder().toPath().resolve(getConfig().getString("index-file", "index.db"));
            indexThread.execute(() -> getServer().getScheduler().runTask(this, () -> scanner.start(file)));
        }
        org.bukkit.plugin.Plugin coreProtect = getServer().getPluginManager().getPlugin("CoreProtect");
        if (coreProtect != null && !coreProtect.isEnabled()) {
            // It turns itself off on a game version it does not know, and its classes go with it.
            getLogger().info("CoreProtect is installed but not running; MCwiz goes on without a block log");
        } else if (coreProtect != null && getConfig().getBoolean("block-log.enabled", true)) {
            // CoreProtect is optional. Its classes are named in one class, loaded only here.
            try {
                BlockLog log = CoreProtectLog.find(this);
                if (log != null) {
                    blockLog = new LogService(this, log, scanner);
                    Path file = getDataFolder().toPath().resolve(getConfig().getString("index-file", "index.db"));
                    indexThread.execute(() -> getServer().getScheduler().runTask(this, () -> blockLog.start(file)));
                }
            } catch (Throwable e) {
                getLogger().warning("CoreProtect is installed but could not be used (" + e + "); MCwiz goes on without a block log");
            }
        }
        if (getConfig().getBoolean("overlay.enabled", true)) {
            // The overlay has an index connection of its own too, opened once the index exists.
            try {
                OverlayService viewers = new OverlayService(this);
                viewers.start();
                overlay = viewers;
                Path file = getDataFolder().toPath().resolve(getConfig().getString("index-file", "index.db"));
                indexThread.execute(() -> viewers.open(file));
            } catch (RuntimeException e) {
                getLogger().log(Level.WARNING, "The overlay channel could not be opened; MCwiz goes on without it", e);
            }
        }
    }

    @Override
    public void onDisable() {
        if (overlay != null) {
            overlay.stop();
            overlay = null;
        }
        if (highlighter != null) {
            highlighter.stopAll();
        }
        if (blockLog != null) {
            blockLog.stop();
        }
        if (scanner != null) {
            scanner.stop();
        }
        if (indexThread != null) {
            indexThread.shutdown();
            try {
                if (!indexThread.awaitTermination(10, TimeUnit.SECONDS)) {
                    getLogger().warning("The index was still busy after 10 seconds; closing it anyway");
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        closeIndex();
    }

    /** Opens the index named in the config, in the background; lookups wait in line behind it. */
    void openIndex() {
        Path file = getDataFolder().toPath().resolve(getConfig().getString("index-file", "index.db"));
        indexThread.execute(() -> {
            closeIndex();
            try {
                index = IndexStore.open(file);
                indexError = null;
                int objects = 0;
                for (IndexStore.WorldStats world : index.worlds()) {
                    objects += world.objects();
                }
                getLogger().info("Index " + file.getFileName() + ": " + objects + " builds");
            } catch (Exception e) {
                indexError = e.getMessage();
                getLogger().log(Level.SEVERE, "Cannot open the index " + file, e);
            }
        });
        OverlayService viewers = overlay;
        if (viewers != null) {
            // A reload: the overlay reads its settings again and reopens its connection after the one above,
            // since the file may have been replaced.
            viewers.readSettings();
            indexThread.execute(() -> viewers.open(file));
        }
    }

    private void closeIndex() {
        IndexStore open = index;
        index = null;
        if (open != null) {
            try {
                open.close();
            } catch (Exception e) {
                getLogger().log(Level.WARNING, "Closing the index failed", e);
            }
        }
    }

    Materials materials() {
        return materials;
    }

    Highlighter highlighter() {
        return highlighter;
    }

    Inspector inspector() {
        return inspector;
    }

    /** What is done with the server's block log, or null when it has none. */
    LogService blockLog() {
        return blockLog;
    }

    /** The scanner, or null when the config turns it off. */
    ScanService scanner() {
        return scanner;
    }

    /** The overlay channel for the viewer mod, or null when the config turns it off. */
    OverlayService overlay() {
        return overlay;
    }

    /** A piece of work on the index; it may fail with a message for the person who asked. */
    interface IndexWork<T> {
        T run(IndexStore index) throws Exception;
    }

    /**
     * Runs work on the index thread and hands its result to {@code then} on the server thread.
     * A failure is told to the sender instead: a user error as it is, anything else with a note
     * in the log.
     */
    <T> void ask(CommandSender sender, IndexWork<T> work, Consumer<T> then) {
        Callable<Void> task = () -> {
            IndexStore open = index;
            if (open == null) {
                reply(sender, () -> sender.sendMessage(Messages.error(
                        "The index is not open" + (indexError == null ? " yet." : ": " + indexError))));
                return null;
            }
            try {
                T result = work.run(open);
                reply(sender, () -> then.accept(result));
            } catch (IllegalArgumentException e) {
                reply(sender, () -> sender.sendMessage(Messages.error(e.getMessage())));
            } catch (Exception e) {
                getLogger().log(Level.WARNING, "Index work failed", e);
                reply(sender, () -> sender.sendMessage(Messages.error("That failed: " + e.getMessage())));
            }
            return null;
        };
        try {
            indexThread.submit(task);
        } catch (RejectedExecutionException e) {
            sender.sendMessage(Messages.error("The plugin is shutting down."));
        }
    }

    private void reply(CommandSender sender, Runnable onServerThread) {
        if (!isEnabled()) {
            return;
        }
        getServer().getScheduler().runTask(this, onServerThread);
    }
}
