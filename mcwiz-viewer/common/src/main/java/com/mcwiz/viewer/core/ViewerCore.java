package com.mcwiz.viewer.core;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.Properties;

/**
 * Everything of the viewer that does not depend on the game version, behind six calls.
 *
 * <p>A version of the mod is a thin layer that owns one of these and wires it to the game:
 * <ul>
 *   <li>the plugin channel: bytes received go to {@link #onMessage}, bytes to send come through the
 *       {@link OverlayClient.Transport} given to the constructor;</li>
 *   <li>the client tick: {@link #tick} with the player's position while a world is loaded,
 *       {@link #onDisconnect} when it is left;</li>
 *   <li>the world render, at a point where translucent geometry may be drawn: {@link #frame} gives the draw
 *       calls, which the layer issues with its own pipeline;</li>
 *   <li>a client command and two key bindings: {@link #command} and {@link #toggle}.</li>
 * </ul>
 * {@code H} is whatever the layer keeps for a mesh on the graphics card.
 */
public final class ViewerCore<H> {
    public static final String MOD_ID = "mcwiz-viewer";
    /** The root of the client command. Not {@code mcwiz}: that is the plugin's own command on the server. */
    public static final String COMMAND = "mcwizview";
    public static final String COMMAND_HELP =
            "on | off | toggle | radius <auto|blocks> | palette | status | clear | demo [off] | help";
    /** Numeric radius presets suggested by command tab-completion alongside {@code auto}. */
    public static final List<String> RADIUS_SUGGESTIONS = List.of("64", "128", "256", "512");

    private final OverlayClient client;
    private final OverlayRenderer<H> renderer = new OverlayRenderer<>();
    private final Path settingsFile;
    private double playerX;
    private double playerY;
    private double playerZ;
    private boolean clearMeshes;
    private boolean renderingSuspended;

    /**
     * @param settingsFile where the settings are kept, usually {@code <config dir>/mcwiz-viewer.properties};
     *                     null keeps nothing
     */
    public ViewerCore(OverlayClient.Transport transport, Path settingsFile) {
        this.client = new OverlayClient(transport);
        this.settingsFile = settingsFile;
        load();
    }

    public OverlayClient client() {
        return client;
    }

    /** Once a client tick while a world is loaded. */
    public void tick(double x, double y, double z) {
        playerX = x;
        playerY = y;
        playerZ = z;
        client.tick(x, y, z);
    }

    /** Once a client tick while a world is loaded, with the client's effective chunk render distance in blocks. */
    public void tick(double x, double y, double z, int chunkDistanceBlocks) {
        playerX = x;
        playerY = y;
        playerZ = z;
        client.tick(x, y, z, chunkDistanceBlocks);
    }

    public void onMessage(byte[] message) {
        client.onMessage(message);
    }

    /** The world was left. The meshes are given back at the next frame. */
    public void onDisconnect() {
        client.onDisconnect();
        resetRenderer();
    }

    /** A failed draw or upload is retried only after a clear or a change of connection. */
    public void suspendRendering() {
        renderingSuspended = true;
    }

    public boolean renderingSuspended() {
        return renderingSuspended;
    }

    private void resetRenderer() {
        renderingSuspended = false;
        clearMeshes = true;
    }

    /**
     * The draw calls of this frame, farthest first; see {@link OverlayRenderer#frame}. Call it on the thread
     * that may talk to the graphics card, also when nothing is to be drawn: it gives meshes back.
     */
    public List<OverlayRenderer.Draw<H>> frame(OverlayRenderer.Gpu<H> gpu, double camX, double camY, double camZ,
                                               float lookX, float lookY, float lookZ, int renderDistanceBlocks) {
        return frame(gpu, camX, camY, camZ, lookX, lookY, lookZ, renderDistanceBlocks, null);
    }

    /**
     * The draw calls of this frame, farthest first, with a chunk-loaded check for automatic radius mode.
     */
    public List<OverlayRenderer.Draw<H>> frame(OverlayRenderer.Gpu<H> gpu, double camX, double camY, double camZ,
                                               float lookX, float lookY, float lookZ, int renderDistanceBlocks,
                                               OverlayPart.ChunkCheck loadedChunks) {
        if (clearMeshes) {
            clearMeshes = false;
            renderer.releaseAll(gpu);
        }
        return renderer.frame(client, gpu, camX, camY, camZ, lookX, lookY, lookZ, renderDistanceBlocks, loadedChunks);
    }

    /** For the key: switches the overlay and says what it is now. */
    public String toggle() {
        client.setEnabled(!client.isEnabled());
        save();
        return "MCwiz overlay " + (client.isEnabled() ? "on" : "off");
    }

    /**
     * Runs what was typed after {@code /mcwizview} and gives the line to show the player.
     *
     * @param arguments the rest of the command, possibly empty
     */
    public String command(String arguments) {
        String[] words = arguments == null ? new String[0] : arguments.trim().split("\\s+");
        String verb = words.length == 0 || words[0].isEmpty() ? "status" : words[0].toLowerCase(Locale.ROOT);
        switch (verb) {
            case "on", "off" -> {
                client.setEnabled(verb.equals("on"));
                save();
                return "MCwiz overlay " + verb;
            }
            case "toggle" -> {
                return toggle();
            }
            case "palette" -> {
                client.colors().nextPalette();
                save();
                return "MCwiz palette " + (client.colors().paletteShift() + 1);
            }
            case "radius" -> {
                if (words.length < 2) {
                    if (client.isAutoRadius()) {
                        return "MCwiz overlay radius is auto (" + client.effectiveRadius()
                                + " blocks, following loaded chunks"
                                + serverCapClause(client.radius()) + ")";
                    }
                    return "MCwiz overlay radius is " + client.radius() + " blocks"
                            + serverCapParen(client.radius());
                }
                if (words[1].equalsIgnoreCase("auto")) {
                    client.setAutoRadius();
                    save();
                    return "MCwiz overlay radius set to auto (" + client.effectiveRadius()
                            + " blocks, following loaded chunks"
                            + serverCapClause(client.radius()) + ")";
                }
                try {
                    int radius = client.setRadius(Integer.parseInt(words[1]));
                    save();
                    return "MCwiz overlay radius set to " + radius + " blocks"
                            + serverCapParen(radius);
                } catch (NumberFormatException e) {
                    return "Expected 'auto' or a number of blocks (" + OverlayClient.MIN_RADIUS + ".."
                            + OverlayClient.MAX_RADIUS + "): " + words[1];
                }
            }
            case "clear" -> {
                if (client.isDemo()) {
                    client.startDemo(playerX, playerY, playerZ);
                } else {
                    client.clear();
                }
                resetRenderer();
                return "MCwiz overlay: masks dropped, they are asked for again";
            }
            case "demo" -> {
                if (words.length > 1 && words[1].equalsIgnoreCase("off")) {
                    client.stopDemo();
                    clearMeshes = true;
                    return "MCwiz overlay demo off";
                }
                client.setEnabled(true);
                client.startDemo(playerX, playerY, playerZ);
                clearMeshes = true;
                return "MCwiz overlay demo: a hollow sphere of one colour within 64 blocks to the east (+x), and "
                        + "4 blocks to the south-east three bars from one corner, 3 blocks along +x, 5 up, 7 along +z";
            }
            case "status" -> {
                String stats = renderer.stats();
                return client.statusText() + (renderingSuspended ? " [rendering paused, use /mcwizview clear]" : "")
                        + (stats.isEmpty() ? "" : " [" + stats + "]");
            }
            case "help", "?" -> {
                return helpText();
            }
            default -> {
                return "/" + COMMAND + " " + COMMAND_HELP;
            }
        }
    }

    /** Multi-line help shown by {@code /mcwizview help}. */
    public static String helpText() {
        return "MCwiz Viewer commands:\n"
                + "  /mcwizview on | off | toggle - show or hide the overlay\n"
                + "  /mcwizview radius auto - follow loaded chunks (default, up to server limit)\n"
                + "  /mcwizview radius <blocks> - fixed radius " + OverlayClient.MIN_RADIUS + ".."
                + OverlayClient.MAX_RADIUS + " (can exceed chunks, up to server limit)\n"
                + "  /mcwizview palette - cycle overlay colours\n"
                + "  /mcwizview status - show connection, radius, cache and render stats\n"
                + "  /mcwizview clear - drop cached masks and request them again\n"
                + "  /mcwizview demo [off] - show or hide local test geometry\n"
                + "  /mcwizview help - show this help";
    }

    private String serverCapClause(int requested) {
        return client.serverMaxRadius() < requested ? "; server allows " + client.serverMaxRadius() : "";
    }

    private String serverCapParen(int requested) {
        return client.serverMaxRadius() < requested ? " (server allows " + client.serverMaxRadius() + ")" : "";
    }

    private void load() {
        if (settingsFile == null || !Files.isRegularFile(settingsFile)) return;
        Properties properties = new Properties();
        try (InputStream in = Files.newInputStream(settingsFile)) {
            properties.load(in);
            client.setEnabled(!"false".equals(properties.getProperty("enabled")));
            String savedRadius = properties.getProperty("radius");
            if (savedRadius == null || savedRadius.trim().equalsIgnoreCase("auto")) {
                client.setAutoRadius();
            } else {
                client.setRadius(Integer.parseInt(savedRadius.trim()));
            }
            client.colors().setPaletteShift(Integer.parseInt(properties.getProperty("palette", "0")));
        } catch (IOException | NumberFormatException e) {
            // A broken settings file is as good as none.
        }
    }

    private void save() {
        if (settingsFile == null) return;
        Properties properties = new Properties();
        properties.setProperty("palette", String.valueOf(client.colors().paletteShift()));
        properties.setProperty("enabled", String.valueOf(client.isEnabled()));
        properties.setProperty("radius", client.isAutoRadius() ? "auto" : String.valueOf(client.radius()));
        try {
            Files.createDirectories(settingsFile.getParent());
            try (OutputStream out = Files.newOutputStream(settingsFile)) {
                properties.store(out, "MCwiz viewer");
            }
        } catch (IOException e) {
            // The setting holds for this session.
        }
    }
}
