package com.mcwiz.labeler.proposals;

import com.mcwiz.labeler.MCwizLabelerClient;
import com.mcwiz.labeler.proposals.ProposalMaskClient.ProposalMask;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.Minecraft;
import org.lwjgl.glfw.GLFW;

import java.io.InputStream;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.FutureTask;

/** Render-thread state owned by the open replay, not by its transient network connections. */
public final class ReplayOverlay {
    private static boolean available = FabricLoader.getInstance().isModLoaded("replaymod");
    private static Bridge bridge;
    private static Object file;
    private static FutureTask<List<ProposalMask>> loading;
    private static List<ProposalMask> masks = List.of();
    private static boolean visible = true;
    private static boolean keyDown;
    private static boolean paletteKeyDown;
    private static int paletteShift;
    private static boolean controlsLocked;

    static int paletteShift() {
        return paletteShift;
    }

    public static boolean active() {
        return file != null;
    }

    public static void setVisible(boolean value) {
        visible = value;
    }

    public static void setPaletteShift(int shift) {
        paletteShift = shift;
    }

    public static void setControlsLocked(boolean locked) {
        controlsLocked = locked;
    }

    public static int maskCount() {
        return masks.size();
    }

    /** Block until the active replay's recorded masks finish loading. Used before offline rendering. */
    public static void ensureLoaded() {
        frame();
        FutureTask<List<ProposalMask>> pending = loading;
        if (pending == null) return;
        try {
            masks = pending.get();
            loading = null;
            MCwizLabelerClient.LOGGER.info("Loaded {} replay masks synchronously.", masks.size());
        } catch (ExecutionException e) {
            loading = null;
            MCwizLabelerClient.LOGGER.warn("Could not read the recorded MCwiz masks", e.getCause());
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    static List<ProposalMask> masks() {
        return masks;
    }

    static boolean visible() {
        return visible;
    }

    public static void frame() {
        if (!available) return;
        try {
            if (bridge == null) bridge = new Bridge();
            Object current = bridge.currentFile();
            if (current != file) switchFile(current);
            if (file == null) return;
            if (!controlsLocked) {
                // ReplayMod can own the keyboard and pause client ticks while the camera still renders.
                long window = Minecraft.getInstance().getWindow().handle();
                boolean pressed = GLFW.glfwGetKey(window, GLFW.GLFW_KEY_F8) == GLFW.GLFW_PRESS;
                if (pressed && !keyDown) {
                    visible = !visible;
                    MCwizLabelerClient.LOGGER.info("Replay masks {}", visible ? "on" : "off");
                }
                keyDown = pressed;
                boolean rotate = GLFW.glfwGetKey(window, GLFW.GLFW_KEY_F9) == GLFW.GLFW_PRESS;
                if (rotate && !paletteKeyDown) {
                    paletteShift = ProposalColorAllocator.nextPalette(paletteShift);
                }
                paletteKeyDown = rotate;
            }
            if (loading != null && loading.isDone()) {
                FutureTask<List<ProposalMask>> done = loading;
                loading = null;
                masks = done.get();
                MCwizLabelerClient.LOGGER.info("Loaded {} replay masks. F8 toggles masks, F9 changes colours.", masks.size());
            }
        } catch (ExecutionException e) {
            MCwizLabelerClient.LOGGER.warn("Could not read the recorded MCwiz masks", e.getCause());
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } catch (ReflectiveOperationException | LinkageError | RuntimeException e) {
            available = false;
            switchFile(null);
            MCwizLabelerClient.LOGGER.warn("ReplayMod integration unavailable", e);
        }
    }

    private static void switchFile(Object current) {
        if (loading != null) loading.cancel(true);
        loading = null;
        masks = List.of();
        file = current;
        keyDown = false;
        paletteKeyDown = false;
        paletteShift = 0;
        ProposalMaskHologramRenderer.invalidate();
        ProposalColorAllocator.reset();
        if (current == null) return;
        loading = new FutureTask<>(() -> {
            try (InputStream stream = bridge.recording(current)) {
                return stream == null ? List.of() : RecordedMasks.read(stream);
            }
        });
        Thread reader = new Thread(loading, "MCwiz replay masks");
        reader.setDaemon(true);
        reader.start();
    }

    /** Keep ReplayMod optional. Read a separate archive stream without seeking the playing one. */
    private static final class Bridge {
        private final Field instance;
        private final Method handler, replayFile, entry, orNull;

        Bridge() throws ReflectiveOperationException {
            Class<?> replay = Class.forName("com.replaymod.replay.ReplayModReplay");
            instance = replay.getField("instance");
            handler = replay.getMethod("getReplayHandler");
            replayFile = handler.getReturnType().getMethod("getReplayFile");
            entry = replayFile.getReturnType().getMethod("get", String.class);
            orNull = entry.getReturnType().getMethod("orNull");
        }

        Object currentFile() throws ReflectiveOperationException {
            Object mod = instance.get(null);
            Object active = mod == null ? null : handler.invoke(mod);
            return active == null ? null : replayFile.invoke(active);
        }

        InputStream recording(Object current) throws ReflectiveOperationException {
            return (InputStream) orNull.invoke(entry.invoke(current, "recording.tmcpr"));
        }
    }

    private ReplayOverlay() {}
}
