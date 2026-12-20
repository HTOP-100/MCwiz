package com.mcwiz.labeler.dev;

import com.mcwiz.labeler.MCwizLabelerClient;
import com.mcwiz.labeler.proposals.ProposalMaskClient;
import com.mcwiz.labeler.proposals.ProposalMaskHologramRenderer;
import com.mojang.blaze3d.systems.RenderSystem;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderEvents;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import net.minecraft.client.player.LocalPlayer;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * A scripted look at the proposal overlay, for checking a rendering change with nobody at the keyboard.
 *
 * <p>It does nothing unless the environment variable {@code MCWIZ_BENCH} names an output directory. With it set,
 * the client turns the proposal overlay on as soon as it is in a world, waits until the masks around the player
 * have arrived, then stands still, flies straight ahead, turns once round on the spot, and rests, timing every
 * frame. Last it turns the overlay off and times that too, which is the frame rate the game has here without the
 * overlay: compare it with the rest before it, at the same place looking the same way. It writes
 * {@code bench.json} and screenshots into the directory and closes the game. Where the player stands is up to the
 * server: teleport it there while the masks load. Keys pressed in the window during a run spoil it.
 */
public final class RenderBench {
    private static final String ENV = "MCWIZ_BENCH";
    private static final long SECOND = 1_000_000_000L;
    /** Masks count as loaded once nothing has been pending for this long. */
    private static final long SETTLE_NANOS = 4 * SECOND;
    private static final long MIN_LOAD_NANOS = 15 * SECOND;
    private static final long MAX_LOAD_NANOS = 90 * SECOND;
    private static final double FLY_BLOCKS_PER_TICK = 0.5;
    private static final float TURN_DEGREES_PER_TICK = 3.0f;

    private enum Phase {
        WAIT_WORLD(0), LOAD(0), STILL(8), MOVE(12), TURN(6), REST(6), OFF(6), DONE(2);

        private boolean timed() {
            return this == STILL || this == MOVE || this == TURN || this == REST || this == OFF;
        }

        private final long nanos;

        Phase(int seconds) {
            this.nanos = seconds * SECOND;
        }
    }

    private static File outDir;
    private static Phase phase = Phase.WAIT_WORLD;
    private static long phaseStart;
    private static long lastPending;
    private static long lastFrame;
    private static long[] frames = new long[4096];
    private static int frameCount;
    private static long overlayNanos;
    private static int maskRevision;
    private static final List<String> results = new ArrayList<>();

    public static void register() {
        String out = System.getenv(ENV);
        if (out == null || out.isBlank()) return;
        outDir = new File(out);
        if (!outDir.isDirectory() && !outDir.mkdirs()) {
            MCwizLabelerClient.LOGGER.error("Render bench: cannot create {}", outDir);
            return;
        }
        MCwizLabelerClient.LOGGER.info("Render bench on, writing to {}", outDir);
        ClientTickEvents.END_CLIENT_TICK.register(RenderBench::tick);
        WorldRenderEvents.END_MAIN.register(context -> frame());
    }

    private static void frame() {
        long now = System.nanoTime();
        if (lastFrame != 0 && phase.timed()) {
            if (frameCount == frames.length) {
                frames = Arrays.copyOf(frames, frames.length * 2);
            }
            frames[frameCount++] = now - lastFrame;
            overlayNanos += ProposalMaskHologramRenderer.lastRenderNanos();
        }
        lastFrame = now;
    }

    private static void tick(Minecraft client) {
        LocalPlayer player = client.player;
        if (client.level == null || player == null) return;
        long now = System.nanoTime();

        if (phase == Phase.WAIT_WORLD) {
            ProposalMaskClient.setEnabled(true);
            client.options.hideGui = true;
            enter(Phase.LOAD, now);
            lastPending = now;
        }
        if (phase != Phase.DONE && !player.getAbilities().flying) {
            player.getAbilities().flying = true;
            player.onUpdateAbilities();
        }

        switch (phase) {
            case LOAD -> {
                if (ProposalMaskClient.pendingCount() > 0 || ProposalMaskClient.loadedCount() == 0) {
                    lastPending = now;
                }
                long waited = now - phaseStart;
                boolean settled = waited >= MIN_LOAD_NANOS && now - lastPending >= SETTLE_NANOS;
                if (settled || waited >= MAX_LOAD_NANOS) {
                    enter(Phase.STILL, now);
                }
            }
            case STILL -> {
                if (now - phaseStart >= phase.nanos) {
                    finish(client, now, Phase.MOVE);
                }
            }
            case MOVE -> {
                double yaw = Math.toRadians(player.getYRot());
                player.setDeltaMovement(-Math.sin(yaw) * FLY_BLOCKS_PER_TICK, 0.0, Math.cos(yaw) * FLY_BLOCKS_PER_TICK);
                if (now - phaseStart >= phase.nanos) {
                    player.setDeltaMovement(0.0, 0.0, 0.0);
                    finish(client, now, Phase.TURN);
                }
            }
            case TURN -> {
                player.setYRot(player.getYRot() + TURN_DEGREES_PER_TICK);
                if (now - phaseStart >= phase.nanos) {
                    finish(client, now, Phase.REST);
                }
            }
            case REST -> {
                if (now - phaseStart >= phase.nanos) {
                    finish(client, now, Phase.OFF);
                    ProposalMaskClient.setEnabled(false);
                }
            }
            case OFF -> {
                if (now - phaseStart >= phase.nanos) {
                    finish(client, now, Phase.DONE);
                    write(client);
                }
            }
            case DONE -> {
                // Leave the screenshots time to reach the disk.
                if (now - phaseStart >= phase.nanos) {
                    client.stop();
                }
            }
            default -> {
            }
        }
    }

    private static void enter(Phase next, long now) {
        phase = next;
        phaseStart = now;
        frameCount = 0;
        overlayNanos = 0;
        maskRevision = ProposalMaskClient.revision();
    }

    private static void finish(Minecraft client, long now, Phase next) {
        String name = phase.name().toLowerCase(Locale.ROOT);
        long[] sorted = Arrays.copyOf(frames, frameCount);
        Arrays.sort(sorted);
        long total = 0;
        for (long value : sorted) {
            total += value;
        }
        LocalPlayer player = client.player;
        results.add(String.format(Locale.ROOT,
                "{\"phase\": \"%s\", \"frames\": %d, \"fps\": %.1f, \"median_ms\": %.2f, \"p99_ms\": %.2f, "
                        + "\"max_ms\": %.2f, \"overlay_cpu_ms\": %.3f, \"x\": %.1f, \"y\": %.1f, \"z\": %.1f, "
                        + "\"mask_set_changes\": %d, "
                        + "\"status\": \"%s\"}",
                name,
                frameCount,
                total == 0 ? 0.0 : frameCount * 1e9 / total,
                millis(sorted, 0.5),
                millis(sorted, 0.99),
                millis(sorted, 1.0),
                frameCount == 0 ? 0.0 : overlayNanos / 1e6 / frameCount,
                player == null ? 0.0 : player.getX(),
                player == null ? 0.0 : player.getY(),
                player == null ? 0.0 : player.getZ(),
                ProposalMaskClient.revision() - maskRevision,
                ProposalMaskClient.statusText().replace("\"", "'")));
        Screenshot.grab(outDir, name + ".png", client.getMainRenderTarget(), 1, message -> { });
        enter(next, now);
    }

    private static double millis(long[] sorted, double quantile) {
        if (sorted.length == 0) return 0.0;
        int index = (int) Math.min(sorted.length - 1, Math.round(quantile * (sorted.length - 1)));
        return sorted[index] / 1e6;
    }

    private static void write(Minecraft client) {
        String json = "{\n  \"gpu\": \"" + RenderSystem.getDevice().getRenderer().replace("\"", "'") + "\",\n"
                + "  \"window\": \"" + client.getWindow().getWidth() + "x" + client.getWindow().getHeight() + "\",\n"
                + "  \"phases\": [\n    " + String.join(",\n    ", results) + "\n  ]\n}\n";
        try {
            Files.writeString(new File(outDir, "bench.json").toPath(), json, StandardCharsets.UTF_8);
        } catch (IOException e) {
            MCwizLabelerClient.LOGGER.error("Render bench: cannot write the result", e);
        }
    }

    private RenderBench() {
    }
}
