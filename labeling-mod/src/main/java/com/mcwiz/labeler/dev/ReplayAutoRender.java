package com.mcwiz.labeler.dev;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mcwiz.labeler.MCwizLabelerClient;
import com.mcwiz.labeler.proposals.ProposalMaskHologramRenderer;
import com.mcwiz.labeler.proposals.ReplayOverlay;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderEvents;
import net.minecraft.client.Minecraft;

import java.io.File;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Env-gated hook ({@code MCWIZ_REPLAY_RENDER}) that runs ReplayMod's built-in {@code VideoRenderer}
 * on one or more saved camera paths, with synchronous MCwiz mask baking and optional frame-exact mask toggle.
 * Does nothing when the environment variable is unset.
 */
public final class ReplayAutoRender {
    private static final String ENV = "MCWIZ_REPLAY_RENDER";
    private static final String DEFAULT_ARGS =
            "-y -f rawvideo -pix_fmt bgra -s %WIDTH%x%HEIGHT% -r %FPS% -i - %FILTERS%"
                    + "-an -c:v libx264 -preset medium -crf 14 -pix_fmt yuv420p "
                    + "-colorspace bt709 -color_trc bt709 -color_primaries bt709 -movflags +faststart \"%FILENAME%\"";

    private static Path configPath;
    private static boolean deleteTriggerOnStart;
    private static boolean started;
    private static int readyTicks;

    // Active render-pass state polled on START_MAIN before ReplayOverlay.frame() / mask rendering.
    private static volatile Object activeRenderer;
    private static volatile Method getFramesDoneMethod;
    private static volatile String activeMaskMode = "on";
    private static volatile int activeToggleFrame = -1;

    public static void register() {
        String value = System.getenv(ENV);
        if (value != null && !value.isBlank()) {
            configPath = Path.of(value.trim());
        } else {
            Path trigger = Minecraft.getInstance().gameDirectory.toPath().resolve("mcwiz-replay-render.json");
            if (Files.isRegularFile(trigger)) {
                configPath = trigger;
                deleteTriggerOnStart = true;
            }
        }
        if (configPath == null) return;
        MCwizLabelerClient.LOGGER.info("MCwiz ReplayAutoRender armed with config {}", configPath);
        ClientTickEvents.END_CLIENT_TICK.register(ReplayAutoRender::onTick);
        WorldRenderEvents.START_MAIN.register(context -> updateMaskForFrame());
    }

    private static void updateMaskForFrame() {
        Object renderer = activeRenderer;
        Method framesDone = getFramesDoneMethod;
        if (renderer == null || framesDone == null) return;
        try {
            if ("toggle".equalsIgnoreCase(activeMaskMode)) {
                int done = (Integer) framesDone.invoke(renderer);
                ReplayOverlay.setVisible(done >= activeToggleFrame);
            } else if ("off".equalsIgnoreCase(activeMaskMode)) {
                ReplayOverlay.setVisible(false);
            } else {
                ReplayOverlay.setVisible(true);
            }
        } catch (ReflectiveOperationException e) {
            MCwizLabelerClient.LOGGER.warn("ReplayAutoRender frame poll failed", e);
        }
    }

    private static void onTick(Minecraft client) {
        if (started) return;
        if (client.screen == null) return;
        readyTicks++;
        if (readyTicks < 30) return;
        started = true;
        client.execute(() -> runBatch(client));
    }

    private static void runBatch(Minecraft client) {
        Path resultPath = configPath.resolveSibling("render_result.json");
        List<Map<String, Object>> jobResults = new ArrayList<>();
        String topError = null;
        Object replayHandler = null;
        Path openReplayPath = null;

        try {
            String rawConfig = Files.readString(configPath, StandardCharsets.UTF_8);
            if (deleteTriggerOnStart) {
                Files.deleteIfExists(configPath);
            }
            JsonObject root = JsonParser.parseString(rawConfig).getAsJsonObject();
            if (root.has("result")) {
                resultPath = Path.of(root.get("result").getAsString());
            }
            String defaultFfmpeg = root.has("ffmpeg") ? root.get("ffmpeg").getAsString() : "ffmpeg";
            String defaultArgs = root.has("args") ? root.get("args").getAsString() : DEFAULT_ARGS;
            int defaultWidth = root.has("width") ? root.get("width").getAsInt() : 1920;
            int defaultHeight = root.has("height") ? root.get("height").getAsInt() : 1080;
            int defaultFps = root.has("fps") ? root.get("fps").getAsInt() : 60;
            int defaultBitrate = root.has("bitrate") ? root.get("bitrate").getAsInt() : 40_000_000;

            JsonArray jobs = root.getAsJsonArray("jobs");
            Class<?> replayModReplayCls = Class.forName("com.replaymod.replay.ReplayModReplay");
            Object replayMod = replayModReplayCls.getField("instance").get(null);
            Object core = replayModReplayCls.getMethod("getCore").invoke(replayMod);
            Field filesField = core.getClass().getField("files");
            Object filesService = filesField.get(core);
            Method openFileMethod = filesService.getClass().getMethod("open", Path.class);
            Object foldersService = core.getClass().getField("folders").get(core);
            Path replayFolder = (Path) foldersService.getClass().getMethod("getReplayFolder").invoke(foldersService);
            MCwizLabelerClient.LOGGER.info("ReplayAutoRender replayFolder={} abs={}", replayFolder, replayFolder.toAbsolutePath());

            Class<?> replayFileCls = Class.forName("com.replaymod.replaystudio.replay.ReplayFile");
            Method startReplayMethod = replayModReplayCls.getMethod("startReplay", replayFileCls, boolean.class, boolean.class);
            Class<?> pathingRegistryCls = Class.forName("com.replaymod.replaystudio.pathing.PathingRegistry");
            Class<?> spTimelineCls = Class.forName("com.replaymod.simplepathing.SPTimeline");
            Method getTimelinesMethod = replayFileCls.getMethod("getTimelines", pathingRegistryCls);

            Class<?> renderSettingsCls = Class.forName("com.replaymod.render.RenderSettings");
            Class<?> renderMethodCls = Class.forName("com.replaymod.render.RenderSettings$RenderMethod");
            Class<?> encodingPresetCls = Class.forName("com.replaymod.render.RenderSettings$EncodingPreset");
            Class<?> antiAliasingCls = Class.forName("com.replaymod.render.RenderSettings$AntiAliasing");
            Class<?> readableColorCls = Class.forName("com.replaymod.lib.de.johni0702.minecraft.gui.utils.lwjgl.ReadableColor");
            Constructor<?> settingsCtor = renderSettingsCls.getConstructor(
                    renderMethodCls, encodingPresetCls,
                    int.class, int.class, int.class, int.class,
                    File.class,
                    boolean.class, boolean.class, boolean.class, boolean.class, boolean.class,
                    readableColorCls,
                    int.class, int.class,
                    boolean.class, boolean.class, boolean.class,
                    antiAliasingCls,
                    String.class, String.class, boolean.class
            );

            Object renderMethodDefault = enumConst(renderMethodCls, "DEFAULT");
            Object presetMp4Custom = enumConst(encodingPresetCls, "MP4_CUSTOM");
            Object aaNone = enumConst(antiAliasingCls, "NONE");

            Class<?> replayHandlerCls = Class.forName("com.replaymod.replay.ReplayHandler");
            Class<?> timelineCls = Class.forName("com.replaymod.replaystudio.pathing.path.Timeline");
            Class<?> videoRendererCls = Class.forName("com.replaymod.render.rendering.VideoRenderer");
            Constructor<?> videoRendererCtor = videoRendererCls.getConstructor(renderSettingsCls, replayHandlerCls, timelineCls);
            Method renderVideoMethod = videoRendererCls.getMethod("renderVideo");
            Method framesDoneMethod = videoRendererCls.getMethod("getFramesDone");
            Method totalFramesMethod = videoRendererCls.getMethod("getTotalFrames");
            Method getReplayFileMethod = replayHandlerCls.getMethod("getReplayFile");
            Method getReplaySenderMethod = replayHandlerCls.getMethod("getReplaySender");
            Method getReplayDurationMethod = replayHandlerCls.getMethod("getReplayDuration");
            Method endReplayMethod = replayHandlerCls.getMethod("endReplay");

            ReplayOverlay.setControlsLocked(true);
            ProposalMaskHologramRenderer.setSyncMeshing(true);

            for (JsonElement elem : jobs) {
                JsonObject job = elem.getAsJsonObject();
                Map<String, Object> rec = new LinkedHashMap<>();
                long t0 = System.nanoTime();
                try {
                    String replaySpec = job.get("replay").getAsString();
                    Path replayPath = Path.of(replaySpec);
                    if (!replayPath.isAbsolute()) {
                        replayPath = replayFolder.resolve(replaySpec);
                    } else if (Files.isRegularFile(replayFolder.resolve(replayPath.getFileName()))) {
                        replayPath = replayFolder.resolve(replayPath.getFileName());
                    }
                    String preset = job.has("preset") ? job.get("preset").getAsString() : "";
                    File outputFile = new File(job.get("output").getAsString());
                    if (outputFile.getParentFile() != null) {
                        outputFile.getParentFile().mkdirs();
                    }
                    int width = job.has("width") ? job.get("width").getAsInt() : defaultWidth;
                    int height = job.has("height") ? job.get("height").getAsInt() : defaultHeight;
                    int fps = job.has("fps") ? job.get("fps").getAsInt() : defaultFps;
                    String ffmpeg = job.has("ffmpeg") ? job.get("ffmpeg").getAsString() : defaultFfmpeg;
                    String args = job.has("args") ? job.get("args").getAsString() : defaultArgs;
                    String maskMode = job.has("masks") ? job.get("masks").getAsString() : "on";
                    double toggleSec = job.has("toggle_sec") ? job.get("toggle_sec").getAsDouble() : 3.0;
                    int paletteShift = job.has("palette_shift") ? job.get("palette_shift").getAsInt() : 0;
                    boolean fullbright = job.has("fullbright") && job.get("fullbright").getAsBoolean();

                    rec.put("replay", replayPath.toString());
                    rec.put("preset", preset);
                    rec.put("output", outputFile.getAbsolutePath());
                    rec.put("masks", maskMode);

                    if (replayHandler == null || !replayPath.equals(openReplayPath)) {
                        if (replayHandler != null) {
                            endReplayMethod.invoke(replayHandler);
                            replayHandler = null;
                            openReplayPath = null;
                        }
                        MCwizLabelerClient.LOGGER.info("ReplayAutoRender opening {}", replayPath);
                        Object rf = openFileMethod.invoke(filesService, replayPath);
                        replayHandler = startReplayMethod.invoke(replayMod, rf, false, false);
                        openReplayPath = replayPath;

                        Object sender = getReplaySenderMethod.invoke(replayHandler);
                        Method sendPacketsTill = sender.getClass().getMethod("sendPacketsTill", int.class);
                        int duration = (Integer) getReplayDurationMethod.invoke(replayHandler);
                        int t = 1000;
                        while (client.level == null && t < duration) {
                            sendPacketsTill.invoke(sender, t);
                            t += 1000;
                        }
                        if (client.level == null) {
                            throw new IllegalStateException("World did not load for replay " + replayPath);
                        }
                        ReplayOverlay.ensureLoaded();
                    }

                    Object activeReplayFile = getReplayFileMethod.invoke(replayHandler);
                    Object registry = spTimelineCls.getConstructor().newInstance();
                    @SuppressWarnings("unchecked")
                    Map<String, Object> timelines = (Map<String, Object>) getTimelinesMethod.invoke(activeReplayFile, registry);
                    Object timeline = timelines.get(preset);
                    if (timeline == null) {
                        throw new IllegalArgumentException("Preset not found: '" + preset + "', available: " + timelines.keySet());
                    }

                    Object settings = settingsCtor.newInstance(
                            renderMethodDefault, presetMp4Custom,
                            width, height, fps, defaultBitrate,
                            outputFile,
                            false, false, false, false, false,
                            null,
                            360, 180,
                            false, false, false,
                            aaNone,
                            ffmpeg, args, false
                    );

                    ReplayOverlay.setPaletteShift(paletteShift);
                    setFullBrightness(fullbright);
                    activeMaskMode = maskMode;
                    activeToggleFrame = (int) Math.round(toggleSec * fps);
                    ReplayOverlay.setVisible("on".equalsIgnoreCase(maskMode));

                    Object renderer = videoRendererCtor.newInstance(settings, replayHandler, timeline);
                    activeRenderer = renderer;
                    getFramesDoneMethod = framesDoneMethod;

                    MCwizLabelerClient.LOGGER.info(
                            "ReplayAutoRender starting preset='{}' -> {} ({}x{} @{}fps, masks={}, loadedMasks={})",
                            preset, outputFile, width, height, fps, maskMode, ReplayOverlay.maskCount());
                    boolean ok = (Boolean) renderVideoMethod.invoke(renderer);
                    int done = (Integer) framesDoneMethod.invoke(renderer);
                    int total = (Integer) totalFramesMethod.invoke(renderer);

                    rec.put("ok", ok);
                    rec.put("frames_done", done);
                    rec.put("total_frames", total);
                    rec.put("masks_loaded", ReplayOverlay.maskCount());
                    rec.put("output_bytes", outputFile.exists() ? outputFile.length() : 0L);
                    rec.put("elapsed_sec", Math.round((System.nanoTime() - t0) / 1e7) / 100.0);
                    MCwizLabelerClient.LOGGER.info("ReplayAutoRender finished preset='{}' ok={} frames={}/{} bytes={}",
                            preset, ok, done, total, rec.get("output_bytes"));
                } catch (Throwable t) {
                    Throwable cause = t.getCause() != null ? t.getCause() : t;
                    MCwizLabelerClient.LOGGER.error("ReplayAutoRender job failed", cause);
                    rec.put("ok", false);
                    rec.put("error", cause.toString());
                } finally {
                    activeRenderer = null;
                    getFramesDoneMethod = null;
                }
                jobResults.add(rec);
            }

            if (replayHandler != null) {
                endReplayMethod.invoke(replayHandler);
                replayHandler = null;
            }
        } catch (Throwable t) {
            Throwable cause = t.getCause() != null ? t.getCause() : t;
            topError = cause.toString();
            MCwizLabelerClient.LOGGER.error("ReplayAutoRender batch failed", cause);
        } finally {
            activeRenderer = null;
            getFramesDoneMethod = null;
            setFullBrightness(false);
            ProposalMaskHologramRenderer.setSyncMeshing(false);
            ReplayOverlay.setControlsLocked(false);
            try {
                Map<String, Object> summary = new LinkedHashMap<>();
                if (topError != null) summary.put("error", topError);
                summary.put("jobs", jobResults);
                if (resultPath.getParent() != null) Files.createDirectories(resultPath.getParent());
                Gson gson = new GsonBuilder().setPrettyPrinting().create();
                Files.writeString(resultPath, gson.toJson(summary), StandardCharsets.UTF_8);
            } catch (Exception e) {
                MCwizLabelerClient.LOGGER.error("ReplayAutoRender could not write result json", e);
            }
            client.stop();
        }
    }

    private static void setFullBrightness(boolean enabled) {
        try {
            Class<?> extrasCls = Class.forName("com.replaymod.extras.ReplayModExtras");
            Object extras = extrasCls.getField("instance").get(null);
            if (extras == null) return;
            Class<?> fbCls = Class.forName("com.replaymod.extras.FullBrightness");
            Object opt = extrasCls.getMethod("get", Class.class).invoke(extras, fbCls);
            if (opt instanceof java.util.Optional<?> optional && optional.isPresent()) {
                Field activeField = fbCls.getDeclaredField("active");
                activeField.setAccessible(true);
                activeField.setBoolean(optional.get(), enabled);
                MCwizLabelerClient.LOGGER.info("ReplayAutoRender fullBrightness={}", enabled);
            }
        } catch (Throwable t) {
            MCwizLabelerClient.LOGGER.warn("ReplayAutoRender could not set FullBrightness", t);
        }
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private static Object enumConst(Class<?> enumCls, String name) {
        return Enum.valueOf((Class<? extends Enum>) enumCls, name);
    }

    private ReplayAutoRender() {}
}
