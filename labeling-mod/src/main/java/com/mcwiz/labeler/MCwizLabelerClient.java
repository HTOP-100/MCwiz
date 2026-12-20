package com.mcwiz.labeler;

import com.mcwiz.labeler.collab.CollaborationClient;
import com.mcwiz.labeler.collab.CollaborationCommandHandler;
import com.mcwiz.labeler.dev.RenderBench;
import com.mcwiz.labeler.dev.ReplayAutoRender;
import com.mcwiz.labeler.keybinds.KeybindHandler;
import com.mcwiz.labeler.proposals.ProposalCommandHandler;
import com.mcwiz.labeler.proposals.ProposalMaskClient;
import com.mcwiz.labeler.proposals.ProposalMaskHologramRenderer;
import com.mcwiz.labeler.proposals.ReplayOverlay;
import com.mcwiz.labeler.rawmask.RawMaskClient;
import com.mcwiz.labeler.rawmask.RawMaskCommandHandler;
import com.mcwiz.labeler.region.RegionBorderOverlay;
import com.mcwiz.labeler.region.RegionCommandHandler;
import com.mcwiz.labeler.selection.MaskCommandHandler;
import com.mcwiz.labeler.selection.SelectionManager;
import com.mcwiz.labeler.visualizer.DetectionLoader;
import com.mcwiz.labeler.visualizer.DetectionRenderer;
import com.mojang.blaze3d.platform.InputConstants;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keybinding.v1.KeyBindingHelper;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderEvents;
import net.minecraft.client.KeyMapping;
import org.lwjgl.glfw.GLFW;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class MCwizLabelerClient implements ClientModInitializer {
    public static final String MOD_ID = "mcwiz-labeler";
    public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);
    public static final SelectionManager SELECTION = new SelectionManager();

    private static KeyMapping keyReloadDetections;
    private static boolean detectionsLoaded = false;

    @Override
    public void onInitializeClient() {
        LOGGER.info("MCwiz Labeler initializing");
        CollaborationClient.register();
        CollaborationCommandHandler.register();
        KeybindHandler.register();
        MaskCommandHandler.register();
        RawMaskCommandHandler.register();
        RegionCommandHandler.register();
        ProposalCommandHandler.register();

        // Detection visualizer
        WorldRenderEvents.START_MAIN.register(context -> ReplayOverlay.frame());
        WorldRenderEvents.BEFORE_DEBUG_RENDER.register(context -> {
            if (!ReplayOverlay.active()) DetectionRenderer.render(context);
        });
        WorldRenderEvents.BEFORE_DEBUG_RENDER.register(RegionBorderOverlay::render);
        WorldRenderEvents.END_MAIN.register(ProposalMaskHologramRenderer::render);
        RenderBench.register();
        ReplayAutoRender.register();

        keyReloadDetections = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-labeler.reload_detections",
                InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_EQUAL,
                KeyMapping.Category.MISC
        ));

        ClientTickEvents.END_CLIENT_TICK.register(client -> {
            // Auto-load detections on world join
            if (client.level != null && !detectionsLoaded) {
                DetectionLoader.loadFromWorld();
                detectionsLoaded = true;
            }
            if (client.level == null) {
                detectionsLoaded = false;
            }
            RawMaskClient.tick(client);
            ProposalMaskClient.tick(client);
            // Manual reload keybind
            while (keyReloadDetections.consumeClick()) {
                DetectionLoader.loadFromWorld();
                if (client.player != null) {
                    client.player.displayClientMessage(
                            net.minecraft.network.chat.Component.literal(
                                    "Reloaded " + DetectionLoader.getDetections().size() + " detections"),
                            true);
                }
            }
        });
    }
}
