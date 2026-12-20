package com.mcwiz.viewer.fabric;

import com.mcwiz.viewer.core.OverlayClient;
import com.mcwiz.viewer.core.ViewerCore;
import com.mojang.blaze3d.buffers.GpuBuffer;
import com.mojang.blaze3d.platform.InputConstants;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandManager;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.command.v2.FabricClientCommandSource;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keybinding.v1.KeyBindingHelper;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayNetworking;
import net.fabricmc.fabric.api.client.rendering.v1.WorldRenderEvents;
import net.fabricmc.fabric.api.networking.v1.PayloadTypeRegistry;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.KeyMapping;
import net.minecraft.commands.SharedSuggestionProvider;
import net.minecraft.network.chat.Component;
import net.minecraft.world.phys.Vec3;
import org.lwjgl.glfw.GLFW;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * The viewer for Minecraft 1.21.6 to 1.21.8: the wiring between the game and {@link ViewerCore}. Everything that is
 * not about this game version lives in the core.
 */
public final class ViewerMod implements ClientModInitializer {
    static final Logger LOGGER = LoggerFactory.getLogger(ViewerCore.MOD_ID);

    private ViewerCore<GpuBuffer> core;
    private KeyMapping toggleKey;
    private KeyMapping paletteKey;

    @Override
    public void onInitializeClient() {
        PayloadTypeRegistry.playC2S().register(OverlayPayload.TYPE, OverlayPayload.CODEC);
        PayloadTypeRegistry.playS2C().register(OverlayPayload.TYPE, OverlayPayload.CODEC);
        core = new ViewerCore<>(new OverlayClient.Transport() {
            @Override
            public boolean canSend() {
                return ClientPlayNetworking.canSend(OverlayPayload.TYPE);
            }

            @Override
            public void send(byte[] message) {
                ClientPlayNetworking.send(new OverlayPayload(message));
            }
        }, FabricLoader.getInstance().getConfigDir().resolve(ViewerCore.MOD_ID + ".properties"));

        ClientPlayNetworking.registerGlobalReceiver(OverlayPayload.TYPE,
                (payload, context) -> context.client().execute(() -> core.onMessage(payload.data())));
        ClientPlayConnectionEvents.DISCONNECT.register((handler, client) -> client.execute(core::onDisconnect));

        // Before 1.21.9 a key binding's category is a translation key, not a KeyMapping.Category.
        toggleKey = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-viewer.toggle", InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_UNKNOWN,
                KeyMapping.CATEGORY_MISC));
        paletteKey = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-viewer.palette", InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_UNKNOWN,
                KeyMapping.CATEGORY_MISC));
        ClientTickEvents.END_CLIENT_TICK.register(client -> {
            if (client.player == null || client.level == null) return;
            Vec3 position = client.player.position();
            core.tick(position.x, position.y, position.z, client.options.getEffectiveRenderDistance() * 16);
            while (toggleKey.consumeClick()) {
                client.player.displayClientMessage(Component.literal(core.toggle()), true);
            }
            while (paletteKey.consumeClick()) {
                client.player.displayClientMessage(Component.literal(core.command("palette")), true);
            }
        });
        // LAST is fired at the end of the main pass of LevelRenderer, after translucent terrain, with the main
        // target and its depth still in use: the place END_MAIN has from 1.21.9 on (see NOTES.md).
        WorldRenderEvents.LAST.register(context -> OverlayGpu.INSTANCE.render(core, context));

        ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) -> dispatcher.register(
                ClientCommandManager.literal(ViewerCore.COMMAND)
                        .executes(context -> run(context.getSource(), ""))
                        .then(ClientCommandManager.literal("on").executes(context -> run(context.getSource(), "on")))
                        .then(ClientCommandManager.literal("off").executes(context -> run(context.getSource(), "off")))
                        .then(ClientCommandManager.literal("toggle").executes(context -> run(context.getSource(), "toggle")))
                        .then(ClientCommandManager.literal("palette").executes(context -> run(context.getSource(), "palette")))
                        .then(ClientCommandManager.literal("status").executes(context -> run(context.getSource(), "status")))
                        .then(ClientCommandManager.literal("clear").executes(context -> run(context.getSource(), "clear")))
                        .then(ClientCommandManager.literal("help").executes(context -> run(context.getSource(), "help")))
                        .then(ClientCommandManager.literal("radius")
                                .executes(context -> run(context.getSource(), "radius"))
                                .then(ClientCommandManager.literal("auto")
                                        .executes(context -> run(context.getSource(), "radius auto")))
                                .then(ClientCommandManager.argument("blocks",
                                                IntegerArgumentType.integer(OverlayClient.MIN_RADIUS, OverlayClient.MAX_RADIUS))
                                        .suggests((context, builder) ->
                                                SharedSuggestionProvider.suggest(ViewerCore.RADIUS_SUGGESTIONS, builder))
                                        .executes(context -> run(context.getSource(),
                                                "radius " + IntegerArgumentType.getInteger(context, "blocks")))))
                        .then(ClientCommandManager.literal("demo")
                                .executes(context -> run(context.getSource(), "demo"))
                                .then(ClientCommandManager.literal("off")
                                        .executes(context -> run(context.getSource(), "demo off"))))));
    }

    private int run(FabricClientCommandSource source, String arguments) {
        for (String line : core.command(arguments).split("\n")) {
            source.sendFeedback(Component.literal(line));
        }
        return 1;
    }
}
