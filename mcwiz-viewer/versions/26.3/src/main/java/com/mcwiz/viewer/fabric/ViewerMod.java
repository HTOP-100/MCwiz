package com.mcwiz.viewer.fabric;

import com.mcwiz.viewer.core.OverlayClient;
import com.mcwiz.viewer.core.ViewerCore;
import com.mojang.blaze3d.platform.InputConstants;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.mojang.renderpearl.api.buffers.GpuBuffer;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.command.v2.ClientCommands;
import net.fabricmc.fabric.api.client.command.v2.FabricClientCommandSource;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keymapping.v1.KeyMappingHelper;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayNetworking;
import net.fabricmc.fabric.api.client.rendering.v1.level.LevelRenderEvents;
import net.fabricmc.fabric.api.networking.v1.PayloadTypeRegistry;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.KeyMapping;
import net.minecraft.commands.SharedSuggestionProvider;
import net.minecraft.network.chat.Component;
import net.minecraft.world.phys.Vec3;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * The viewer for Minecraft 26.3: the wiring between the game and {@link ViewerCore}. Everything that is not about
 * this game version lives in the core.
 */
public final class ViewerMod implements ClientModInitializer {
    static final Logger LOGGER = LoggerFactory.getLogger(ViewerCore.MOD_ID);

    private ViewerCore<GpuBuffer> core;
    private KeyMapping toggleKey;
    private KeyMapping paletteKey;

    @Override
    public void onInitializeClient() {
        PayloadTypeRegistry.serverboundPlay().register(OverlayPayload.TYPE, OverlayPayload.CODEC);
        PayloadTypeRegistry.clientboundPlay().register(OverlayPayload.TYPE, OverlayPayload.CODEC);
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

        // No default key; this is how the game declares its own unbound keys (key.spectatorOutlines). From 26.3 on
        // the unknown key is SDL's 0, before it was GLFW's -1, so the number is taken from the game.
        toggleKey = KeyMappingHelper.registerKeyMapping(new KeyMapping(
                "key.mcwiz-viewer.toggle", InputConstants.UNKNOWN.getValue(), KeyMapping.Category.MISC));
        paletteKey = KeyMappingHelper.registerKeyMapping(new KeyMapping(
                "key.mcwiz-viewer.palette", InputConstants.UNKNOWN.getValue(), KeyMapping.Category.MISC));
        ClientTickEvents.END_CLIENT_TICK.register(client -> {
            if (client.player == null || client.level == null) return;
            Vec3 position = client.player.position();
            core.tick(position.x, position.y, position.z, client.options.getEffectiveRenderDistance() * 16);
            while (toggleKey.consumeClick()) {
                client.player.sendOverlayMessage(Component.literal(core.toggle()));
            }
            while (paletteKey.consumeClick()) {
                client.player.sendOverlayMessage(Component.literal(core.command("palette")));
            }
        });
        LevelRenderEvents.END_MAIN.register(context -> OverlayGpu.INSTANCE.render(core, context));

        ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) -> dispatcher.register(
                ClientCommands.literal(ViewerCore.COMMAND)
                        .executes(context -> run(context.getSource(), ""))
                        .then(ClientCommands.literal("on").executes(context -> run(context.getSource(), "on")))
                        .then(ClientCommands.literal("off").executes(context -> run(context.getSource(), "off")))
                        .then(ClientCommands.literal("toggle").executes(context -> run(context.getSource(), "toggle")))
                        .then(ClientCommands.literal("palette").executes(context -> run(context.getSource(), "palette")))
                        .then(ClientCommands.literal("status").executes(context -> run(context.getSource(), "status")))
                        .then(ClientCommands.literal("clear").executes(context -> run(context.getSource(), "clear")))
                        .then(ClientCommands.literal("help").executes(context -> run(context.getSource(), "help")))
                        .then(ClientCommands.literal("radius")
                                .executes(context -> run(context.getSource(), "radius"))
                                .then(ClientCommands.literal("auto")
                                        .executes(context -> run(context.getSource(), "radius auto")))
                                .then(ClientCommands.argument("blocks",
                                                IntegerArgumentType.integer(OverlayClient.MIN_RADIUS, OverlayClient.MAX_RADIUS))
                                        .suggests((context, builder) ->
                                                SharedSuggestionProvider.suggest(ViewerCore.RADIUS_SUGGESTIONS, builder))
                                        .executes(context -> run(context.getSource(),
                                                "radius " + IntegerArgumentType.getInteger(context, "blocks")))))
                        .then(ClientCommands.literal("demo")
                                .executes(context -> run(context.getSource(), "demo"))
                                .then(ClientCommands.literal("off")
                                        .executes(context -> run(context.getSource(), "demo off"))))));
    }

    private int run(FabricClientCommandSource source, String arguments) {
        for (String line : core.command(arguments).split("\n")) {
            source.sendFeedback(Component.literal(line));
        }
        return 1;
    }
}
