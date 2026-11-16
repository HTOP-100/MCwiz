package com.mcwiz.labeler.region;

import com.mojang.brigadier.arguments.IntegerArgumentType;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandManager;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.command.v2.FabricClientCommandSource;
import net.minecraft.network.chat.Component;

public final class RegionCommandHandler {
    public static void register() {
        ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) -> {
            dispatcher.register(ClientCommandManager.literal("mcwiz")
                    .then(ClientCommandManager.literal("regions")
                            .executes(context -> status(context.getSource()))
                            .then(ClientCommandManager.literal("on")
                                    .executes(context -> setEnabled(context.getSource(), true)))
                            .then(ClientCommandManager.literal("off")
                                    .executes(context -> setEnabled(context.getSource(), false)))
                            .then(ClientCommandManager.literal("toggle")
                                    .executes(context -> toggle(context.getSource())))
                            .then(ClientCommandManager.literal("status")
                                    .executes(context -> status(context.getSource())))
                            .then(ClientCommandManager.literal("radius")
                                    .then(ClientCommandManager.argument(
                                                    "regions",
                                                    IntegerArgumentType.integer(0, RegionBorderOverlay.MAX_RADIUS)
                                            )
                                            .executes(context -> radius(
                                                    context.getSource(),
                                                    IntegerArgumentType.getInteger(context, "regions")
                                            ))))));
        });
    }

    private static int setEnabled(FabricClientCommandSource source, boolean enabled) {
        RegionBorderOverlay.setEnabled(enabled);
        source.sendFeedback(Component.literal(RegionBorderOverlay.statusText()));
        return 1;
    }

    private static int toggle(FabricClientCommandSource source) {
        RegionBorderOverlay.toggle();
        source.sendFeedback(Component.literal(RegionBorderOverlay.statusText()));
        return 1;
    }

    private static int status(FabricClientCommandSource source) {
        source.sendFeedback(Component.literal(RegionBorderOverlay.statusText()));
        return 1;
    }

    private static int radius(FabricClientCommandSource source, int regions) {
        int applied = RegionBorderOverlay.setRadius(regions);
        source.sendFeedback(Component.literal("Region overlay radius " + applied + " regions"));
        return applied;
    }

    private RegionCommandHandler() {
    }
}
