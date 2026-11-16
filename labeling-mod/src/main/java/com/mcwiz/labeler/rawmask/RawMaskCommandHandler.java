package com.mcwiz.labeler.rawmask;

import com.mcwiz.labeler.selection.MaskHologramRenderer;
import com.mcwiz.labeler.proposals.ProposalMaskClient;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandManager;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.command.v2.FabricClientCommandSource;
import net.minecraft.network.chat.Component;

public final class RawMaskCommandHandler {
    public static void register() {
        ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) -> {
            dispatcher.register(ClientCommandManager.literal("mcwizraw")
                    .then(ClientCommandManager.literal("on")
                            .executes(context -> setEnabled(context.getSource(), true)))
                    .then(ClientCommandManager.literal("off")
                            .executes(context -> setEnabled(context.getSource(), false)))
                    .then(ClientCommandManager.literal("status")
                            .executes(context -> status(context.getSource())))
                    .then(ClientCommandManager.literal("radius")
                            .then(ClientCommandManager.argument("chunks", IntegerArgumentType.integer(0))
                                    .executes(context -> radius(
                                            context.getSource(),
                                            IntegerArgumentType.getInteger(context, "chunks")))))
                    .then(ClientCommandManager.literal("clear-cache")
                            .executes(context -> clearCache(context.getSource()))));
        });
    }

    private static int setEnabled(FabricClientCommandSource source, boolean enabled) {
        if (enabled) {
            MaskHologramRenderer.turnOff();
            ProposalMaskClient.setEnabled(false);
        }
        RawMaskClient.setEnabled(enabled);
        source.sendFeedback(Component.literal(RawMaskClient.statusText()));
        return 1;
    }

    private static int status(FabricClientCommandSource source) {
        source.sendFeedback(Component.literal(RawMaskClient.statusText()));
        return 1;
    }

    private static int radius(FabricClientCommandSource source, int chunks) {
        int applied = RawMaskClient.setRadius(chunks);
        source.sendFeedback(Component.literal("Raw mask radius " + applied + " chunks"));
        return applied;
    }

    private static int clearCache(FabricClientCommandSource source) {
        RawMaskClient.clearCache();
        RawMaskHologramRenderer.invalidate();
        source.sendFeedback(Component.literal("Raw mask client cache cleared"));
        return 1;
    }

    private RawMaskCommandHandler() {
    }
}
