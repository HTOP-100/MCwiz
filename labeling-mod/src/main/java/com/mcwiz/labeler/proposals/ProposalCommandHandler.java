package com.mcwiz.labeler.proposals;

import com.mcwiz.labeler.selection.MaskHologramRenderer;
import com.mcwiz.labeler.rawmask.RawMaskClient;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.mojang.brigadier.builder.LiteralArgumentBuilder;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandManager;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.command.v2.FabricClientCommandSource;
import net.minecraft.network.chat.Component;

public final class ProposalCommandHandler {
    public static void register() {
        ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) -> {
            dispatcher.register(ClientCommandManager.literal("mcwiz")
                    .then(ClientCommandManager.literal("proposals")
                            .then(ClientCommandManager.literal("on")
                                    .executes(context -> setEnabled(context.getSource(), true)))
                            .then(ClientCommandManager.literal("off")
                                    .executes(context -> setEnabled(context.getSource(), false)))
                            .then(ClientCommandManager.literal("toggle")
                                    .executes(context -> toggle(context.getSource())))
                            .then(ClientCommandManager.literal("status")
                                    .executes(context -> status(context.getSource())))
                            .then(ClientCommandManager.literal("radius")
                                    .then(ClientCommandManager.argument("blocks", IntegerArgumentType.integer(16, 1024))
                                            .executes(context -> radius(
                                                    context.getSource(),
                                                    IntegerArgumentType.getInteger(context, "blocks")))))
                            // Literals rather than a free word, so Tab lists the options.
                            .then(ClientCommandManager.literal("style")
                                    .executes(context -> currentStyle(context.getSource()))
                                    .then(styleOption("masks", ProposalMaskClient.Style.MASKS))
                                    .then(styleOption("boxes", ProposalMaskClient.Style.BOXES))
                                    .then(styleOption("both", ProposalMaskClient.Style.BOTH)))
                            .then(ClientCommandManager.literal("clear-cache")
                                    .executes(context -> clearCache(context.getSource())))));
        });
    }

    private static LiteralArgumentBuilder<FabricClientCommandSource> styleOption(
            String name,
            ProposalMaskClient.Style style) {
        return ClientCommandManager.literal(name).executes(context -> style(context.getSource(), style));
    }

    private static int setEnabled(FabricClientCommandSource source, boolean enabled) {
        if (enabled) {
            MaskHologramRenderer.turnOff();
            RawMaskClient.setEnabled(false);
        }
        ProposalMaskClient.setEnabled(enabled);
        source.sendFeedback(Component.literal(ProposalMaskClient.statusText()));
        return 1;
    }

    private static int toggle(FabricClientCommandSource source) {
        setEnabled(source, !ProposalMaskClient.isEnabled());
        return 1;
    }

    private static int status(FabricClientCommandSource source) {
        source.sendFeedback(Component.literal(ProposalMaskClient.statusText()));
        return 1;
    }

    private static int radius(FabricClientCommandSource source, int blocks) {
        int applied = ProposalMaskClient.setRadius(blocks);
        source.sendFeedback(Component.literal("Proposal mask radius " + applied + " blocks"));
        return applied;
    }

    private static int currentStyle(FabricClientCommandSource source) {
        source.sendFeedback(Component.literal("Proposal overlay style "
                + ProposalMaskClient.style().name().toLowerCase() + ". Options: masks, boxes, both"));
        return 1;
    }

    private static int style(FabricClientCommandSource source, ProposalMaskClient.Style style) {
        ProposalMaskClient.setStyle(style);
        source.sendFeedback(Component.literal("Proposal overlay style " + style.name().toLowerCase()));
        return 1;
    }

    private static int clearCache(FabricClientCommandSource source) {
        ProposalMaskClient.clearCache();
        ProposalMaskHologramRenderer.invalidate();
        source.sendFeedback(Component.literal("Proposal mask client cache cleared"));
        return 1;
    }

    private ProposalCommandHandler() {
    }
}
