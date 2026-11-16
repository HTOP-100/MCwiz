package com.mcwiz.labeler.proposals;

import com.mcwiz.labeler.selection.MaskHologramRenderer;
import com.mcwiz.labeler.rawmask.RawMaskClient;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.mojang.brigadier.arguments.StringArgumentType;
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
                            .then(ClientCommandManager.literal("style")
                                    .then(ClientCommandManager.argument("style", StringArgumentType.word())
                                            .executes(context -> style(
                                                    context.getSource(),
                                                    StringArgumentType.getString(context, "style")))))
                            .then(ClientCommandManager.literal("clear-cache")
                                    .executes(context -> clearCache(context.getSource())))));
        });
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

    private static int style(FabricClientCommandSource source, String value) {
        ProposalMaskClient.Style style = switch (value.toLowerCase()) {
            case "boxes" -> ProposalMaskClient.Style.BOXES;
            case "both" -> ProposalMaskClient.Style.BOTH;
            case "masks" -> ProposalMaskClient.Style.MASKS;
            default -> null;
        };
        if (style == null) {
            source.sendFeedback(Component.literal("Use style masks, boxes, or both"));
            return 0;
        }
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
