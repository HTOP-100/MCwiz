package com.mcwiz.labeler.selection;

import com.mcwiz.labeler.MCwizLabelerClient;
import com.mcwiz.labeler.collab.CollaborationClient;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.builder.LiteralArgumentBuilder;
import com.mojang.brigadier.builder.RequiredArgumentBuilder;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandManager;
import net.fabricmc.fabric.api.client.command.v2.FabricClientCommandSource;
import net.minecraft.client.Minecraft;
import net.minecraft.commands.SharedSuggestionProvider;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.level.block.Block;

import java.util.Optional;

public final class MaskCommandHandler {
    public static void register() {
        ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) -> {
            dispatcher.register(ClientCommandManager.literal("exclude")
                    .then(blockArgument(false)));
            dispatcher.register(ClientCommandManager.literal("include")
                    .then(blockArgument(true)));
            dispatcher.register(expandCommand());
            dispatcher.register(ClientCommandManager.literal("unmask")
                    .executes(context -> unmaskFace(context.getSource())));
            dispatcher.register(ClientCommandManager.literal("mcwizmask")
                    .then(ClientCommandManager.literal("exclude").then(blockArgument(false)))
                    .then(ClientCommandManager.literal("include").then(blockArgument(true)))
                    .then(expandCommand())
                    .then(ClientCommandManager.literal("unmask")
                            .executes(context -> unmaskFace(context.getSource()))));
        });
    }

    private static RequiredArgumentBuilder<FabricClientCommandSource, String> blockArgument(boolean included) {
        return ClientCommandManager.argument("block", StringArgumentType.greedyString())
                .suggests((context, builder) -> SharedSuggestionProvider.suggestResource(
                        BuiltInRegistries.BLOCK.keySet(), builder))
                .executes(context -> editMask(
                        context.getSource(),
                        StringArgumentType.getString(context, "block"),
                        included));
    }

    private static LiteralArgumentBuilder<FabricClientCommandSource> expandCommand() {
        return ClientCommandManager.literal("expand")
                .executes(context -> expandMask(context.getSource(), null))
                .then(ClientCommandManager.argument("block", StringArgumentType.greedyString())
                        .suggests((context, builder) -> SharedSuggestionProvider.suggestResource(
                                BuiltInRegistries.BLOCK.keySet(), builder))
                        .executes(context -> expandMask(
                                context.getSource(),
                                StringArgumentType.getString(context, "block"))));
    }

    private static int editMask(FabricClientCommandSource source, String blockName, boolean included) {
        Minecraft client = source.getClient();
        if (client.level == null) {
            source.sendError(Component.literal("No world is loaded"));
            return 0;
        }

        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (!selection.isComplete()) {
            source.sendError(Component.literal("Set pos1 and pos2 first"));
            return 0;
        }

        Block block = parseBlock(blockName);
        if (block == null) {
            source.sendError(Component.literal("Unknown block: " + blockName));
            return 0;
        }

        boolean hadMask = selection.hasMask();
        if (!hadMask) {
            if (CollaborationClient.isWaitingForServerSync()) {
                source.sendError(Component.literal("Waiting for the server mask sync."));
                return 0;
            }
            if (CollaborationClient.hasServerMask()) {
                source.sendError(Component.literal("Server session already has a mask; wait for sync or use a new session name."));
                return 0;
            }
            if (included) {
                selection.captureEmptyMaskFromSelection();
            } else {
                selection.captureMaskFromSelection();
            }
        }

        int changed = selection.setSelectionBlockInMask(client.level, block, included);
        ResourceLocation blockId = BuiltInRegistries.BLOCK.getKey(block);
        if (!hadMask) {
            CollaborationClient.beginCurrentMask(!included);
        }
        if (changed > 0) {
            CollaborationClient.sendSetBlockType(included, blockId.toString(), selection.getMin(), selection.getMax());
        }
        String verb = included ? "Included" : "Excluded";
        source.sendFeedback(Component.literal(
                verb + " " + changed + " " + blockId + " mask blocks"));
        return changed;
    }

    private static int expandMask(FabricClientCommandSource source, String blockName) {
        Minecraft client = source.getClient();
        if (client.level == null) {
            source.sendError(Component.literal("No world is loaded"));
            return 0;
        }

        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (!selection.hasMask()) {
            source.sendError(Component.literal("Capture an edit mask with M first"));
            return 0;
        }
        if (!selection.isComplete()) {
            source.sendError(Component.literal("Set pos1 and pos2 first"));
            return 0;
        }

        Block block = null;
        if (blockName != null) {
            block = parseBlock(blockName);
            if (block == null) {
                source.sendError(Component.literal("Unknown block: " + blockName));
                return 0;
            }
        }

        BlockPos editMin = selection.getMin();
        BlockPos editMax = selection.getMax();
        int addedVolume;
        try {
            addedVolume = selection.expandMaskToSelection();
            CollaborationClient.sendExpand(editMin, editMax);
        } catch (IllegalArgumentException e) {
            source.sendError(Component.literal(e.getMessage()));
            return 0;
        }

        if (block == null) {
            source.sendFeedback(Component.literal(
                    "Expanded mask by " + addedVolume + " blocks; newly added blocks are hidden until included"));
            return addedVolume;
        }

        int changed = selection.setBoxBlockInMask(client.level, block, true, editMin, editMax);
        ResourceLocation blockId = BuiltInRegistries.BLOCK.getKey(block);
        if (changed > 0) {
            CollaborationClient.sendSetBlockType(true, blockId.toString(), editMin, editMax);
        }
        source.sendFeedback(Component.literal(
                "Expanded mask by " + addedVolume + " blocks and included " + changed + " " + blockId + " blocks"));
        return changed;
    }

    private static int unmaskFace(FabricClientCommandSource source) {
        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (!selection.hasMask()) {
            source.sendError(Component.literal("Capture an edit mask with M first"));
            return 0;
        }
        if (!selection.isComplete()) {
            source.sendError(Component.literal("Set pos1 and pos2 first"));
            return 0;
        }

        try {
            BlockPos min = selection.getMin();
            BlockPos max = selection.getMax();
            int removed = selection.unmaskSelectionFace();
            CollaborationClient.sendUnmask(min, max);
            source.sendFeedback(Component.literal("Unmasked face; removed " + removed + " included blocks"));
            return removed;
        } catch (IllegalArgumentException e) {
            source.sendError(Component.literal(e.getMessage()));
            return 0;
        }
    }

    private static Block parseBlock(String blockName) {
        ResourceLocation id = ResourceLocation.tryParse(blockName);
        if (id == null && !blockName.contains(":")) {
            id = ResourceLocation.tryParse("minecraft:" + blockName);
        }
        if (id == null) return null;

        Optional<Block> block = BuiltInRegistries.BLOCK.getOptional(id);
        return block.orElse(null);
    }

    private MaskCommandHandler() {
    }
}
