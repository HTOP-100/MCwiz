package com.mcwiz.labeler.keybinds;

import com.mcwiz.labeler.MCwizLabelerClient;
import com.mcwiz.labeler.collab.CollaborationClient;
import com.mcwiz.labeler.collab.CollaborationLabelOverlay;
import com.mcwiz.labeler.collab.LabelWorkflow;
import com.mcwiz.labeler.gui.LabelSelectorScreen;
import com.mcwiz.labeler.proposals.ProposalMaskClient;
import com.mcwiz.labeler.rawmask.RawMaskClient;
import com.mcwiz.labeler.rawmask.RawMaskHologramRenderer;
import com.mcwiz.labeler.selection.BoundingBoxRenderer;
import com.mcwiz.labeler.selection.MaskHologramRenderer;
import com.mcwiz.labeler.selection.SelectionManager;
import com.mcwiz.labeler.selection.TrainingTileOverlay;
import com.mojang.blaze3d.platform.InputConstants;
import net.fabricmc.fabric.api.event.client.player.ClientPreAttackCallback;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keybinding.v1.KeyBindingHelper;
import net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderEvents;
import net.fabricmc.fabric.api.event.player.AttackBlockCallback;
import net.fabricmc.fabric.api.event.player.UseBlockCallback;
import net.fabricmc.fabric.api.event.player.UseItemCallback;
import net.minecraft.client.Camera;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
import org.lwjgl.glfw.GLFW;

public class KeybindHandler {
    private static final double SELECTION_RANGE = 256.0;

    private static KeyMapping keySetPos1;
    private static KeyMapping keySetPos2;
    private static KeyMapping keyOpenLabel;
    private static KeyMapping keyToggleTileOverlay;
    private static KeyMapping keyToggleMaskHologram;
    private static KeyMapping keyCaptureMask;
    private static KeyMapping keyIncludeMask;
    private static KeyMapping keyExcludeMask;
    private static KeyMapping keyUndoMask;
    private static KeyMapping keyTrimMask;
    private static KeyMapping keyClearMask;

    public static void register() {
        keySetPos1 = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-labeler.set_pos1",
                InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_LEFT_BRACKET,
                KeyMapping.Category.MISC
        ));
        keySetPos2 = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-labeler.set_pos2",
                InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_RIGHT_BRACKET,
                KeyMapping.Category.MISC
        ));
        keyOpenLabel = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-labeler.open_label",
                InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_BACKSLASH,
                KeyMapping.Category.MISC
        ));
        keyToggleTileOverlay = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-labeler.toggle_training_tiles",
                InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_APOSTROPHE,
                KeyMapping.Category.MISC
        ));
        keyToggleMaskHologram = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-labeler.toggle_mask_hologram",
                InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_H,
                KeyMapping.Category.MISC
        ));
        keyCaptureMask = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-labeler.capture_mask",
                InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_M,
                KeyMapping.Category.MISC
        ));
        keyIncludeMask = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-labeler.include_mask",
                InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_I,
                KeyMapping.Category.MISC
        ));
        keyExcludeMask = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-labeler.exclude_mask",
                InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_O,
                KeyMapping.Category.MISC
        ));
        keyUndoMask = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-labeler.undo_mask",
                InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_U,
                KeyMapping.Category.MISC
        ));
        keyTrimMask = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-labeler.trim_mask",
                InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_K,
                KeyMapping.Category.MISC
        ));
        keyClearMask = KeyBindingHelper.registerKeyBinding(new KeyMapping(
                "key.mcwiz-labeler.clear_mask",
                InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_C,
                KeyMapping.Category.MISC
        ));

        ClientTickEvents.END_CLIENT_TICK.register(KeybindHandler::onClientTick);
        registerSelectionToolCallbacks();
        WorldRenderEvents.BEFORE_DEBUG_RENDER.register(BoundingBoxRenderer::render);
        WorldRenderEvents.BEFORE_DEBUG_RENDER.register(CollaborationLabelOverlay::render);
        WorldRenderEvents.END_MAIN.register(MaskHologramRenderer::render);
        WorldRenderEvents.END_MAIN.register(RawMaskHologramRenderer::render);
        WorldRenderEvents.BEFORE_DEBUG_RENDER.register(TrainingTileOverlay::render);
    }

    private static void onClientTick(Minecraft client) {
        if (client.player == null) return;

        while (keySetPos1.consumeClick()) {
            BlockPos pos = getTargetBlock(client);
            if (pos != null) {
                MCwizLabelerClient.SELECTION.setPos1(pos);
                CollaborationClient.sendSelectionIfActive();
                client.player.displayClientMessage(
                        Component.literal("Pos1 set: " + pos.toShortString()), true);
            }
        }

        while (keySetPos2.consumeClick()) {
            BlockPos pos = getTargetBlock(client);
            if (pos != null) {
                MCwizLabelerClient.SELECTION.setPos2(pos);
                CollaborationClient.sendSelectionIfActive();
                client.player.displayClientMessage(
                        Component.literal("Pos2 set: " + pos.toShortString()), true);
            }
        }

        while (keyOpenLabel.consumeClick()) {
            if (MCwizLabelerClient.SELECTION.hasExportVolume()) {
                client.setScreen(new LabelSelectorScreen());
            } else {
                client.player.displayClientMessage(
                        Component.literal("Set both positions first!"), true);
            }
        }

        while (keyToggleTileOverlay.consumeClick()) {
            TrainingTileOverlay.toggle();
            int count = TrainingTileOverlay.countOverlappingTiles();
            String status = TrainingTileOverlay.isEnabled()
                    ? "Training tiles on (" + count + " overlapping tiles)"
                    : "Training tiles off";
            client.player.displayClientMessage(Component.literal(status), true);
        }

        while (keyToggleMaskHologram.consumeClick()) {
            if (ProposalMaskClient.isEnabled()) {
                ProposalMaskClient.setEnabled(false);
                client.player.displayClientMessage(Component.literal(ProposalMaskClient.statusText()), true);
            } else if (RawMaskClient.isEnabled()) {
                RawMaskClient.setEnabled(false);
                client.player.displayClientMessage(Component.literal(RawMaskClient.statusText()), true);
            } else if (MaskHologramRenderer.cycleEditableMode()) {
                client.player.displayClientMessage(Component.literal(MaskHologramRenderer.statusText()), true);
            } else {
                RawMaskClient.setEnabled(true);
                client.player.displayClientMessage(Component.literal(RawMaskClient.statusText()), true);
            }
        }

        while (keyCaptureMask.consumeClick()) {
            LabelWorkflow.handleMasterKey(client);
        }

        while (keyIncludeMask.consumeClick()) {
            editMask(client, true);
        }

        while (keyExcludeMask.consumeClick()) {
            editMask(client, false);
        }

        while (keyUndoMask.consumeClick()) {
            boolean undone = MCwizLabelerClient.SELECTION.undoMaskEdit();
            client.player.displayClientMessage(
                    Component.literal(undone ? "Mask undo" : "Nothing to undo"), true);
        }

        while (keyTrimMask.consumeClick()) {
            trimMask(client);
        }

        while (keyClearMask.consumeClick()) {
            if (MCwizLabelerClient.SELECTION.hasMask()) {
                MCwizLabelerClient.SELECTION.clearMask();
                client.player.displayClientMessage(Component.literal("Edit mask cleared"), true);
            }
        }
    }

    private static BlockPos getTargetBlock(Minecraft client) {
        BlockPos longTarget = getLongRangeTargetBlock(client);
        if (longTarget != null) return longTarget;

        HitResult hit = client.hitResult;
        if (hit != null && hit.getType() == HitResult.Type.BLOCK) {
            return ((BlockHitResult) hit).getBlockPos();
        }
        return null;
    }

    private static void registerSelectionToolCallbacks() {
        ClientPreAttackCallback.EVENT.register((client, player, clickCount) -> {
            InteractionHand hand = getSelectionToolHand(player);
            if (hand == null || client.screen != null) return false;
            if (clickCount > 0) {
                handleSelectionToolClick(client, player, hand, true);
            }
            return true;
        });

        AttackBlockCallback.EVENT.register((player, level, hand, pos, direction) -> {
            if (!isSelectionTool(player, hand)) return InteractionResult.PASS;
            return InteractionResult.SUCCESS;
        });

        UseBlockCallback.EVENT.register((player, level, hand, hitResult) -> {
            if (!isSelectionTool(player, hand)) return InteractionResult.PASS;
            if (level.isClientSide()) {
                handleSelectionToolClick(Minecraft.getInstance(), player, hand, false);
            }
            return InteractionResult.SUCCESS;
        });

        UseItemCallback.EVENT.register((player, level, hand) -> {
            if (!isSelectionTool(player, hand)) return InteractionResult.PASS;
            if (level.isClientSide()) {
                handleSelectionToolClick(Minecraft.getInstance(), player, hand, false);
            }
            return InteractionResult.SUCCESS;
        });
    }

    private static boolean isSelectionTool(Player player, InteractionHand hand) {
        ItemStack stack = player.getItemInHand(hand);
        return stack.is(Items.STICK) || stack.is(Items.WOODEN_AXE);
    }

    private static InteractionHand getSelectionToolHand(Player player) {
        if (isSelectionTool(player, InteractionHand.MAIN_HAND)) return InteractionHand.MAIN_HAND;
        if (isSelectionTool(player, InteractionHand.OFF_HAND)) return InteractionHand.OFF_HAND;
        return null;
    }

    private static void handleSelectionToolClick(
            Minecraft client,
            Player player,
            InteractionHand hand,
            boolean leftClick) {
        BlockPos pos = getTargetBlock(client);
        if (pos == null) {
            player.displayClientMessage(Component.literal("No block in selection range"), true);
            return;
        }

        SelectionManager selection = MCwizLabelerClient.SELECTION;
        ItemStack stack = player.getItemInHand(hand);
        boolean axeMaskSculpt = stack.is(Items.WOODEN_AXE) && selection.hasMask() && !player.isShiftKeyDown();

        if (axeMaskSculpt) {
            boolean include = !leftClick;
            int changed = include
                    ? selection.includeBlockExpandingMask(pos)
                    : selection.setBlockInMask(pos, false);
            if (changed > 0) {
                String verb = include ? "Included" : "Excluded";
                if (include) {
                    CollaborationClient.sendIncludeOne(pos);
                } else {
                    CollaborationClient.sendSetBox(false, pos, pos);
                }
                player.displayClientMessage(Component.literal(verb + " mask block: " + pos.toShortString()), true);
            } else {
                player.displayClientMessage(Component.literal("Mask block unchanged or outside mask"), true);
            }
            return;
        }

        if (leftClick) {
            selection.setPos1(pos);
            CollaborationClient.sendSelectionIfActive();
            player.displayClientMessage(Component.literal("Pos1 set: " + pos.toShortString()), true);
        } else {
            selection.setPos2(pos);
            CollaborationClient.sendSelectionIfActive();
            player.displayClientMessage(Component.literal("Pos2 set: " + pos.toShortString()), true);
        }
    }

    private static BlockPos getLongRangeTargetBlock(Minecraft client) {
        if (client.player == null || client.level == null) return null;

        Camera camera = client.gameRenderer.getMainCamera();
        Vec3 start = camera.getPosition();
        org.joml.Vector3f lookVec = camera.getLookVector();
        Vec3 end = start.add(lookVec.x * SELECTION_RANGE, lookVec.y * SELECTION_RANGE, lookVec.z * SELECTION_RANGE);
        BlockHitResult hit = client.level.clip(new ClipContext(
                start,
                end,
                ClipContext.Block.OUTLINE,
                ClipContext.Fluid.NONE,
                client.player
        ));
        if (hit.getType() != HitResult.Type.BLOCK) return null;
        return hit.getBlockPos();
    }

    private static void captureMask(Minecraft client) {
        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (!selection.isComplete()) {
            client.player.displayClientMessage(Component.literal("Set both positions first!"), true);
            return;
        }
        if (CollaborationClient.isWaitingForServerSync()) {
            client.player.displayClientMessage(Component.literal("Waiting for the server mask sync."), true);
            return;
        }

        if (selection.hasMask()) {
            client.player.displayClientMessage(
                    Component.literal("Mask already exists. Export it or join a new collaboration session for a separate object."),
                    true);
            return;
        }

        if (CollaborationClient.hasServerMask()) {
            client.player.displayClientMessage(
                    Component.literal("Server session has a mask, but the local copy is not ready yet."),
                    true);
            return;
        }

        try {
            selection.captureMaskFromSelection();
            CollaborationClient.beginCurrentMask(true);
            client.player.displayClientMessage(Component.literal("Edit mask captured: " + describeMask(selection)), true);
        } catch (IllegalArgumentException e) {
            client.player.displayClientMessage(Component.literal(e.getMessage()), false);
        }
    }

    private static void editMask(Minecraft client, boolean include) {
        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (!selection.hasMask()) {
            client.player.displayClientMessage(Component.literal("Capture an edit mask with M first"), true);
            return;
        }
        if (!selection.isComplete()) {
            client.player.displayClientMessage(Component.literal("Set an edit box first"), true);
            return;
        }

        int changed = include ? selection.includeSelectionInMask() : selection.excludeSelectionFromMask();
        String verb = include ? "Included" : "Excluded";
        if (changed > 0) {
            CollaborationClient.sendSetBox(include, selection.getMin(), selection.getMax());
        }
        client.player.displayClientMessage(Component.literal(verb + " " + changed + " mask blocks"), true);
    }

    private static void trimMask(Minecraft client) {
        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (client.level == null) return;

        if (!selection.hasMask()) {
            if (!selection.isComplete()) {
                client.player.displayClientMessage(Component.literal("Set both positions first!"), true);
                return;
            }
            try {
                selection.captureMaskFromSelection();
            } catch (IllegalArgumentException e) {
                client.player.displayClientMessage(Component.literal(e.getMessage()), false);
                return;
            }
        }

        boolean trimmed = selection.trimMaskToNonAir(client.level);
        client.player.displayClientMessage(
                Component.literal(trimmed ? "Trimmed edit mask: " + describeMask(selection) : "Mask has no non-air blocks"),
                true);
    }

    private static String describeMask(SelectionManager selection) {
        return selection.getMaskWidth() + "x" + selection.getMaskHeight() + "x" + selection.getMaskLength()
                + ", included " + selection.getIncludedBlockCount() + " blocks";
    }
}
