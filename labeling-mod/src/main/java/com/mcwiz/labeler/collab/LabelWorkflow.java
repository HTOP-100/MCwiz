package com.mcwiz.labeler.collab;

import com.mcwiz.labeler.MCwizLabelerClient;
import com.mcwiz.labeler.proposals.ProposalMaskClient;
import com.mcwiz.labeler.selection.SelectionManager;
import net.minecraft.ChatFormatting;
import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.ClickEvent;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.MutableComponent;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public final class LabelWorkflow {
    private static final Category[] CATEGORIES = new Category[]{
            new Category("residential", ChatFormatting.GREEN),
            new Category("storage", ChatFormatting.GOLD),
            new Category("productive", ChatFormatting.AQUA),
            new Category("logistical", ChatFormatting.BLUE),
            new Category("commercial", ChatFormatting.YELLOW),
            new Category("decorative", ChatFormatting.LIGHT_PURPLE),
            new Category("administrative", ChatFormatting.RED),
            new Category("infrastructure", ChatFormatting.BLUE),
            new Category("landscape", ChatFormatting.DARK_GREEN),
            new Category("excavation", ChatFormatting.DARK_GRAY),
            new Category("agriculture", ChatFormatting.GREEN),
            new Category("redstone_technical", ChatFormatting.RED),
            new Category("industrial", ChatFormatting.GRAY),
            new Category("transport", ChatFormatting.AQUA),
            new Category("event_prop", ChatFormatting.LIGHT_PURPLE),
            new Category("pixel_art", ChatFormatting.GOLD),
            new Category("mixed_site", ChatFormatting.WHITE),
            new Category("unknown_modified", ChatFormatting.DARK_AQUA)
    };

    private static CategoryAction pendingCategoryAction;
    private static String lastGeneratedBaseId = "";
    private static int lastGeneratedSuffix = 1;

    /** Category ids in menu order, for command suggestions. */
    public static List<String> categoryIds() {
        List<String> ids = new ArrayList<>(CATEGORIES.length);
        for (Category category : CATEGORIES) {
            ids.add(category.id());
        }
        return ids;
    }

    public static void handleMasterKey(Minecraft client) {
        if (client.player == null) return;

        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (!selection.isComplete()) {
            CollaborationLabelOverlay.RemoteLabel picked = ProposalMaskClient.pickProposal(client);
            if (picked != null) {
                pendingCategoryAction = null;
                showSwitchPrompt(picked, picked.includedCount(), picked.includedCount());
                return;
            }
            send(Component.literal("[MCwL] Select pos1 and pos2 first").withStyle(ChatFormatting.AQUA));
            return;
        }
        if (CollaborationClient.isWaitingForServerSync()) {
            send(prefixed("Waiting for the server mask sync."));
            return;
        }

        CollaborationClient.requestLabelIndex();
        LabelHit hit = findMajorityLabel(selection);
        if (hit != null) {
            pendingCategoryAction = null;
            showSwitchPrompt(hit.label(), hit.overlap(), hit.selectedVolume());
            return;
        }

        showCategoryPromptForNewLabel();
    }

    public static void confirmSwitch(String labelId) {
        if (labelId == null || labelId.isBlank()) {
            send(prefixed("Missing label id."));
            return;
        }
        pendingCategoryAction = null;
        CollaborationClient.switchToLabel(labelId);
    }

    public static void cancelSelection() {
        MCwizLabelerClient.SELECTION.clearSelectionBox();
        pendingCategoryAction = null;
        send(prefixed("Selection cleared."));
    }

    public static void showCategoryPromptForCurrentLabel() {
        if (!CollaborationClient.isActive() || CollaborationClient.sessionId() == null) {
            send(prefixed("Join or create a label before changing its category."));
            return;
        }
        if (CollaborationClient.isWaitingForServerSync()) {
            send(prefixed("Waiting for the server mask sync."));
            return;
        }

        pendingCategoryAction = CategoryAction.SET_ACTIVE_LABEL;
        MutableComponent message = prefixed("Choose category for " + CollaborationClient.sessionId() + ": ");
        appendCategoryButtons(message);
        send(message);
    }

    public static void chooseCategory(String categoryId) {
        Category category = categoryById(categoryId);
        if (category == null) {
            send(prefixed("Unknown category: " + categoryId));
            return;
        }

        CategoryAction action = pendingCategoryAction;
        pendingCategoryAction = null;
        if (action == CategoryAction.SET_ACTIVE_LABEL) {
            setActiveCategory(category);
            return;
        }
        if (action == CategoryAction.CREATE_LABEL) {
            createLabelFromCurrentSelection(category);
            return;
        }

        if (CollaborationClient.isActive()) {
            setActiveCategory(category);
        } else {
            createLabelFromCurrentSelection(category);
        }
    }

    private static void showSwitchPrompt(CollaborationLabelOverlay.RemoteLabel label, long overlap, long selectedVolume) {
        int percent = selectedVolume <= 0 ? 0 : (int) Math.round(overlap * 100.0 / selectedVolume);
        String category = label.category() == null || label.category().isBlank()
                ? "uncategorized"
                : label.category();
        MutableComponent message = prefixed("Selection is " + percent + "% inside " + label.id()
                + " (" + category + "). ");
        message.append(button("edit", "/mcwizcollab confirm-switch " + label.id(), ChatFormatting.GREEN));
        message.append(Component.literal(" "));
        message.append(button("cancel", "/mcwizcollab cancel-selection", ChatFormatting.RED));
        if ("diff_proposal".equals(label.sourceType())) {
            String acceptCategory = category.isBlank() ? "unknown_modified" : category;
            message.append(Component.literal(" "));
            message.append(button("accept", "/mcwizcollab review-label " + label.id() + " accepted " + acceptCategory, ChatFormatting.GREEN));
            message.append(Component.literal(" "));
            message.append(button("hard-neg", "/mcwizcollab review-label " + label.id() + " rejected_hard", ChatFormatting.RED));
            message.append(Component.literal(" "));
            message.append(button("ignore", "/mcwizcollab review-label " + label.id() + " rejected_ignore", ChatFormatting.GRAY));
        }
        send(message);
    }

    private static void showCategoryPromptForNewLabel() {
        pendingCategoryAction = CategoryAction.CREATE_LABEL;
        MutableComponent message = prefixed("New building. Choose category: ");
        appendCategoryButtons(message);
        send(message);
    }

    private static void createLabelFromCurrentSelection(Category category) {
        SelectionManager selection = MCwizLabelerClient.SELECTION;
        if (!selection.isComplete()) {
            send(Component.literal("[MCwL] Select pos1 and pos2 first").withStyle(ChatFormatting.AQUA));
            return;
        }
        String id = nextLabelId(category.id());
        CollaborationClient.createLabelFromSelection(category.id(), id, null);
        send(prefixed("Creating " + id + " as " + category.id() + "."));
    }

    private static void setActiveCategory(Category category) {
        if (!CollaborationClient.isActive() || CollaborationClient.sessionId() == null) {
            send(prefixed("Join or create a label before changing its category."));
            return;
        }
        if (CollaborationClient.isWaitingForServerSync()) {
            send(prefixed("Waiting for the server mask sync."));
            return;
        }
        CollaborationClient.sendMetadata(category.id(), null);
        send(prefixed("Category set to " + category.id() + "."));
    }

    private static void appendCategoryButtons(MutableComponent message) {
        for (Category category : CATEGORIES) {
            message.append(Component.literal(" "));
            message.append(button(category.id(), "/mcwizcollab choose-category " + category.id(), category.color()));
        }
    }

    private static LabelHit findMajorityLabel(SelectionManager selection) {
        BlockPos min = selection.getMin();
        BlockPos max = selection.getMax();
        long selectedVolume = volume(min, max);
        if (selectedVolume <= 0) return null;

        CollaborationLabelOverlay.RemoteLabel best = null;
        long bestOverlap = 0;
        boolean bestExact = false;
        for (CollaborationLabelOverlay.RemoteLabel label : CollaborationLabelOverlay.labels()) {
            if (!label.hasMask()) continue;
            long exact = ProposalMaskClient.exactOverlap(min, max, label);
            long overlap = exact >= 0 ? exact : overlapVolume(min, max, label);
            if (overlap > bestOverlap) {
                best = label;
                bestOverlap = overlap;
                bestExact = exact >= 0;
            }
        }

        if (best == null || bestOverlap * 2 < selectedVolume) {
            return null;
        }
        if (bestExact) {
            ProposalMaskClient.setSelectedId(best.id());
        }
        return new LabelHit(best, bestOverlap, selectedVolume);
    }

    private static long overlapVolume(BlockPos min, BlockPos max, CollaborationLabelOverlay.RemoteLabel label) {
        int x0 = Math.max(min.getX(), label.x());
        int y0 = Math.max(min.getY(), label.y());
        int z0 = Math.max(min.getZ(), label.z());
        int x1 = Math.min(max.getX(), label.maxXInclusive());
        int y1 = Math.min(max.getY(), label.maxYInclusive());
        int z1 = Math.min(max.getZ(), label.maxZInclusive());
        if (x0 > x1 || y0 > y1 || z0 > z1) return 0;
        return (long) (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1);
    }

    private static long volume(BlockPos min, BlockPos max) {
        return (long) (max.getX() - min.getX() + 1)
                * (max.getY() - min.getY() + 1)
                * (max.getZ() - min.getZ() + 1);
    }

    private static String nextLabelId(String category) {
        String base = category + "-" + Long.toUnsignedString(System.currentTimeMillis(), 36);
        int suffix = base.equals(lastGeneratedBaseId) ? lastGeneratedSuffix + 1 : 1;
        String id = suffix == 1 ? base : base + "-" + suffix;
        while (CollaborationLabelOverlay.containsId(id) || id.equals(CollaborationClient.sessionId())) {
            suffix++;
            id = base + "-" + suffix;
        }
        lastGeneratedBaseId = base;
        lastGeneratedSuffix = suffix;
        return id;
    }

    private static Category categoryById(String id) {
        String normalized = id == null ? "" : id.toLowerCase(Locale.ROOT);
        for (Category category : CATEGORIES) {
            if (category.id().equals(normalized)) return category;
        }
        return null;
    }

    private static MutableComponent prefixed(String text) {
        return Component.literal("[MCwL] ")
                .withStyle(ChatFormatting.AQUA)
                .append(Component.literal(text).withStyle(ChatFormatting.WHITE));
    }

    private static MutableComponent button(String text, String command, ChatFormatting color) {
        return Component.literal("[" + text + "]")
                .withStyle(style -> style
                        .withColor(color)
                        .withUnderlined(true)
                        .withClickEvent(new ClickEvent.RunCommand(command)));
    }

    private static void send(Component component) {
        Minecraft client = Minecraft.getInstance();
        if (client.player != null) {
            client.player.displayClientMessage(component, false);
        }
    }

    private enum CategoryAction {
        CREATE_LABEL,
        SET_ACTIVE_LABEL
    }

    private record Category(String id, ChatFormatting color) {
    }

    private record LabelHit(CollaborationLabelOverlay.RemoteLabel label, long overlap, long selectedVolume) {
    }

    private LabelWorkflow() {
    }
}
