package com.mcwiz.labeler.gui;

import com.mcwiz.labeler.MCwizLabelerClient;
import com.mcwiz.labeler.export.SchematicExporter;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.EditBox;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.network.chat.Component;

public class LabelSelectorScreen extends Screen {

    private static final String[] CATEGORIES = {
            "residential", "storage", "productive",
            "logistical", "commercial", "decorative", "administrative",
            "infrastructure", "landscape", "excavation", "agriculture",
            "redstone_technical", "industrial", "transport", "event_prop",
            "pixel_art", "mixed_site", "unknown_modified"
    };

    private static final String[] CATEGORY_LABELS = {
            "Residential", "Storage", "Productive",
            "Logistical", "Commercial", "Decorative", "Administrative",
            "Infrastructure", "Landscape", "Excavation", "Agriculture",
            "Redstone", "Industrial", "Transport", "Event Prop",
            "Pixel Art", "Mixed Site", "Unknown Modified"
    };

    private EditBox descriptionField;

    public LabelSelectorScreen() {
        super(Component.literal("Label Structure"));
    }

    @Override
    protected void init() {
        int centerX = this.width / 2;
        int startY = Math.max(32, this.height / 6);
        int buttonWidth = 140;
        int buttonHeight = 20;
        int spacing = 24;

        for (int i = 0; i < CATEGORIES.length; i++) {
            int col = i % 2;
            int row = i / 2;
            int x = centerX - buttonWidth - 4 + col * (buttonWidth + 8);
            int y = startY + row * spacing;

            final String category = CATEGORIES[i];
            this.addRenderableWidget(Button.builder(
                    Component.literal(CATEGORY_LABELS[i]),
                    btn -> onCategorySelected(category)
            ).bounds(x, y, buttonWidth, buttonHeight).build());
        }

        int descY = startY + ((CATEGORIES.length + 1) / 2) * spacing + 16;
        descriptionField = new EditBox(
                this.font, centerX - 150, descY, 300, 20,
                Component.literal("Description (optional)")
        );
        descriptionField.setMaxLength(256);
        descriptionField.setHint(Component.literal("Optional description for training..."));
        this.addRenderableWidget(descriptionField);
    }

    @Override
    public void render(GuiGraphics graphics, int mouseX, int mouseY, float delta) {
        super.render(graphics, mouseX, mouseY, delta);
        graphics.drawCenteredString(this.font, this.title, this.width / 2, this.height / 4 - 20, 0xFFFFFF);

        var sel = MCwizLabelerClient.SELECTION;
        String dims = sel.hasMask()
                ? String.format("Mask: %dx%dx%d, included %d blocks",
                        sel.getMaskWidth(), sel.getMaskHeight(), sel.getMaskLength(), sel.getIncludedBlockCount())
                : String.format("Selection: %dx%dx%d", sel.getWidth(), sel.getHeight(), sel.getLength());
        graphics.drawCenteredString(this.font, dims, this.width / 2, this.height / 4 - 8, 0xAAAAAA);
    }

    private void onCategorySelected(String category) {
        String description = descriptionField.getValue().trim();
        if (description.isEmpty()) description = null;

        SchematicExporter.exportSelection(category, description);
        this.onClose();
    }

    @Override
    public boolean isPauseScreen() {
        return false;
    }
}
