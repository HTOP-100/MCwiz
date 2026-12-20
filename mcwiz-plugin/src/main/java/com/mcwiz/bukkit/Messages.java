package com.mcwiz.bukkit;

import com.mcwiz.index.IndexObject;
import com.mcwiz.index.IndexStore;
import com.mcwiz.query.TimeSpan;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.TextComponent;
import net.kyori.adventure.text.event.ClickEvent;
import net.kyori.adventure.text.event.HoverEvent;
import net.kyori.adventure.text.format.NamedTextColor;
import net.kyori.adventure.text.format.TextColor;

import java.util.List;
import java.util.Locale;

/** What the plugin says, in one place and in one look: a header rule, grey labels, white values. */
final class Messages {
    static final TextColor ACCENT = NamedTextColor.AQUA;
    static final TextColor LABEL = NamedTextColor.GRAY;
    static final TextColor VALUE = NamedTextColor.WHITE;
    static final TextColor ERROR = NamedTextColor.RED;
    static final String PREFIX = "MCwiz";

    private Messages() {
    }

    static Component header(String title) {
        return Component.text("----- ", LABEL)
                .append(Component.text(title, ACCENT))
                .append(Component.text(" -----", LABEL));
    }

    static Component info(String text) {
        return Component.text(PREFIX + " ", ACCENT).append(Component.text("- " + text, VALUE));
    }

    static Component error(String text) {
        return Component.text(PREFIX + " ", ACCENT).append(Component.text("- " + text, ERROR));
    }

    static Component pair(String label, String value) {
        return Component.text(label + ": ", LABEL).append(Component.text(value, VALUE));
    }

    static String blocks(int count) {
        return String.format(Locale.ROOT, "%,d", count) + (count == 1 ? " block" : " blocks");
    }

    static String ago(long now, long then) {
        return then <= 0 ? "unknown" : TimeSpan.describe(Math.max(now - then, 0)) + " ago";
    }

    /** {@code stone_bricks 41%, wood_planks 22%}: the leading materials of an object. */
    static String materials(List<IndexStore.MaterialShare> shares, int voxels, int limit) {
        StringBuilder out = new StringBuilder();
        int shown = 0;
        for (IndexStore.MaterialShare share : shares) {
            if (shown == limit) {
                break;
            }
            long percent = Math.round(100.0 * share.voxels() / Math.max(voxels, 1));
            if (percent < 1 && shown > 0) {
                break;
            }
            if (out.length() > 0) {
                out.append(", ");
            }
            out.append(share.material()).append(' ').append(Math.max(percent, 1)).append('%');
            shown++;
        }
        return out.toString();
    }

    /**
     * One line of a lookup: id, size, place, distance, materials. Clicking it teleports, which is
     * what somebody reading a list of builds wants next.
     */
    static Component objectLine(IndexObject object, List<IndexStore.MaterialShare> shares, Double distance,
                                boolean showWorld) {
        TextComponent.Builder line = Component.text();
        line.append(Component.text("#" + object.id(), ACCENT));
        line.append(Component.text(" " + blocks(object.voxels()), VALUE));
        line.append(Component.text(" " + object.sizeX() + "x" + object.sizeY() + "x" + object.sizeZ(), LABEL));
        line.append(Component.text(String.format(Locale.ROOT, " x%d y%d z%d",
                Math.round(object.centreX()), Math.round(object.centreY()), Math.round(object.centreZ())), VALUE));
        if (showWorld) {
            line.append(Component.text(" " + object.world(), LABEL));
        }
        if (distance != null) {
            line.append(Component.text(String.format(Locale.ROOT, " %dm", Math.round(distance)), LABEL));
        }
        String materials = materials(shares, object.voxels(), 3);
        if (!materials.isEmpty()) {
            line.append(Component.text(" " + materials, LABEL));
        }
        return line.build()
                .clickEvent(ClickEvent.runCommand("/mcwiz tp " + object.id()))
                .hoverEvent(HoverEvent.showText(Component.text("Click to teleport. /mcwiz info " + object.id()
                        + " for details, /mcwiz show " + object.id() + " to see its blocks.")));
    }

    static Component pager(int page, int pages, String command) {
        TextComponent.Builder line = Component.text();
        if (page > 1) {
            line.append(Component.text("<< ", ACCENT)
                    .clickEvent(ClickEvent.runCommand(command + " " + (page - 1)))
                    .hoverEvent(HoverEvent.showText(Component.text("Previous page"))));
        }
        line.append(Component.text("Page " + page + "/" + pages, LABEL));
        if (page < pages) {
            line.append(Component.text(" >>", ACCENT)
                    .clickEvent(ClickEvent.runCommand(command + " " + (page + 1)))
                    .hoverEvent(HoverEvent.showText(Component.text("Next page"))));
            line.append(Component.text("  (" + command + " " + (page + 1) + ")", LABEL));
        }
        return line.build();
    }
}
