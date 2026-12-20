package com.mcwiz.bukkit;

import com.mcwiz.index.IndexObject;
import com.mcwiz.index.IndexStore;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.event.ClickEvent;
import net.kyori.adventure.text.event.HoverEvent;
import org.bukkit.block.Block;
import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.block.Action;
import org.bukkit.event.player.PlayerInteractEvent;
import org.bukkit.event.player.PlayerQuitEvent;
import org.bukkit.inventory.EquipmentSlot;

import java.util.List;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

/**
 * The inspector: while it is on, clicking a block says which build the block belongs to instead
 * of breaking or using it, the way {@code /co inspect} does.
 */
final class Inspector implements Listener {
    private final McwizPlugin plugin;
    private final Set<UUID> inspecting = ConcurrentHashMap.newKeySet();

    Inspector(McwizPlugin plugin) {
        this.plugin = plugin;
    }

    /** Turns the inspector on or off for a player; returns whether it is on now. */
    boolean toggle(Player player) {
        if (inspecting.remove(player.getUniqueId())) {
            return false;
        }
        inspecting.add(player.getUniqueId());
        return true;
    }

    private record Found(IndexStore.VoxelInfo voxel, IndexObject object, List<IndexStore.MaterialShare> materials,
                         List<IndexStore.Author> authors) {
    }

    @EventHandler(priority = EventPriority.LOWEST)
    public void onInteract(PlayerInteractEvent event) {
        Player player = event.getPlayer();
        if (!inspecting.contains(player.getUniqueId())) {
            return;
        }
        if (event.getAction() != Action.LEFT_CLICK_BLOCK && event.getAction() != Action.RIGHT_CLICK_BLOCK) {
            return;
        }
        Block block = event.getClickedBlock();
        if (block == null) {
            return;
        }
        // The click is spent on the question, whichever hand asked; the answer is given once.
        event.setCancelled(true);
        if (event.getHand() != EquipmentSlot.HAND) {
            return;
        }
        String world = block.getWorld().getName();
        int x = block.getX();
        int y = block.getY();
        int z = block.getZ();
        plugin.ask(player, index -> {
            Integer worldId = index.worldId(world);
            if (worldId == null) {
                throw new IllegalArgumentException("The index holds nothing for the world '" + world + "'.");
            }
            IndexStore.VoxelInfo voxel = index.voxelAt(worldId, x, y, z);
            if (voxel.objectId() == null) {
                return new Found(voxel, null, List.of(), List.of());
            }
            IndexObject object = index.object(voxel.objectId());
            return new Found(voxel, object, index.materials(voxel.objectId(), 3), index.authors(voxel.objectId(), 3));
        }, found -> {
            long now = System.currentTimeMillis() / 1000;
            player.sendMessage(Messages.header("MCwiz Inspector (x" + x + "/y" + y + "/z" + z + ")"));
            if (found.object() != null) {
                IndexObject object = found.object();
                Component line = Component.text("Build #" + object.id(), Messages.ACCENT)
                        .append(Component.text(" " + Messages.blocks(object.voxels()) + ", "
                                + object.sizeX() + "x" + object.sizeY() + "x" + object.sizeZ(), Messages.VALUE))
                        .append(Component.text(" " + Messages.materials(found.materials(), object.voxels(), 3),
                                Messages.LABEL))
                        .clickEvent(ClickEvent.runCommand("/mcwiz info " + object.id()))
                        .hoverEvent(HoverEvent.showText(Component.text("Click for details")));
                player.sendMessage(line);
                if (!found.authors().isEmpty()) {
                    StringBuilder builders = new StringBuilder();
                    for (IndexStore.Author author : found.authors()) {
                        builders.append(builders.length() == 0 ? "" : ", ").append(author.user());
                    }
                    player.sendMessage(Messages.pair("Built by", builders.toString()));
                }
                player.sendMessage(Messages.pair("Last changed", Messages.ago(now, object.updatedAt())));
            } else if (found.voxel().player()) {
                player.sendMessage(Component.text("A block somebody placed, but part of no build: fewer than four"
                        + " blocks together, or away from everything the detector marked.", Messages.VALUE));
            } else if (found.voxel().scannedAt() > 0) {
                player.sendMessage(Component.text("No build here. Scanned "
                        + Messages.ago(now, found.voxel().scannedAt()) + ".", Messages.VALUE));
            } else {
                player.sendMessage(Component.text("This place has not been scanned yet.", Messages.VALUE));
            }
        });
    }

    @EventHandler
    public void onQuit(PlayerQuitEvent event) {
        inspecting.remove(event.getPlayer().getUniqueId());
    }
}
