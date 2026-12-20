package com.mcwiz.bukkit;

import org.bukkit.block.Block;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.block.BlockBreakEvent;
import org.bukkit.event.block.BlockBurnEvent;
import org.bukkit.event.block.BlockExplodeEvent;
import org.bukkit.event.block.BlockMultiPlaceEvent;
import org.bukkit.event.block.BlockPlaceEvent;
import org.bukkit.event.entity.EntityExplodeEvent;

/**
 * Tells the scanner where blocks change.
 *
 * <p>Only changes that make or unmake a build are followed: blocks placed and broken by players,
 * explosions, and fire. Fluids, growth, pistons, and falling blocks are left out on purpose: they
 * fire all the time around farms and would keep the same tiles on the list for ever, while what
 * they change is not what the detector looks at. Edits by WorldEdit and by {@code /fill} raise no
 * event at all; a block log (CoreProtect) or {@code /mcwiz scan here} covers those.
 */
final class ChangeListener implements Listener {
    private final ScanService scanner;

    ChangeListener(ScanService scanner) {
        this.scanner = scanner;
    }

    private void changed(Block block) {
        scanner.blockChanged(block.getWorld().getName(), block.getX(), block.getY(), block.getZ(),
                System.currentTimeMillis() / 1000);
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onPlace(BlockPlaceEvent event) {
        if (event instanceof BlockMultiPlaceEvent) {
            ((BlockMultiPlaceEvent) event).getReplacedBlockStates().forEach(state -> changed(state.getBlock()));
        } else {
            changed(event.getBlock());
        }
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onBreak(BlockBreakEvent event) {
        changed(event.getBlock());
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onBurn(BlockBurnEvent event) {
        changed(event.getBlock());
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onExplode(BlockExplodeEvent event) {
        event.blockList().forEach(this::changed);
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onExplode(EntityExplodeEvent event) {
        event.blockList().forEach(this::changed);
    }
}
