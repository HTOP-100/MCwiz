package com.mcwiz.bukkit;

import java.util.List;

/**
 * A log of block changes kept by another plugin, as far as MCwiz has a use for it.
 *
 * <p>MCwiz never needs one. With one it knows who placed the blocks of a build, and it hears of
 * changes that raise no event on the server, such as edits by WorldEdit.
 */
interface BlockLog {
    /**
     * One logged change of a block.
     *
     * @param at         unix seconds
     * @param placed     true for a block placed, false for one removed
     * @param rolledBack whether the log has since undone the change
     */
    record Change(String world, int x, int y, int z, long at, String user, boolean placed, boolean rolledBack) {
    }

    String name();

    /** The changes of the last {@code seconds} by any of {@code users}, in no particular order. */
    List<Change> recent(int seconds, List<String> users) throws Exception;

    /**
     * Every change the log holds in the columns within {@code radius} blocks of a point, at any
     * height and of any age, in no particular order.
     */
    List<Change> history(String world, int x, int z, int radius) throws Exception;
}
