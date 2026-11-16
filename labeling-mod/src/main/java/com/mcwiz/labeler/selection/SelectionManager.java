package com.mcwiz.labeler.selection;

import net.minecraft.core.BlockPos;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Block;
import org.jetbrains.annotations.Nullable;

import java.util.ArrayDeque;
import java.util.BitSet;
import java.util.Deque;

public class SelectionManager {
    private static final int MAX_MASK_VOLUME = 8_388_608;
    private static final int MAX_UNDO_STEPS = 16;

    private @Nullable BlockPos pos1;
    private @Nullable BlockPos pos2;
    private @Nullable BlockPos maskOrigin;
    private int maskWidth;
    private int maskHeight;
    private int maskLength;
    private @Nullable BitSet mask;
    private final Deque<MaskSnapshot> undoStack = new ArrayDeque<>();
    private long revision;

    public void setPos1(BlockPos pos) {
        this.pos1 = pos.immutable();
        revision++;
    }

    public void setPos2(BlockPos pos) {
        this.pos2 = pos.immutable();
        revision++;
    }

    public @Nullable BlockPos getPos1() {
        return pos1;
    }

    public @Nullable BlockPos getPos2() {
        return pos2;
    }

    public boolean isComplete() {
        return pos1 != null && pos2 != null;
    }

    public BlockPos getMin() {
        if (!isComplete()) throw new IllegalStateException("Selection incomplete");
        return new BlockPos(
                Math.min(pos1.getX(), pos2.getX()),
                Math.min(pos1.getY(), pos2.getY()),
                Math.min(pos1.getZ(), pos2.getZ())
        );
    }

    public BlockPos getMax() {
        if (!isComplete()) throw new IllegalStateException("Selection incomplete");
        return new BlockPos(
                Math.max(pos1.getX(), pos2.getX()),
                Math.max(pos1.getY(), pos2.getY()),
                Math.max(pos1.getZ(), pos2.getZ())
        );
    }

    public int getWidth() { return getMax().getX() - getMin().getX() + 1; }
    public int getHeight() { return getMax().getY() - getMin().getY() + 1; }
    public int getLength() { return getMax().getZ() - getMin().getZ() + 1; }

    public long getRevision() {
        return revision;
    }

    public boolean hasExportVolume() {
        return hasMask() || isComplete();
    }

    public boolean hasAnyPosition() {
        return pos1 != null || pos2 != null;
    }

    public boolean hasPreviewVolume() {
        return hasExportVolume() || hasAnyPosition();
    }

    public BlockPos getPreviewMin() {
        if (hasExportVolume()) return getExportMin();
        if (pos1 != null) return pos1;
        if (pos2 != null) return pos2;
        throw new IllegalStateException("No preview position");
    }

    public int getPreviewWidth() {
        return hasExportVolume() ? getExportWidth() : 1;
    }

    public int getPreviewHeight() {
        return hasExportVolume() ? getExportHeight() : 1;
    }

    public int getPreviewLength() {
        return hasExportVolume() ? getExportLength() : 1;
    }

    public BlockPos getExportMin() {
        if (hasMask()) return maskOrigin;
        return getMin();
    }

    public BlockPos getExportMax() {
        if (hasMask()) {
            return new BlockPos(
                    maskOrigin.getX() + maskWidth - 1,
                    maskOrigin.getY() + maskHeight - 1,
                    maskOrigin.getZ() + maskLength - 1
            );
        }
        return getMax();
    }

    public int getExportWidth() {
        return hasMask() ? maskWidth : getWidth();
    }

    public int getExportHeight() {
        return hasMask() ? maskHeight : getHeight();
    }

    public int getExportLength() {
        return hasMask() ? maskLength : getLength();
    }

    public boolean hasMask() {
        return mask != null && maskOrigin != null;
    }

    public BlockPos getMaskOrigin() {
        if (!hasMask()) throw new IllegalStateException("Mask is not active");
        return maskOrigin;
    }

    public int getMaskWidth() {
        if (!hasMask()) throw new IllegalStateException("Mask is not active");
        return maskWidth;
    }

    public int getMaskHeight() {
        if (!hasMask()) throw new IllegalStateException("Mask is not active");
        return maskHeight;
    }

    public int getMaskLength() {
        if (!hasMask()) throw new IllegalStateException("Mask is not active");
        return maskLength;
    }

    public int getMaskVolume() {
        if (!hasMask()) return 0;
        return maskWidth * maskHeight * maskLength;
    }

    public int getIncludedBlockCount() {
        if (!hasMask()) return 0;
        return mask.cardinality();
    }

    public void replaceMaskFromServer(BlockPos origin, int width, int height, int length, byte[] maskBytes) {
        if (width <= 0 || height <= 0 || length <= 0) {
            throw new IllegalArgumentException("Server mask dimensions must be positive");
        }

        int volume = checkedVolume(width, height, length);
        BitSet serverMask = BitSet.valueOf(maskBytes);
        if (serverMask.length() > volume) {
            serverMask.clear(volume, serverMask.length());
        }

        maskOrigin = origin.immutable();
        maskWidth = width;
        maskHeight = height;
        maskLength = length;
        mask = serverMask;
        pos1 = maskOrigin;
        pos2 = getExportMax();
        undoStack.clear();
        revision++;
    }

    public int captureMaskFromSelection() {
        if (!isComplete()) throw new IllegalStateException("Selection incomplete");

        int width = getWidth();
        int height = getHeight();
        int length = getLength();
        int volume = checkedVolume(width, height, length);

        maskOrigin = getMin();
        maskWidth = width;
        maskHeight = height;
        maskLength = length;
        mask = new BitSet(volume);
        mask.set(0, volume);
        undoStack.clear();
        revision++;
        return volume;
    }

    public int captureEmptyMaskFromSelection() {
        if (!isComplete()) throw new IllegalStateException("Selection incomplete");

        int width = getWidth();
        int height = getHeight();
        int length = getLength();
        int volume = checkedVolume(width, height, length);

        maskOrigin = getMin();
        maskWidth = width;
        maskHeight = height;
        maskLength = length;
        mask = new BitSet(volume);
        undoStack.clear();
        revision++;
        return volume;
    }

    public int includeSelectionInMask() {
        return setSelectionInMask(true);
    }

    public int excludeSelectionFromMask() {
        return setSelectionInMask(false);
    }

    public boolean undoMaskEdit() {
        if (undoStack.isEmpty()) return false;
        MaskSnapshot snapshot = undoStack.pop();
        maskOrigin = snapshot.origin;
        maskWidth = snapshot.width;
        maskHeight = snapshot.height;
        maskLength = snapshot.length;
        mask = (BitSet) snapshot.mask.clone();
        revision++;
        return true;
    }

    public boolean trimMaskToNonAir(Level level) {
        requireMask();

        int minX = Integer.MAX_VALUE;
        int minY = Integer.MAX_VALUE;
        int minZ = Integer.MAX_VALUE;
        int maxX = Integer.MIN_VALUE;
        int maxY = Integer.MIN_VALUE;
        int maxZ = Integer.MIN_VALUE;

        for (int y = 0; y < maskHeight; y++) {
            for (int z = 0; z < maskLength; z++) {
                for (int x = 0; x < maskWidth; x++) {
                    if (!isMaskIncluded(x, y, z)) continue;
                    BlockPos worldPos = new BlockPos(
                            maskOrigin.getX() + x,
                            maskOrigin.getY() + y,
                            maskOrigin.getZ() + z
                    );
                    if (level.getBlockState(worldPos).isAir()) continue;

                    minX = Math.min(minX, x);
                    minY = Math.min(minY, y);
                    minZ = Math.min(minZ, z);
                    maxX = Math.max(maxX, x);
                    maxY = Math.max(maxY, y);
                    maxZ = Math.max(maxZ, z);
                }
            }
        }

        if (minX == Integer.MAX_VALUE) return false;

        pushUndo();

        int newWidth = maxX - minX + 1;
        int newHeight = maxY - minY + 1;
        int newLength = maxZ - minZ + 1;
        checkedVolume(newWidth, newHeight, newLength);
        BitSet newMask = new BitSet(newWidth * newHeight * newLength);

        for (int y = 0; y < newHeight; y++) {
            for (int z = 0; z < newLength; z++) {
                for (int x = 0; x < newWidth; x++) {
                    if (isMaskIncluded(x + minX, y + minY, z + minZ)) {
                        newMask.set(index(x, y, z, newWidth, newLength));
                    }
                }
            }
        }

        maskOrigin = new BlockPos(
                maskOrigin.getX() + minX,
                maskOrigin.getY() + minY,
                maskOrigin.getZ() + minZ
        );
        maskWidth = newWidth;
        maskHeight = newHeight;
        maskLength = newLength;
        mask = newMask;
        pos1 = maskOrigin;
        pos2 = getExportMax();
        revision++;
        return true;
    }

    public boolean isMaskIncluded(int localX, int localY, int localZ) {
        requireMask();
        if (localX < 0 || localX >= maskWidth
                || localY < 0 || localY >= maskHeight
                || localZ < 0 || localZ >= maskLength) {
            return false;
        }
        return mask.get(index(localX, localY, localZ, maskWidth, maskLength));
    }

    public int setBlockInMask(BlockPos worldPos, boolean included) {
        requireMask();

        int localX = worldPos.getX() - maskOrigin.getX();
        int localY = worldPos.getY() - maskOrigin.getY();
        int localZ = worldPos.getZ() - maskOrigin.getZ();
        if (localX < 0 || localX >= maskWidth
                || localY < 0 || localY >= maskHeight
                || localZ < 0 || localZ >= maskLength) {
            return 0;
        }

        int idx = index(localX, localY, localZ, maskWidth, maskLength);
        if (mask.get(idx) == included) {
            return 0;
        }

        pushUndo();
        mask.set(idx, included);
        revision++;
        return 1;
    }

    public int includeBlockExpandingMask(BlockPos worldPos) {
        requireMask();
        if (isInsideMask(worldPos)) {
            return setBlockInMask(worldPos, true);
        }

        BlockPos oldMin = maskOrigin;
        BlockPos oldMax = getExportMax();
        BlockPos newMin = new BlockPos(
                Math.min(oldMin.getX(), worldPos.getX()),
                Math.min(oldMin.getY(), worldPos.getY()),
                Math.min(oldMin.getZ(), worldPos.getZ())
        );
        BlockPos newMax = new BlockPos(
                Math.max(oldMax.getX(), worldPos.getX()),
                Math.max(oldMax.getY(), worldPos.getY()),
                Math.max(oldMax.getZ(), worldPos.getZ())
        );

        pushUndo();
        resizeMaskToBounds(newMin, newMax);
        int idx = index(
                worldPos.getX() - maskOrigin.getX(),
                worldPos.getY() - maskOrigin.getY(),
                worldPos.getZ() - maskOrigin.getZ(),
                maskWidth,
                maskLength
        );
        mask.set(idx, true);
        revision++;
        return 1;
    }

    public int expandMaskToSelection() {
        requireMask();
        if (!isComplete()) throw new IllegalStateException("Selection incomplete");

        BlockPos oldMin = maskOrigin;
        BlockPos oldMax = getExportMax();
        BlockPos selectionMin = getMin();
        BlockPos selectionMax = getMax();
        BlockPos newMin = new BlockPos(
                Math.min(oldMin.getX(), selectionMin.getX()),
                Math.min(oldMin.getY(), selectionMin.getY()),
                Math.min(oldMin.getZ(), selectionMin.getZ())
        );
        BlockPos newMax = new BlockPos(
                Math.max(oldMax.getX(), selectionMax.getX()),
                Math.max(oldMax.getY(), selectionMax.getY()),
                Math.max(oldMax.getZ(), selectionMax.getZ())
        );

        if (newMin.equals(oldMin) && newMax.equals(oldMax)) return 0;

        int oldVolume = getMaskVolume();
        pushUndo();
        resizeMaskToBounds(newMin, newMax);
        revision++;
        return getMaskVolume() - oldVolume;
    }

    public int unmaskSelectionFace() {
        requireMask();
        if (!isComplete()) throw new IllegalStateException("Selection incomplete");

        BlockPos maskMin = maskOrigin;
        BlockPos maskMax = getExportMax();
        BlockPos selectionMin = getMin();
        BlockPos selectionMax = getMax();

        int ix0 = Math.max(selectionMin.getX(), maskMin.getX());
        int iy0 = Math.max(selectionMin.getY(), maskMin.getY());
        int iz0 = Math.max(selectionMin.getZ(), maskMin.getZ());
        int ix1 = Math.min(selectionMax.getX(), maskMax.getX());
        int iy1 = Math.min(selectionMax.getY(), maskMax.getY());
        int iz1 = Math.min(selectionMax.getZ(), maskMax.getZ());

        if (ix0 > ix1 || iy0 > iy1 || iz0 > iz1) {
            throw new IllegalArgumentException(fullFaceMessage());
        }

        BlockPos newMin = maskMin;
        BlockPos newMax = maskMax;
        boolean matched = false;

        if (covers(iy0, iy1, maskMin.getY(), maskMax.getY())
                && covers(iz0, iz1, maskMin.getZ(), maskMax.getZ())) {
            if (ix0 == maskMin.getX() && ix1 < maskMax.getX()) {
                newMin = new BlockPos(ix1 + 1, maskMin.getY(), maskMin.getZ());
                matched = true;
            } else if (ix1 == maskMax.getX() && ix0 > maskMin.getX()) {
                newMax = new BlockPos(ix0 - 1, maskMax.getY(), maskMax.getZ());
                matched = true;
            }
        }

        if (!matched && covers(ix0, ix1, maskMin.getX(), maskMax.getX())
                && covers(iz0, iz1, maskMin.getZ(), maskMax.getZ())) {
            if (iy0 == maskMin.getY() && iy1 < maskMax.getY()) {
                newMin = new BlockPos(maskMin.getX(), iy1 + 1, maskMin.getZ());
                matched = true;
            } else if (iy1 == maskMax.getY() && iy0 > maskMin.getY()) {
                newMax = new BlockPos(maskMax.getX(), iy0 - 1, maskMax.getZ());
                matched = true;
            }
        }

        if (!matched && covers(ix0, ix1, maskMin.getX(), maskMax.getX())
                && covers(iy0, iy1, maskMin.getY(), maskMax.getY())) {
            if (iz0 == maskMin.getZ() && iz1 < maskMax.getZ()) {
                newMin = new BlockPos(maskMin.getX(), maskMin.getY(), iz1 + 1);
                matched = true;
            } else if (iz1 == maskMax.getZ() && iz0 > maskMin.getZ()) {
                newMax = new BlockPos(maskMax.getX(), maskMax.getY(), iz0 - 1);
                matched = true;
            }
        }

        if (!matched) {
            throw new IllegalArgumentException(fullFaceMessage());
        }

        int oldIncluded = getIncludedBlockCount();
        pushUndo();
        resizeMaskToBounds(newMin, newMax);
        revision++;
        return oldIncluded - getIncludedBlockCount();
    }

    public int setSelectionBlockInMask(Level level, Block block, boolean included) {
        requireMask();
        if (!isComplete()) throw new IllegalStateException("Selection incomplete");

        return setBoxBlockInMask(level, block, included, getMin(), getMax());
    }

    public int setBoxBlockInMask(Level level, Block block, boolean included, BlockPos min, BlockPos max) {
        requireMask();

        int x0 = Math.max(min.getX(), maskOrigin.getX()) - maskOrigin.getX();
        int y0 = Math.max(min.getY(), maskOrigin.getY()) - maskOrigin.getY();
        int z0 = Math.max(min.getZ(), maskOrigin.getZ()) - maskOrigin.getZ();
        int x1 = Math.min(max.getX(), maskOrigin.getX() + maskWidth - 1) - maskOrigin.getX();
        int y1 = Math.min(max.getY(), maskOrigin.getY() + maskHeight - 1) - maskOrigin.getY();
        int z1 = Math.min(max.getZ(), maskOrigin.getZ() + maskLength - 1) - maskOrigin.getZ();

        if (x0 > x1 || y0 > y1 || z0 > z1) return 0;

        boolean undoPushed = false;
        int changed = 0;
        for (int y = y0; y <= y1; y++) {
            for (int z = z0; z <= z1; z++) {
                for (int x = x0; x <= x1; x++) {
                    BlockPos worldPos = new BlockPos(
                            maskOrigin.getX() + x,
                            maskOrigin.getY() + y,
                            maskOrigin.getZ() + z
                    );
                    if (!level.getBlockState(worldPos).is(block)) continue;

                    int idx = index(x, y, z, maskWidth, maskLength);
                    if (mask.get(idx) == included) continue;

                    if (!undoPushed) {
                        pushUndo();
                        undoPushed = true;
                    }
                    mask.set(idx, included);
                    changed++;
                }
            }
        }
        if (changed > 0) {
            revision++;
        }
        return changed;
    }

    public void clearMask() {
        maskOrigin = null;
        maskWidth = 0;
        maskHeight = 0;
        maskLength = 0;
        mask = null;
        undoStack.clear();
        revision++;
    }

    public void clearSelectionBox() {
        pos1 = null;
        pos2 = null;
        revision++;
    }

    public void clear() {
        pos1 = null;
        pos2 = null;
        clearMask();
    }

    private int setSelectionInMask(boolean included) {
        requireMask();
        if (!isComplete()) throw new IllegalStateException("Selection incomplete");

        BlockPos min = getMin();
        BlockPos max = getMax();

        int x0 = Math.max(min.getX(), maskOrigin.getX()) - maskOrigin.getX();
        int y0 = Math.max(min.getY(), maskOrigin.getY()) - maskOrigin.getY();
        int z0 = Math.max(min.getZ(), maskOrigin.getZ()) - maskOrigin.getZ();
        int x1 = Math.min(max.getX(), maskOrigin.getX() + maskWidth - 1) - maskOrigin.getX();
        int y1 = Math.min(max.getY(), maskOrigin.getY() + maskHeight - 1) - maskOrigin.getY();
        int z1 = Math.min(max.getZ(), maskOrigin.getZ() + maskLength - 1) - maskOrigin.getZ();

        if (x0 > x1 || y0 > y1 || z0 > z1) return 0;

        pushUndo();
        int changed = 0;
        for (int y = y0; y <= y1; y++) {
            for (int z = z0; z <= z1; z++) {
                for (int x = x0; x <= x1; x++) {
                    int idx = index(x, y, z, maskWidth, maskLength);
                    boolean old = mask.get(idx);
                    if (old != included) {
                        mask.set(idx, included);
                        changed++;
                    }
                }
            }
        }
        if (changed > 0) {
            revision++;
        }
        return changed;
    }

    private void requireMask() {
        if (!hasMask()) throw new IllegalStateException("Mask is not active");
    }

    private boolean isInsideMask(BlockPos worldPos) {
        return worldPos.getX() >= maskOrigin.getX()
                && worldPos.getX() < maskOrigin.getX() + maskWidth
                && worldPos.getY() >= maskOrigin.getY()
                && worldPos.getY() < maskOrigin.getY() + maskHeight
                && worldPos.getZ() >= maskOrigin.getZ()
                && worldPos.getZ() < maskOrigin.getZ() + maskLength;
    }

    private void resizeMaskToBounds(BlockPos newMin, BlockPos newMax) {
        int newWidth = newMax.getX() - newMin.getX() + 1;
        int newHeight = newMax.getY() - newMin.getY() + 1;
        int newLength = newMax.getZ() - newMin.getZ() + 1;
        checkedVolume(newWidth, newHeight, newLength);

        BitSet oldMask = mask;
        BlockPos oldOrigin = maskOrigin;
        int oldWidth = maskWidth;
        int oldLength = maskLength;
        BitSet newMask = new BitSet(newWidth * newHeight * newLength);

        for (int oldIdx = oldMask.nextSetBit(0); oldIdx >= 0; oldIdx = oldMask.nextSetBit(oldIdx + 1)) {
            int oldX = oldIdx % oldWidth;
            int oldYz = oldIdx / oldWidth;
            int oldZ = oldYz % oldLength;
            int oldY = oldYz / oldLength;

            int worldX = oldOrigin.getX() + oldX;
            int worldY = oldOrigin.getY() + oldY;
            int worldZ = oldOrigin.getZ() + oldZ;
            if (worldX < newMin.getX() || worldX > newMax.getX()
                    || worldY < newMin.getY() || worldY > newMax.getY()
                    || worldZ < newMin.getZ() || worldZ > newMax.getZ()) {
                continue;
            }

            int newX = worldX - newMin.getX();
            int newY = worldY - newMin.getY();
            int newZ = worldZ - newMin.getZ();
            newMask.set(index(newX, newY, newZ, newWidth, newLength));
        }

        maskOrigin = newMin;
        maskWidth = newWidth;
        maskHeight = newHeight;
        maskLength = newLength;
        mask = newMask;
        pos1 = maskOrigin;
        pos2 = getExportMax();
    }

    private static boolean covers(int min, int max, int requiredMin, int requiredMax) {
        return min == requiredMin && max == requiredMax;
    }

    private static String fullFaceMessage() {
        return "Selection must cover a full face of the mask. Press O to hide these specific blocks from the mask.";
    }

    private void pushUndo() {
        requireMask();
        undoStack.push(new MaskSnapshot((BitSet) mask.clone(), maskOrigin, maskWidth, maskHeight, maskLength));
        while (undoStack.size() > MAX_UNDO_STEPS) {
            undoStack.removeLast();
        }
    }

    private static int checkedVolume(int width, int height, int length) {
        long volume = (long) width * height * length;
        if (volume > MAX_MASK_VOLUME) {
            throw new IllegalArgumentException(
                    "Selection too large for editable mask: " + volume + " blocks; max is " + MAX_MASK_VOLUME
            );
        }
        return (int) volume;
    }

    private static int index(int x, int y, int z, int width, int length) {
        return (y * length + z) * width + x;
    }

    private record MaskSnapshot(BitSet mask, BlockPos origin, int width, int height, int length) {
    }
}
