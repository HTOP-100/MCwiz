package com.mcwiz.labeler.paper;

record RawMaskTile(
        String cacheVersion,
        String mode,
        int chunkX,
        int chunkZ,
        int yMin,
        int yCount,
        boolean present,
        int includedCount,
        int uncompressedBytes,
        byte[] compressedBytes) {

    static RawMaskTile missing(String cacheVersion, String mode, int chunkX, int chunkZ, int yMin, int yCount) {
        return new RawMaskTile(cacheVersion, mode, chunkX, chunkZ, yMin, yCount, false, 0, 0, new byte[0]);
    }
}
