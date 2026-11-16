package com.mcwiz.labeler.paper;

public record RegionKey(int rx, int rz) {

    public static RegionKey fromBlock(int blockX, int blockZ) {
        return new RegionKey(Math.floorDiv(blockX, 512), Math.floorDiv(blockZ, 512));
    }

    public String jsonlFileName() {
        return "r." + rx + "." + rz + ".jsonl";
    }
}
