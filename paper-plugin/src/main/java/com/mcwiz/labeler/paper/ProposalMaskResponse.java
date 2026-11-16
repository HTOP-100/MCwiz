package com.mcwiz.labeler.paper;

record ProposalMaskResponse(
        String id,
        long revision,
        boolean present,
        int originX,
        int originY,
        int originZ,
        int width,
        int height,
        int length,
        int includedCount,
        String visualLayer,
        String category,
        int uncompressedBytes,
        byte[] compressedBytes) {

    static ProposalMaskResponse missing(String id, long revision) {
        return new ProposalMaskResponse(
                id,
                revision,
                false,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                "manual",
                "",
                0,
                new byte[0]);
    }
}
