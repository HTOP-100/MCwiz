package com.mcwiz.index;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.junit.jupiter.api.Test;

import java.io.InputStreamReader;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.Base64;
import java.util.BitSet;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The fixture is written by the Python side and read by its tests too
 * ({@code data-pipeline/tests/test_index.py}). A bit order that differs between the two languages
 * fails here, not in somebody's world.
 */
class MaskCodecTest {
    private static JsonObject fixture() throws Exception {
        try (Reader reader = new InputStreamReader(
                MaskCodecTest.class.getResourceAsStream("/index_masks.json"), StandardCharsets.UTF_8)) {
            return JsonParser.parseReader(reader).getAsJsonObject();
        }
    }

    private static String sha256(byte[] bytes) throws Exception {
        StringBuilder hex = new StringBuilder();
        for (byte b : MessageDigest.getInstance("SHA-256").digest(bytes)) {
            hex.append(String.format("%02x", b));
        }
        return hex.toString();
    }

    @Test
    void bitOfAVoxelIsXThenYThenZ() {
        assertEquals((1 * 64 + 2) * 64 + 3, MaskCodec.voxelBit(1, 2, 3));
        int bit = MaskCodec.voxelBit(17, 40, 5);
        assertEquals(17, MaskCodec.bitX(bit));
        assertEquals(40, MaskCodec.bitY(bit));
        assertEquals(5, MaskCodec.bitZ(bit));
        assertEquals(1 * 64 + 3, MaskCodec.columnBit(1, 3));
    }

    @Test
    void tileMaskOfThePythonSideDecodesToItsVoxels() throws Exception {
        JsonObject tile = fixture().getAsJsonObject("tile");
        BitSet expected = new BitSet();
        for (JsonElement voxel : tile.getAsJsonArray("voxels")) {
            JsonArray xyz = voxel.getAsJsonArray();
            expected.set(MaskCodec.voxelBit(xyz.get(0).getAsInt(), xyz.get(1).getAsInt(), xyz.get(2).getAsInt()));
        }

        BitSet decoded = MaskCodec.decodeBits(Base64.getDecoder().decode(tile.get("blob_base64").getAsString()));

        assertEquals(expected, decoded);
    }

    @Test
    void tileMaskIsEncodedToTheBytesThePythonSideWrites() throws Exception {
        JsonObject tile = fixture().getAsJsonObject("tile");
        BitSet mask = new BitSet();
        for (JsonElement voxel : tile.getAsJsonArray("voxels")) {
            JsonArray xyz = voxel.getAsJsonArray();
            mask.set(MaskCodec.voxelBit(xyz.get(0).getAsInt(), xyz.get(1).getAsInt(), xyz.get(2).getAsInt()));
        }

        byte[] raw = MaskCodec.inflate(MaskCodec.encodeBits(mask, MaskCodec.TILE_VOXELS));

        // The compressed bytes may differ between two zlib builds; what they inflate to may not.
        assertEquals(MaskCodec.TILE_VOXELS / 8, raw.length);
        assertEquals(tile.get("raw_sha256").getAsString(), sha256(raw));
    }

    @Test
    void columnMaskMatchesThePythonSideBothWays() throws Exception {
        JsonObject columns = fixture().getAsJsonObject("columns");
        BitSet expected = new BitSet();
        for (JsonElement column : columns.getAsJsonArray("marked")) {
            JsonArray xz = column.getAsJsonArray();
            expected.set(MaskCodec.columnBit(xz.get(0).getAsInt(), xz.get(1).getAsInt()));
        }

        assertEquals(expected, MaskCodec.decodeBits(Base64.getDecoder().decode(columns.get("blob_base64").getAsString())));
        assertEquals(columns.get("raw_sha256").getAsString(),
                sha256(MaskCodec.inflate(MaskCodec.encodeBits(expected, MaskCodec.TILE_COLUMNS))));
    }

    @Test
    void kindsMatchThePythonSideBothWays() throws Exception {
        JsonObject kinds = fixture().getAsJsonObject("kinds");
        JsonArray values = kinds.getAsJsonArray("values");
        int[] expected = new int[values.size()];
        for (int i = 0; i < expected.length; i++) {
            expected[i] = values.get(i).getAsInt();
        }

        assertArrayEquals(expected, MaskCodec.decodeKinds(Base64.getDecoder().decode(kinds.get("blob_base64").getAsString())));
        StringBuilder hex = new StringBuilder();
        for (byte b : MaskCodec.inflate(MaskCodec.encodeKinds(expected))) {
            hex.append(String.format("%02x", b));
        }
        assertEquals(kinds.get("raw_hex").getAsString(), hex.toString());
    }

    @Test
    void missingBlobIsAnEmptyMask() {
        assertTrue(MaskCodec.decodeBits(null).isEmpty());
        assertEquals(0, MaskCodec.decodeKinds(null).length);
    }
}
