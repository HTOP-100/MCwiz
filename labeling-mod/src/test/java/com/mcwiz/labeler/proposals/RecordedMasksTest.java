package com.mcwiz.labeler.proposals;

import org.junit.jupiter.api.Test;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.zip.DeflaterOutputStream;
import java.util.zip.ZipFile;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class RecordedMasksTest {
    @Test
    void ignoresTimelineAndIncompleteReplacement() throws IOException {
        ByteArrayOutputStream file = new ByteArrayOutputStream();
        DataOutputStream out = new DataOutputStream(file);
        out.writeInt(5);
        out.writeInt(300);
        out.write(new byte[300]);
        transfer(out, 1, 1, true);
        transfer(out, 2, 2, true);
        transfer(out, 3, 4, false);
        var masks = RecordedMasks.read(new ByteArrayInputStream(file.toByteArray()));
        assertEquals(1, masks.size());
        assertEquals(2, masks.getFirst().revision());
        assertTrue(masks.getFirst().hasLocal(1, 0, 0));
        assertFalse(masks.getFirst().hasLocal(0, 0, 0));
    }

    @Test
    void truncatedPacketDoesNotPublishPartialData() {
        assertThrows(IOException.class, () -> RecordedMasks.read(new ByteArrayInputStream(new byte[1])));
    }

    @Test
    void skylineRecordingUsesOneColourForTheMountain() throws IOException {
        String path = System.getenv("MCWIZ_TEST_SKYLINE");
        assumeTrue(path != null);
        try (ZipFile file = new ZipFile(path);
             var stream = file.getInputStream(file.getEntry("recording.tmcpr"))) {
            var masks = RecordedMasks.read(stream);
            ProposalColorAllocator.reset();
            var colors = ProposalColorAllocator.colorsFor(masks);
            var parts = masks.stream().filter(m -> m.id().startsWith("voxel-voxel_v6-r-4.-5-v0001-p")).toList();
            assertEquals(7, parts.size());
            assertEquals(1, parts.stream().map(colors::of).distinct().count());
            var mountain = colors.of(parts.getFirst());
            for (String id : new String[]{"r-4.-6-v0002", "r-4.-6-v0027", "r-5.-5-v0032", "r-5.-6-v0005"}) {
                var neighbours = masks.stream().filter(m -> m.id().startsWith("voxel-voxel_v6-" + id)).toList();
                assertFalse(neighbours.isEmpty(), id);
                for (var mask : neighbours) assertEquals(mountain, colors.of(mask), mask.id());
            }
        } finally {
            ProposalColorAllocator.reset();
        }
    }

    @Test
    void hermitcraftRecording() throws IOException {
        String path = System.getenv("MCWIZ_TEST_REPLAY");
        assumeTrue(path != null);
        try (ZipFile file = new ZipFile(path)) {
            try (var stream = file.getInputStream(file.getEntry("recording.tmcpr"))) {
                var masks = RecordedMasks.read(stream);
                assertEquals(46, masks.size());
                for (var mask : masks) {
                    int count = 0;
                    for (int bit = mask.nextSetBit(0); bit >= 0; bit = mask.nextSetBit(bit + 1)) count++;
                    assertEquals(mask.includedCount(), count, mask.id());
                }
            }
        }
    }

    private static void transfer(DataOutputStream file, int revision, int bits, boolean finish) throws IOException {
        var packed = new ByteArrayOutputStream();
        try (var zip = new DeflaterOutputStream(packed)) { zip.write(bits); }
        for (int part : new int[]{-1, 1, 0}) {
            if (!finish && part == 0) break;
            var bytes = new ByteArrayOutputStream();
            var p = new DataOutputStream(bytes);
            p.writeByte(0x18);
            p.writeByte(11);
            p.writeBytes("mcwiz:label");
            p.writeInt(part == -1 ? 110 : 111);
            p.writeUTF("object");
            p.writeLong(revision);
            if (part == -1) {
                p.writeBoolean(true);
                for (int i : new int[]{12, 0, -6, 8, 1, 1, 1}) p.writeInt(i);
                p.writeUTF("object");
                p.writeUTF("unknown_modified");
                p.writeInt(1);
                p.writeInt(packed.size());
                p.writeInt(2);
            } else {
                int length = part == 0 ? 1 : packed.size() - 1;
                p.writeInt(part);
                p.writeInt(part);
                p.writeInt(length);
                p.write(packed.toByteArray(), part, length);
            }
            file.writeInt(10000 * revision);
            file.writeInt(bytes.size());
            bytes.writeTo(file);
        }
    }
}
