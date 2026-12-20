package com.mcwiz.scan;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;
import java.util.zip.GZIPInputStream;
import java.util.zip.InflaterInputStream;

/**
 * The region files of one world, read chunk by chunk.
 *
 * <p>A file is opened, read, and closed for every chunk: the server writes these files while the
 * scanner reads them, and a header kept in memory would point at sectors that have moved since.
 * A chunk caught in the middle of being written comes out as an {@link IOException}, which is
 * what a caller should take it for: unreadable now, not absent.
 */
public final class RegionFiles {
    private static final int SECTOR = 4096;
    private static final int GZIP = 1, ZLIB = 2, NONE = 3, LZ4 = 4;

    private final Path regionDir;
    private final AtomicLong unsupported = new AtomicLong();

    public RegionFiles(Path regionDir) {
        this.regionDir = regionDir;
    }

    /**
     * The folder holding a world's Overworld region files: {@code region} until 26.1,
     * {@code dimensions/minecraft/overworld/region} from then on. A world with neither gets the
     * old path back, so that an error names a folder people recognise.
     */
    public static Path overworldRegionDir(Path worldDir) {
        Path legacy = worldDir.resolve("region");
        if (Files.isDirectory(legacy)) {
            return legacy;
        }
        Path current = worldDir.resolve("dimensions").resolve("minecraft").resolve("overworld").resolve("region");
        return Files.isDirectory(current) ? current : legacy;
    }

    public Path regionDir() {
        return regionDir;
    }

    public Path file(int rx, int rz) {
        return regionDir.resolve("r." + rx + "." + rz + ".mca");
    }

    /** Chunks passed over because their compression is one this reader does not know (LZ4). */
    public long unsupportedChunks() {
        return unsupported.get();
    }

    /** The regions that have a file, as {@code {rx, rz}}, in the order of their names. */
    public List<int[]> regions() throws IOException {
        List<int[]> found = new ArrayList<>();
        if (!Files.isDirectory(regionDir)) {
            return found;
        }
        try (var files = Files.list(regionDir)) {
            files.map(path -> path.getFileName().toString()).sorted().forEach(name -> {
                String[] parts = name.split("\\.");
                if (parts.length == 4 && parts[0].equals("r") && parts[3].equals("mca")) {
                    try {
                        found.add(new int[]{Integer.parseInt(parts[1]), Integer.parseInt(parts[2])});
                    } catch (NumberFormatException ignored) {
                        // Not a region file.
                    }
                }
            });
        }
        return found;
    }

    /**
     * The NBT of a chunk, decompressed, or null when the world has no such chunk.
     *
     * @param cx chunk X in the world
     * @param cz chunk Z in the world
     */
    public byte[] chunk(int cx, int cz) throws IOException {
        Path file = file(cx >> 5, cz >> 5);
        if (!Files.isRegularFile(file)) {
            return null;
        }
        int localX = cx & 31, localZ = cz & 31;
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
            long size = channel.size();
            if (size < 2 * SECTOR) {
                return null;
            }
            ByteBuffer entry = ByteBuffer.allocate(4);
            readFully(channel, entry, 4L * (localX + localZ * 32));
            int location = entry.getInt(0);
            if (location == 0) {
                return null;
            }
            long offset = (long) (location >>> 8) * SECTOR;
            if (offset + 5 > size) {
                return null;
            }
            ByteBuffer head = ByteBuffer.allocate(5);
            readFully(channel, head, offset);
            int length = head.getInt(0);
            int compression = head.get(4) & 0xFF;
            byte[] packed;
            if ((compression & 0x80) != 0) {
                // A chunk over a megabyte lies in a file of its own; these are the most built-up ones.
                compression &= 0x7F;
                Path external = regionDir.resolve("c." + cx + "." + cz + ".mcc");
                if (!Files.isRegularFile(external)) {
                    throw new IOException("Chunk " + cx + "," + cz + " names an .mcc file that is missing");
                }
                packed = Files.readAllBytes(external);
            } else {
                if (length <= 1 || offset + 4 + length > size) {
                    throw new IOException("Chunk " + cx + "," + cz + " runs past the end of " + file.getFileName());
                }
                ByteBuffer body = ByteBuffer.allocate(length - 1);
                readFully(channel, body, offset + 5);
                packed = body.array();
            }
            switch (compression) {
                case ZLIB:
                    return drain(new InflaterInputStream(new ByteArrayInputStream(packed)), packed.length * 8);
                case GZIP:
                    return drain(new GZIPInputStream(new ByteArrayInputStream(packed)), packed.length * 8);
                case NONE:
                    return packed;
                case LZ4:
                    unsupported.incrementAndGet();
                    throw new IOException("Chunk " + cx + "," + cz + " is compressed with LZ4, which is not supported yet");
                default:
                    unsupported.incrementAndGet();
                    throw new IOException("Chunk " + cx + "," + cz + " has unknown compression " + compression);
            }
        }
    }

    /** When a chunk was last written, in unix seconds; 0 when the world has no such chunk. */
    public long savedAt(int cx, int cz) throws IOException {
        Path file = file(cx >> 5, cz >> 5);
        if (!Files.isRegularFile(file)) {
            return 0;
        }
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
            if (channel.size() < 2 * SECTOR) {
                return 0;
            }
            ByteBuffer entry = ByteBuffer.allocate(4);
            readFully(channel, entry, SECTOR + 4L * ((cx & 31) + (cz & 31) * 32));
            return entry.getInt(0) & 0xFFFFFFFFL;
        }
    }

    private static void readFully(FileChannel channel, ByteBuffer buffer, long position) throws IOException {
        while (buffer.hasRemaining()) {
            int read = channel.read(buffer, position + buffer.position());
            if (read < 0) {
                throw new IOException("Region file ends in the middle of a chunk");
            }
        }
    }

    private static byte[] drain(InputStream in, int sizeHint) throws IOException {
        try (in) {
            ByteArrayOutputStream out = new ByteArrayOutputStream(Math.max(sizeHint, 1 << 14));
            byte[] buffer = new byte[1 << 14];
            for (int read = in.read(buffer); read >= 0; read = in.read(buffer)) {
                out.write(buffer, 0, read);
            }
            return out.toByteArray();
        }
    }
}
