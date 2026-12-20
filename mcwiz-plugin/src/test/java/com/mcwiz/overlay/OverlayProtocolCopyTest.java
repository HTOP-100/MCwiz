package com.mcwiz.overlay;

import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * The plugin's {@link OverlayProtocol} is a copy of the viewer's, so that the plugin does not depend on the mod.
 * This keeps the two from drifting apart: they may differ in the package line and nothing else. Without the
 * viewer's sources beside the plugin the test is skipped.
 */
class OverlayProtocolCopyTest {
    private static final String PLUGIN_FILE = "src/main/java/com/mcwiz/overlay/OverlayProtocol.java";
    private static final String VIEWER_FILE = "mcwiz-viewer/common/src/main/java/com/mcwiz/viewer/core/OverlayProtocol.java";

    @Test
    void thePluginsCopyMatchesTheViewersFileButForThePackage() throws Exception {
        Path pluginRoot = pluginRoot();
        assertNotNull(pluginRoot, "cannot find " + PLUGIN_FILE + " from " + Path.of("").toAbsolutePath());
        Path viewer = pluginRoot.toAbsolutePath().getParent().resolve(VIEWER_FILE);
        assumeTrue(Files.isRegularFile(viewer), "the viewer's sources are not here: " + viewer);

        List<String> plugin = withoutPackage(pluginRoot.resolve(PLUGIN_FILE), "package com.mcwiz.overlay;");
        List<String> mod = withoutPackage(viewer, "package com.mcwiz.viewer.core;");

        assertEquals(String.join("\n", mod), String.join("\n", plugin),
                "OverlayProtocol of the plugin and of the viewer differ; copy " + viewer + " over the plugin's"
                        + " and change only its package line");
    }

    /** The plugin's project folder: the working directory of a Gradle test run, or a parent that holds it. */
    private static Path pluginRoot() {
        Path start = Path.of("").toAbsolutePath();
        for (Path dir = start; dir != null; dir = dir.getParent()) {
            if (Files.isRegularFile(dir.resolve(PLUGIN_FILE))) {
                return dir;
            }
            if (Files.isRegularFile(dir.resolve("mcwiz-plugin").resolve(PLUGIN_FILE))) {
                return dir.resolve("mcwiz-plugin");
            }
        }
        return null;
    }

    /** The lines of a file with line ends normalised and its one package line, which must be as given, taken out. */
    private static List<String> withoutPackage(Path file, String packageLine) throws Exception {
        String text = new String(Files.readAllBytes(file), StandardCharsets.UTF_8).replace("\r\n", "\n");
        List<String> lines = new ArrayList<>(List.of(text.split("\n", -1)));
        int packages = 0;
        for (int i = lines.size() - 1; i >= 0; i--) {
            if (lines.get(i).startsWith("package ")) {
                assertEquals(packageLine, lines.get(i), "package line of " + file);
                lines.remove(i);
                packages++;
            }
        }
        assertEquals(1, packages, "package lines in " + file);
        return lines;
    }
}
