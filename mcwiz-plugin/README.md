# MCwiz Plugin

A Paper server plugin that detects player-built structures in Overworld chunks using a two-stage neural detector (2D BEV U-Net + 3D Voxel U-Net via ONNX Runtime), stores them in a local SQLite index (`plugins/MCwiz/mcwiz.db`), exposes CoreProtect-style lookup commands, and streams 3D block masks to clients running [MCwiz Viewer](../mcwiz-viewer/README.md).

One jar targets **Paper 1.18.2 through 26.x** (Java 17+).

## Installation

1. Drop `mcwiz-plugin-0.1.0.jar` into your Paper server's `plugins/` directory.
2. Start the server.
   - Paper automatically downloads `com.microsoft.onnxruntime:onnxruntime` into `libraries/` on first boot.
   - If the jar carries an embedded model bundle, MCwiz unpacks it into `plugins/MCwiz/bundle/` automatically.
3. Run `/mcwiz status` to confirm the models loaded, then scan an area with `/mcwiz scan here 128` or start a background full-world scan with `/mcwiz scan world`.

## Commands

Alias: `/mcw`

| Command | Description |
|---|---|
| `/mcwiz lookup <params>` | Search indexed builds (e.g. `/mcwiz lookup r:300 min:500 b:#redstone y:<40`) |
| `/mcwiz near [radius]` | List builds around you, nearest first |
| `/mcwiz inspect` | Toggle block inspector — click a block to inspect its build |
| `/mcwiz info <id>` | Detailed info, bounding box, materials, and builders (with CoreProtect) |
| `/mcwiz tp <id>` | Teleport to a build |
| `/mcwiz show <id> \| off` | Highlight a build with particles (no client mod required) |
| `/mcwiz scan` | Scanner status; subcommands: `here [radius]`, `at <x> <z> [radius] [world]`, `world [off]`, `pause`, `resume` |
| `/mcwiz status` | Index summary, scanner state, and connected viewers |
| `/mcwiz reload` | Reload `config.yml` and reopen the index |
| `/mcwiz help [lookup]` | Command and lookup-parameter reference |

**Lookup filters (`/mcwiz help lookup`):**
- `r:<blocks>` (or `r:#global`), `w:<world>`
- `min:<n>`, `max:<n>` (or `size:100..5000`), `y:<a>..<b>` (`y:>100`, `y:<0`)
- `b:<block,...>` / `e:<block,...>` (supports `#redstone`, `#storage`, wildcards like `*brick*`)
- `t:<time>` (`12h`, `7d`, `2w3d`), `u:<player,...>` (requires CoreProtect)
- `sort:size|dist|new|old|id` (append `:asc` or `:desc`; `size` defaults to largest first), `#count`, `#all`

## Permissions

All permissions default to `op`:

- `mcwiz.lookup` — lookup, near, inspect, info, show, status
- `mcwiz.teleport` — teleport to builds
- `mcwiz.scan` — start, pause, resume, and stop scans
- `mcwiz.overlay` — receive 3D masks in the MCwiz Viewer Fabric mod
- `mcwiz.admin` — reload config and index (includes all permissions above)

## Configuration & Performance

Settings live in `plugins/MCwiz/config.yml`:

- **CPU & tick protection (`scan`)**: inference runs off the server thread with configurable `threads`, `cpu-share`, `recheck-cpu-share`, and `max-tick-millis` (pauses scanning whenever server tick time exceeds the threshold). See [`RECHECKS.md`](RECHECKS.md) for live incremental recheck details and tuning.
- **CoreProtect (`block-log`)**: optional integration with CoreProtect 22.4+ for builder attribution (`u:<player>`) and catching non-event edits such as WorldEdit. MCwiz works identically without it.
- **Overlay (`overlay`)**: configures `enabled`, `max-radius` (default `256`), `min-object-voxels`, `max-parts`, and `parts-per-tick`.

## Building from Source

Requires Java 21 toolchain (compiles bytecode targeting Java 17):

```powershell
# Build without an embedded bundle
..\labeling-mod\gradlew.bat -p . build --no-daemon

# Build a self-contained release jar with an exported ONNX bundle
..\labeling-mod\gradlew.bat -p . build --no-daemon -PmcwizBundle=<path/to/exported/bundle>
```

The jar is written to `build/libs/mcwiz-plugin-<version>.jar`.
