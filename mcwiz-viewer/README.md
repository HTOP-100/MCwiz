# MCwiz Viewer

A client mod (Fabric) that shows what the MCwiz plugin found on a server: the blocks the detector
calls a player's, drawn as a translucent overlay, one colour per object. It is the release mod: it
holds none of the labelling and review tools of `labeling-mod/`, which stays the development tool.

## Using the viewer

Install Fabric API and the single viewer jar for your version of Minecraft. On a server running
MCwiz you need the `mcwiz.overlay` permission. Use `/mcwizview status` to check the connection,
the requested radius, the server limit and the number of loaded masks.

- `/mcwizview toggle` switches the overlay on or off. Switching it off cancels pending requests.
  When it comes back on, the viewer reuses complete masks and requests any missing parts.
- `/mcwizview palette` cycles the 24 tints locally. The mod uses the same tint for all tiles of a
  server object and prefers contrasting tints for nearby objects. Changing the palette reuses
  existing meshes and sends no requests to the server.
- Both actions can be assigned keys in Controls. Both are unbound by default.
- `/mcwizview radius auto` (default for new profiles) follows the client's effective chunk
  render distance (capped by the server) and draws a 64×64 mask tile as soon as at least one
  loaded chunk holding its blocks is within render distance, so visible builds stay masked even
  at low render distances.
- `/mcwizview radius <blocks>` sets a fixed horizontal radius (`32..512`, capped by the server)
  and may intentionally exceed chunk render distance. Existing profiles keep their saved value.
  Flying high above a build does not reduce its horizontal coverage.
- `/mcwizview help` lists all client commands and explains `radius auto` vs `radius <blocks>`.
- `/mcwizview clear` drops cached masks and asks for them again. If a partial transfer stalls,
  the viewer automatically retries after 400 client ticks without progress. Use this command
  to resume drawing after a rendering error. Reconnecting also resets the renderer.
- `/mcwizview demo` pauses server updates and shows a test sphere and three bars.
  `/mcwizview demo off` returns to the server overlay.

The overlay state, radius and palette are saved in `config/mcwiz-viewer.properties`.

## Layout

- `common/` is everything that does not depend on the game version: plain Java 17 with no Minecraft,
  Fabric, LWJGL, or JOML import. The protocol with the plugin, the cache of masks, the meshing, the
  colours, the plan of a frame, the command, the settings file, and their tests.
- `versions/<game version>/` is one Fabric build per range of game versions, each a Gradle build of
  its own with its own wrapper. It compiles `common/` in as a source directory (also its tests and
  resources) and adds a thin layer in the package `com.mcwiz.viewer.fabric`. `versions/1.21.10` is the
  reference.

One build per version, and not one multi-project build, because the versions need different Loom
versions, Java versions, and in places Gradle versions.

## What a version layer does

It owns one `ViewerCore<H>` (see its class comment) and wires six things to the game. `H` is whatever
the layer keeps for a mesh on the graphics card.

1. The plugin channel `mcwiz:overlay`, raw bytes both ways. Bytes received go to `core.onMessage`;
   the `OverlayClient.Transport` given to the core sends bytes and says whether the server listens on
   the channel (Fabric's `ClientPlayNetworking.canSend`). Hand messages over on the client thread.
2. The client tick: `core.tick(x, y, z, effectiveRenderDistanceBlocks)` with the player's position
   and effective chunk render distance (`client.options.getEffectiveRenderDistance() * 16`) while a
   world is loaded.
3. Leaving a world: `core.onDisconnect()`.
4. The world render, at a point where translucent geometry can be drawn over the finished world
   with the world's depth buffer: `core.frame(gpu, camera position, look vector, effective render
   distance in blocks, client.level::hasChunk)` returns the draw calls of the frame, farthest first. For each: translate by the offset
   (the part's origin relative to the camera, already in floats), draw `quadCount` quads from the
   mesh `handle` in the given colour. Translucent blending, depth test on, depth write off, back
   faces culled. Call `frame` every frame while a world is loaded, also when it returns nothing:
   it gives meshes back. Which way the depth test goes depends on the game version: from 26.2 on
   the game's depth buffer is reversed, so the test is greater-or-equal there and less-or-equal
   before. Faces meet exactly on the voxel grid. With reversed depth, use slope factor +0.01
   and constant +1 to suppress flicker on angled surfaces during camera turns. With normal
   depth, use slope factor -0.1 and constant -1 to prevent close-range z-fighting between merged
   mask quads and 1x1 block faces. On older OpenGL versions also restore the
   polygon offset enable flag, factor and units after drawing. Which event of Fabric API that
   point is also depends on the version: `END_MAIN` from 1.21.9 on; the older API's `LAST` from
   1.21.2 to 1.21.8, where it fires at the end of the main pass; `AFTER_TRANSLUCENT` before
   1.21.2, because there the fabulous graphics mode clears the main target's depth before `LAST`
   and an overlay drawn at `LAST` would show through the terrain. Before 1.21.5 the game draws
   through OpenGL state that it tracks itself and offers no way to read: such a layer reads what
   it is about to change (blend, depth, culling, shader colour) from OpenGL and puts it back.
5. `OverlayRenderer.Gpu<H>`: `upload` puts vertices on the card and returns the handle, `release`
   frees it. The vertex layout is in the comment of `Gpu.upload`: position and colour, 16 bytes,
   four vertices per quad, counter-clockwise seen from outside.
6. The client command `/mcwizview` with Brigadier subcommands (`on`, `off`, `toggle`, `radius`
   with `auto` or `<blocks>` suggestions, `palette`, `status`, `clear`, `demo [off]`, `help`),
   forwarding to `core.command` and sending each line of its reply to chat, plus two unbound keys
   that call `core.toggle()` and `core.command("palette")`. The plugin owns the server command `/mcwiz`.

The settings file is `<config dir>/mcwiz-viewer.properties`; the layer only passes its path.

The layer has three classes in the reference: `ViewerMod` (the wiring), `OverlayPayload` (the
channel), `OverlayGpu` (buffers and the draw). Before 1.20.5 a channel is a name and a byte buffer
with no payload class, so `versions/1.20.1` has `OverlayChannel` in its place. `fabric.mod.json` and the language file are in
`common/src/main/resources`; a version sets `minecraft_dependency` and `java_version` in its
`gradle.properties`, and the build fills them in.

If uploading or drawing throws, the layer logs the failure once and calls `core.suspendRendering()`.
Each layer checks `core.renderingSuspended()` before drawing. The shared core resets this flag on
`/mcwizview clear` or disconnect and releases old meshes on the next world frame. On the three
legacy OpenGL builds, a missing shader during a resource reload only skips the current draw.

## Checking a version without a server

`/mcwizview demo` in any world shows made-up objects through the same path a server's data takes:

- a hollow sphere of one colour within 64 blocks to the east (+x) of the player, which sits on a
  corner where four tiles meet and is therefore drawn from several parts: it must be round, closed,
  and without seams or missing quarters;
- 4 blocks to the south-east of the player, three bars from one corner: 3 blocks along +x (east),
  5 up, 7 along +z (south), in another colour. A bar of the wrong length or direction means the
  axes of the mask or of the vertices are mixed up.

Both must sit still in the world when the player moves and turns, be hidden by terrain in front of
them, and show their far side through the near side. `/mcwizview demo off` ends it.

## The protocol and the server's side

The messages are in `OverlayProtocol`, whose class comment describes the exchange. What the plugin
does:

- It registers `mcwiz:overlay` for incoming and outgoing plugin messages.
- On `HELLO` from a player who has the permission `mcwiz.overlay` it answers `WELCOME` (protocol
  version, the world's lowest Y, the largest radius it serves, the name of its bundle) and from then
  on keeps that player's snapshot current; a player without the permission gets a `NOTICE`.
- A snapshot lists the parts of all objects of the player's world that have a part in a tile within
  the radius (the smaller of the asked and the allowed one) of the player, counted from the tile's
  box horizontally. Each row: object id, tile, the object's `updated_at` as the revision, the blocks
  of the part, the blocks of the whole object. It is sent after `WELCOME`, again when the player has
  moved 32 blocks from where the last one was made or changed worlds, and when the index has changed
  within the area.
- On `REQUEST` it answers every key with `PART`: the stored mask of that part, as it lies in
  `object_part.mask`, cut into pieces of at most 24000 bytes; `present` false when the part is gone
  or its object has another revision now. Reading the index happens off the server thread.
- `BYE`, leaving, or changing worlds ends or restarts the stream.

## Building

From a version directory, with the Java its Gradle needs: 21 for every version up to 1.21.11 (also
for 1.20.1, whose classes are compiled for Java 17 while Loom itself asks for 21), 25 for 26.x:

```powershell
$env:JAVA_HOME = 'C:\Program Files\Zulu\zulu-21'
$env:Path = "$env:JAVA_HOME\bin;" + $env:Path
$env:GRADLE_USER_HOME = 'D:\Projects\MCwiz-data\gradle-home'
.\gradlew.bat build --no-daemon
```

The wrapper scripts start whatever `java` is first on `Path`, so `JAVA_HOME` alone changes nothing.
The Gradle home is set because the default one is on a drive with little room, and every game
version brings a few hundred megabytes; `versions/1.21.10` also builds from the default one, where
that version is cached already. The jar lands in `build\libs`, named
`mcwiz-viewer-<mod version>+<game version>.jar`. The build also runs the tests of `common/`.

## The versions

| Directory | Built against | Runs on | Rendering |
|---|---|---|---|
| `versions/26.3` | 26.3 | 26.3 | `com.mojang.renderpearl`, compiled pipeline, reversed depth |
| `versions/26.2` | 26.2 | 26.2 | `com.mojang.blaze3d`, reversed depth |
| `versions/26.1` | 26.1.2 | 26.1 to 26.1.2 | close to the reference |
| `versions/1.21.11` | 1.21.11 | 1.21.11 | the reference with three renames |
| `versions/1.21.10` | 1.21.10 | 1.21.9 and 1.21.10 | the reference |
| `versions/1.21.8` | 1.21.8 | 1.21.6 to 1.21.8 | the reference's pipeline, drawn at Fabric's older `LAST` |
| `versions/1.21.4` | 1.21.4 | 1.21.4 | a `VertexBuffer` per part and the position-colour shader, at `LAST` |
| `versions/1.21.1` | 1.21.1 | 1.21 and 1.21.1 | the same, at `AFTER_TRANSLUCENT` |
| `versions/1.20.1` | 1.20.1 | 1.20 and 1.20.1 | the same with the old `BufferBuilder`; Java 17; raw channel |

Each directory has a `NOTES.md` with what differs from the reference and what its claims rest on.
A range of versions is declared where the layer's classes compile to the same bytes against each
of them. The 26.2 and 26.3 viewers have been checked in game with OpenGL. The reference renderer
was also tested in the development mod. No directory covers
1.20.2 to 1.20.6, 1.21.2, 1.21.3 (the 1.21.4 sources compile against it), or 1.21.5.

In the fabulous graphics mode the overlay is hidden by opaque blocks only, and water, glass, and
clouds behind a face are blended over it by the game's composite. That was worked out from the
game's code for the three versions before 1.21.5 and has not been looked at in a game; for the
later versions it was not examined.

## Reversed depth check

On the local PepeLand 9 QA server, use spectator mode at
`/tp @s 190.5 139 396.5 103.4 50.7` with a 77° field of view. Wait for the masks to load.
Turn slowly to yaw 105.15° while watching the dark roof in the centre. Its tint should stay
continuous as the camera turns. Check the edges against the terrain with the overlay off.

The regression test uses six 1280×720 views, 0.35° apart. At each angle compare the area
`[550, 685) × [360, 430)` in pixels from the top left with the same view without masks.
With constant bias alone, large patches had exactly the same RGB values in both captures.
The slope term compensates for differences in interpolated depth on tilted faces while
keeping the mesh on the voxel grid.

## Known limits

- A part's revision is its object's `updated_at` in whole seconds. An object that changes twice
  within one second keeps its revision, and a viewer can keep the older mask until the next change.
- The colour is per object, and an object is whatever hangs together in the index: a town joined by
  its roads is one object and one colour.
