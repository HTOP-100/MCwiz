# The viewer for Minecraft 1.20 and 1.20.1

A port of `versions/1.21.10` back to the 1.20 family (2026-11-30). One jar, built against 1.20.1, for 1.20
and 1.20.1. The layer follows the contract of the README ("What a version layer does") with three classes:
`ViewerMod` (the wiring), `OverlayChannel` (the channel; it takes the place of `OverlayPayload`), `OverlayGpu`
(vertex buffers and the draw). Status: it compiles, and the tests of `common/` pass; **nothing has been
run in the game**, so the look of the overlay is not verified. Check it with `/mcwizview demo`.

## Build

```powershell
$env:JAVA_HOME = 'C:\Program Files\Zulu\zulu-21'
$env:Path = "$env:JAVA_HOME\bin;" + $env:Path
$env:GRADLE_USER_HOME = 'D:\Projects\MCwiz-data\gradle-home'
.\gradlew.bat build --no-daemon
```

Gradle runs on Java 21 (Loom 1.17 needs it, see below); the code is compiled with `release = 17`, because
1.20.x runs on Java 17. `common/` compiles at release 17 without a change.

Result on 2026-11-30 (`clean build --warning-mode all`): `BUILD SUCCESSFUL`, no deprecation warnings;
23 tests (`MaskCachePlanTest` 9, `MaskMesherTest` 9, `OverlayCoreTest` 5), no failures, none skipped;
`build\libs\mcwiz-viewer-0.1.0+1.20.1.jar`, 64821 bytes; all 30 class files in it have major version 61
(Java 17); `Fabric-Mapping-Namespace: intermediary`, `Fabric-Minecraft-Version: 1.20.1`. The first configure
downloads and remaps 1.20.1 (2.5 minutes here); later builds take under a minute.

## Versions and where they come from

| What | Version | Source |
|---|---|---|
| Minecraft | 1.20.1 | the target; the jar declares `>=1.20 <=1.20.1` (see "The family") |
| Fabric Loader | 0.19.5 (compile only) | `fabric-example-mod`, branch `1.20.1`, commit `e1cc17e146` (2026-09-05) |
| Fabric API | 0.92.12+1.20.1 | `fabric-api` `maven-metadata.xml`: the newest `+1.20.1` build; also that commit's value |
| Loom | 1.17-SNAPSHOT, resolved to 1.17.21 | the same commit; plugin id `net.fabricmc.fabric-loom-remap` |
| Gradle | 9.5.1 | the wrapper of the same commit (and of `versions/1.21.11`, so it was in the shared Gradle home) |
| Java | Zulu 21.0.8 runs Gradle; release 17 | Loom 1.17.21's `.module` file: `org.gradle.jvm.version` 21, Gradle API 9.5.0 |

Why that commit and not the branch as it is today. The example branches are regenerated from fabricmc.net's
template every few weeks. Since `cf6a52846a` (2026-09-26) the `1.20.1` branch uses Loom 1.18 and Gradle 9.7.1,
and today (`cbac696851`, 2026-10-24) Loom 1.19, Gradle 9.8.2, loader 0.20.1; Loom 1.18 and 1.19 need Java 25
to run Gradle (`versions/1.21.11/NOTES.md` has the table). `e1cc17e146` is the newest commit of the branch
with Loom 1.17 and Gradle 9.5.1, the newest pair that runs on Java 21, and it already used Fabric API
0.92.12 and `release = 17`. The `1.20` branch at the same date (`547c9d4902`) has the same Loom, Gradle, and
loader, with Fabric API 0.83.0+1.20.

`https://meta.fabricmc.net/v2/versions/loader` lists 0.20.1 as the newest stable loader. The loader is only
the compile-time API here (`ClientModInitializer`, `FabricLoader.getConfigDir`); the jar does not carry it.

The wrapper (`gradlew`, `gradlew.bat`, `gradle/wrapper/`) is a copy of `versions/1.21.11`'s: the scripts and
`gradle-wrapper.jar` are byte-identical to the reference's, `gradle-wrapper.properties` points at 9.5.1.

## `fabric.mod.json`

It comes from `common/src/main/resources` unchanged; the build fills in `version` (`0.1.0+1.20.1`),
`minecraft` (`>=1.20 <=1.20.1`), and `java` (`>=17`). Read back from the built jar.

- `"fabricloader": ">=0.16.0"` holds for 1.20.1 (and 1.20): Fabric's meta
  (`/v2/versions/loader/1.20.1`, `/1.20`) offers every loader from 0.16.0 to 0.20.1 for both. The real lower
  bound is set by Fabric API: 0.92.12+1.20.1 declares `fabricloader >=0.16.10`, older 1.20.1 builds less,
  0.83.0+1.20 declares `>=0.14.21`.
- `"fabric-api": "*"` holds: Fabric API's mod id is `fabric-api` in both 0.92.12+1.20.1 and 0.83.0+1.20 (both
  also `provides` `fabric`), read from the `fabric.mod.json` in their jars.
- `"java": ">=17"` matches what 1.20.x runs on, and what both Fabric API versions declare.

## The family: 1.20 and 1.20.1

The jar declares `"minecraft": ">=1.20 <=1.20.1"`. What the claim rests on:

1. The layer compiles unchanged against 1.20 with Fabric API 0.83.0+1.20 (a scratch copy in
   `D:\Projects\MCwiz-data\tmp\viewer-1.20-check`, with a copy of `common/`, built with
   `-Pminecraft_version=1.20 -Pfabric_api_version=0.83.0+1.20`; Loom, loader, Gradle as here).
2. Its classes are byte-identical to the 1.20.1 build's, both as compiled (Mojang names,
   `build\classes\java\main`, `diff -r` empty) and as remapped in the jar (intermediary names; same
   SHA-256 for all five classes of the layer, and for `common/`). The two jars differ only in the version
   string in `fabric.mod.json` and the manifest's `Fabric-Minecraft-Version`. So the jar refers to exactly the
   same game and Fabric API members on both versions, and they exist on both.
3. Identical bytecode says nothing about the game behaving alike at the hook, so the game classes the render
   path depends on were compared too: `javap -p -c` of `LevelRenderer`, `VertexBuffer`, `BufferBuilder`,
   `BufferBuilder$RenderedBuffer`, `ShaderInstance`, `BlendMode`, `PostPass`, `PostChain`, `RenderStateShard`,
   `RenderSystem`, `RenderSystem$AutoStorageIndexBuffer`, `GlStateManager`, `Camera`, `GameRenderer`,
   `RenderTarget`, `DefaultVertexFormat`, `BufferUploader`, `KeyMapping`, and both custom payload packets is
   identical in the mapped 1.20 and 1.20.1 jars. The shader files `core/position_color.{json,vsh,fsh}`,
   `post/transparency.json`, `program/transparency.fsh`, and `program/blit.json` are identical too.
4. Fabric API: the sources (remapped by Loom) of `WorldRenderEvents`, `WorldRenderContext`,
   `WorldRenderContextImpl`, `ClientPlayNetworking`, `ClientPlayConnectionEvents`, `PacketByteBufs`,
   `ClientCommandRegistrationCallback`, `ClientCommandManager`, `KeyBindingHelper`, and `ClientTickEvents` are
   identical between 0.83.0+1.20 and 0.92.12+1.20.1. The rendering mixin (`WorldRendererMixin`, module
   `fabric-rendering-v1` 3.0.6 against 3.0.10) differs only in how it handles the block outline; the injection
   that fires `AFTER_TRANSLUCENT` is the same.

Also: Fabric API 0.92.12+1.20.1 itself declares `minecraft >=1.20 <1.20.2-`, so a 1.20 player may run either
that or 0.83.0+1.20. Not done: running anything on 1.20.

## Differences from the reference, API by API

Build files: `build.gradle` is `versions/1.21.11`'s (plugin id `net.fabricmc.fabric-loom-remap`, which is
Loom's remapping plugin under its id since 1.14); everything else in it is the reference's (`common/` as
source directories for main, test, and resources, the same `processResources` expansion, the same test setup,
`release` from `java_version`). `settings.gradle`: the root project name. `gradle.properties`: the versions
above, `java_version=17`, `minecraft_dependency=>=1.20 <=1.20.1`, `org.gradle.jvmargs=-Xmx1536m`.

| Reference (1.21.10) | 1.20 / 1.20.1 |
|---|---|
| `OverlayPayload implements CustomPacketPayload` with a `StreamCodec`, `PayloadTypeRegistry.playC2S/playS2C().register` | No payload class (stream codecs came with 1.20.5). `OverlayChannel.ID = new ResourceLocation("mcwiz", "overlay")`; nothing to register for sending |
| `ResourceLocation.fromNamespaceAndPath` | the constructor `new ResourceLocation(namespace, path)` |
| `registerGlobalReceiver(TYPE, (payload, context) -> context.client().execute(...))` | `registerGlobalReceiver(ID, (client, handler, buf, responseSender) -> ...)`. It runs on the netty thread and owns the `FriendlyByteBuf` only during the call, so the bytes are copied into an array there and handed over with `client.execute` |
| `ClientPlayNetworking.send(new OverlayPayload(bytes))` | `PacketByteBufs.create()`, `writeBytes`, `ClientPlayNetworking.send(ID, buf)` |
| `canSend(OverlayPayload.TYPE)` | `canSend(ID)`: the channels the server declared with `minecraft:register`, which is what a Bukkit plugin's registration sends |
| the reader refuses more than 1 MiB | no check in the layer: `ClientboundCustomPayloadPacket` itself refuses more than 1048576 bytes before Fabric sees the message (`MAX_PAYLOAD_SIZE`); serverbound the game refuses more than 32767, far above the core's largest message (64 keys) |
| `new KeyMapping(name, KEYSYM, GLFW_KEY_UNKNOWN, KeyMapping.Category.MISC)` | the same with the category string `KeyMapping.CATEGORY_MISC` (`key.categories.misc`) |
| `WorldRenderEvents.END_MAIN` (package `...rendering.v1.world`), `WorldRenderContext.matrices()` | `WorldRenderEvents.AFTER_TRANSLUCENT` (package `...rendering.v1`, the old API), `WorldRenderContext.matrixStack()`, `projectionMatrix()`, `camera()`; see the render path |
| `ViewerCore<GpuBuffer>`, `Gpu<GpuBuffer>` | `ViewerCore<VertexBuffer>`, `Gpu<VertexBuffer>` |
| `RenderSystem.getDevice().createBuffer(label, USAGE_VERTEX, bytes)` | `new VertexBuffer(Usage.STATIC)`, filled through a `BufferBuilder` once per mesh (see Upload) |
| `GpuBuffer.close()` | `VertexBuffer.close()` (deletes its buffers and vertex array) |
| `RenderPipeline` from `DEBUG_FILLED_SNIPPET` with cull on and depth write off, a `RenderPass`, `DynamicUniforms.Transform` per part, `drawIndexed` | `RenderSystem` state calls, the game's `position_color` `ShaderInstance`, `VertexBuffer.drawWithShader(model-view, projection, shader)` per part, colour through `RenderSystem.setShaderColor` |
| camera `getPosition()`, `getLookVector()` from `gameRenderer.getMainCamera()` | the same methods on `context.camera()` (the same object) |
| model-view `RenderSystem.getModelViewMatrix() * context.matrices().last().pose()` | `context.matrixStack().last().pose()` alone, which is what translucent terrain uses at that point (see Matrices) |

Unchanged: the command (`ClientCommandManager.literal/argument`, `StringArgumentType.greedyString`,
`SharedSuggestionProvider.suggest`, `FabricClientCommandSource.sendFeedback`, `Component.literal`), the tick
(`ClientTickEvents.END_CLIENT_TICK`, `player.position()`, `consumeClick`, `displayClientMessage(..., true)`),
leaving a world (`ClientPlayConnectionEvents.DISCONNECT` with `client.execute`), the settings path
(`FabricLoader.getConfigDir()`), `options.renderDistance().get() * 16`, and `/mcwizview clear` resetting the renderer in `ViewerCore`.

## The render path

### The hook: `WorldRenderEvents.AFTER_TRANSLUCENT`

Read from `LevelRenderer.renderLevel` (bytecode offsets of the 1.20.1 mapped jar, `javap -c`) and Fabric's
`WorldRendererMixin` and `WorldRenderEvents`:

- 2136..2296, fabulous (`transparencyChain != null`): translucent terrain into the translucent target (its
  depth copied from main first), tripwire, then particles into the particles target, ending with
  `PARTICLES_TARGET.clearRenderState()`, whose clear lambda (`method_23522`) binds the main target again.
- 2299..2406, otherwise: translucent terrain, the block outline lines (`endBatch(lines())`), tripwire, and
  particles, all into the main target.
- 2411: `RenderSystem.getModelViewStack().pushPose()`. `AFTER_TRANSLUCENT` is injected before the first
  `pushPose` after `ParticleEngine.render`, which is this one, in both modes.
- 2429..2530 clouds; 2533..2637 weather and world border; in fabulous mode `transparencyChain.process` at 2586
  composites the layers into main.
- 2640 `popPose`; 2648 `renderDebug`, before which `LAST` fires.

So `AFTER_TRANSLUCENT` is where translucent terrain, the block outline, and particles are drawn and the main
target is bound with its depth buffer, in both modes. It is where the reference's `END_MAIN` sits in the
order of the frame (after translucent terrain and the outline, before clouds and weather), and Fabric's
documentation of the event says "Use for drawing overlays or other effects on top of those targets (or the
main target when fabulous isn't active)".

Why not `LAST`, which comes after clouds and weather: in fabulous mode the composite has wiped the main depth
buffer by then. Its last pass (`post/transparency.json`, `blit`) writes into `minecraft:main`, and
`PostPass.process` clears its output target, colour and depth (`outTarget.clear`, offset 288), before drawing
the full-screen quad with `depthFunc(ALWAYS)`. An overlay drawn at `LAST` in fabulous mode would not be hidden
by terrain. `LAST` in the other modes only, with `AFTER_TRANSLUCENT` in fabulous mode
(`context.advancedTranslucency()`), would be possible; one hook for both is simpler and matches the reference.

What the overlay does there:

- Fast and fancy: the depth buffer holds the opaque world and translucent terrain (translucent `RenderType`
  has no write-mask shard, so it uses the default `COLOR_DEPTH_WRITE`). The overlay is hidden by water and
  glass in front of it and drawn over them behind it. Clouds and rain come afterwards and are depth-tested
  against a buffer the overlay did not write, so clouds or rain behind the overlay are drawn over it. As far as
  I can tell the reference does the same (its clouds and weather are passes after the main pass); I did not
  check that in 1.21.10.
- Fabulous: the main depth buffer holds only the opaque world, so the overlay is hidden by terrain but not by
  water or glass. Then `program/transparency.fsh` treats the main target, overlay included, as one opaque layer
  at the depth of what lies behind each pixel, and blends every translucent layer nearer than that over it
  (water, glass, translucent item entities, particles, rain, clouds), also those that are behind the overlay.
  So in fabulous mode the overlay over a lake is tinted by the water below it, against the sky it is covered
  by clouds behind it, and its parts under water stay visible (tinted), where the other modes hide them behind
  the water surface.

### Matrices, shader, colour

- Model-view: `context.matrixStack().last().pose()`, the camera rotation, translated by the part's offset
  (`new Matrix4f(view).translate(offset)`, as the reference). Projection: `context.projectionMatrix()`, the
  projection parameter of `renderLevel` (view bobbing is in it). These are exactly what
  `LevelRenderer.renderChunkLayer` gives translucent terrain (`MODEL_VIEW_MATRIX = poseStack.last().pose()`,
  `PROJECTION_MATRIX = ` its projection parameter), so the overlay lines up with the terrain. `RenderSystem`'s
  model-view stack is not used: at this point `renderLevel` has not pushed the camera onto it yet (2030 only
  reads it, the push is at 2411), and terrain does not use it either.
- Shader: `GameRenderer.getPositionColorShader()` (`core/position_color`: `ModelViewMat`, `ProjMat`,
  `ColorModulator`, no fog, fragment = vertex colour times `ColorModulator`). The vertices are white, so the
  colour of a part is `ColorModulator`, set through `RenderSystem.setShaderColor`, which `drawWithShader`
  copies into the uniform. Nothing is drawn while the shader is null (only during a shader reload).
- One `drawWithShader` per part: it sets the uniforms, `ShaderInstance.apply()`, one `glDrawElements` of the
  whole buffer (which holds exactly `draw.quadCount()` quads), `ShaderInstance.clear()`. In the order the core
  gives, farthest first.

### State set, and how it is restored

Set for the draw: blend on with `blendFuncSeparate(SRC_ALPHA, ONE_MINUS_SRC_ALPHA, ONE, ONE_MINUS_SRC_ALPHA)`
(the game's `TRANSLUCENT_TRANSPARENCY`, also the clouds'; the reference's `BlendFunction.TRANSLUCENT`), depth
test on with `GL_LEQUAL` (the depth buffer is not reversed before 26.2), depth mask off, polygon offset fill
on with factor 0 and units -1 (normal depth bias, as the labeling mod uses on newer versions, to avoid seams at
steps without moving faces), cull on (the core's
quads are counter-clockwise from outside like block faces; the game never changes `glFrontFace` or
`glCullFace`), the shader colour per part, each part's vertex array bound in turn.

A quirk of this version: `position_color.json` has a `blend` node (`srcalpha`, `1-srcalpha`, `add`), and
`ShaderInstance.apply()` runs `BlendMode.apply()`, which, unless the last applied blend mode equals it, calls
`RenderSystem.enableBlend()`, `blendEquation(ADD)`, and `blendFunc(SRC_ALPHA, ONE_MINUS_SRC_ALPHA)`. That can
replace the alpha factors set above for the rest of the parts; colour is the same either way, only the alpha
written into the target differs, which the screen does not show (and fabulous mode's composite reads main's
colour with alpha 1).

Restored: there are no getters for blend, depth, or cull state in this version (`GlStateManager` keeps them in
private fields), so before the first change of a frame (lazily, at the first upload or draw) the layer reads
them from OpenGL: `glIsEnabled` of blend, depth test, polygon offset fill, cull face; `glGetInteger` of the
four blend factors, the two blend equations, the depth function, the current program, the bound vertex array
and `GL_ARRAY_BUFFER`; `glGetBoolean` of the depth write mask; `glGetFloat` of the polygon offset factor and
units; and copies `RenderSystem.getShaderColor()` (the live array). After the
frame's work, also when it failed, it puts each back: blend, factors, depth test, depth function, depth mask,
polygon offset fill and factor/units, cull, and shader colour through `RenderSystem` (so `GlStateManager`'s cache agrees with OpenGL afterwards), the
blend equations with `glBlendEquationSeparate` (`GlStateManager` does not cache them), the program, vertex
array, and array buffer through `GlStateManager._glUseProgram`, `_glBindVertexArray`, `_glBindBuffer`.

Left as every `VertexBuffer` draw of the game leaves them: the caches of `ShaderInstance`
(`ShaderInstance.clear` resets `lastProgramId`, `lastAppliedShader`), of `BufferUploader` (invalidated by
`VertexBuffer.bind` and `unbind`, so its next immediate draw rebinds), and of `BlendMode.lastApplied`
(private). No texture unit is touched: `position_color` has no samplers.

The cost: those 17 OpenGL queries and one cached shader colour read happen once in a frame in which the overlay uploads or draws, none otherwise. On a
driver with a threaded command queue (NVIDIA's threaded optimization) a `glGet` waits for that queue. Not
measured. The alternatives would have been reading `GlStateManager`'s private fields by reflection with
intermediary names, which cannot be checked without running the game, or an access widener, which needs an
entry in `common/`'s `fabric.mod.json`.

### Upload

`Gpu.upload` gets the core's baked vertices (position floats and four colour bytes, native order). The layer
makes `new VertexBuffer(Usage.STATIC)` and binds it, feeds the vertices once to a `BufferBuilder` in `QUADS`
mode with `DefaultVertexFormat.POSITION_COLOR` (`vertex(x, y, z).color(r, g, b, a).endVertex()`; 1.20.1's
`vertex` takes doubles, which carry the floats exactly; the colour bytes go over in memory order, as the
reference uploads them raw), passes `builder.end()` straight to `upload`, and calls `VertexBuffer.unbind()`
(in a `finally`, closing the buffer if the upload did not finish). `upload` puts
the vertices on the card, points the vertex array at the game's shared sequential quad index buffer
(`RenderSystem.getSequentialBuffer(QUADS)`, as the reference), and releases the builder's batch. Nothing is
built or uploaded again per frame. When the shared index buffer grows (or switches to int indices past 65536
vertices) it keeps its GL name (`AutoStorageIndexBuffer.ensureStorage` re-specifies the bound buffer), and
`VertexBuffer.draw` reads the index type from it at draw time, so earlier buffers stay valid.

The layer keeps one `BufferBuilder` of its own, created on the first upload with 2 MB: a builder in this
version cannot free its memory (no `close` or `release`, `MemoryTracker` memory), so a new one per mesh would
leak. It grows in 2 MB steps to the largest mesh and keeps that, at most about 34 MB with the core's
500000-quad cap per part. `BufferBuilder` has no bulk put in 1.20.1, so the vertices go one by one.

Uploads and drawing share the same exception handler. A failed upload closes its `VertexBuffer`.
A failed bake closes and releases the builder's batch so the builder can begin again.

### Modelled on

- The draw: the stars in `LevelRenderer.renderSky` (1.20.1): `RenderSystem.setShaderColor(...)`,
  `starBuffer.bind()`, `starBuffer.drawWithShader(poseStack.last().pose(), projectionMatrix,
  GameRenderer.getPositionShader())`, `VertexBuffer.unbind()`, with blend on and depth mask off; afterwards
  the game sets colour white, `disableBlend`, `defaultBlendFunc`, `depthMask(true)`. The layer restores what
  it found instead of those defaults.
- The upload: the clouds in `LevelRenderer.renderClouds`: `new VertexBuffer(Usage.STATIC)`, build into a
  `BufferBuilder`, `bind`, `upload`, `unbind`; their state (`disableCull`, `enableBlend`, `enableDepthTest`,
  the same `blendFuncSeparate`) for the blend factors.
- The matrices: `LevelRenderer.renderChunkLayer`, as above.

### How sure

Sure about what can be read: the hook's place in the frame, which target and depth buffer are bound there,
the matrices (the terrain's own), that every call exists and does what its bytecode says, that the state the
layer changes is put back. Not sure about anything seen on screen, which nobody has looked at; the points most
likely to be wrong are the ones only a picture shows: the winding against the culling (follows from the core's
`MaskMesherTest` and the game never changing `glFrontFace`), and the fabulous-mode look described above.

## Not verified

- Nothing ran in the game: no client was started. `/mcwizview demo` (the sphere east of the player, the three
  bars to the south-east, still when moving, hidden by terrain in front, far side visible through the near
  side, no seams) has to be checked by a person, in fancy and in fabulous graphics.
- The plugin channel against a real server (that `canSend` turns true after the plugin's channel registration,
  that messages arrive), the command, the key binding, leaving a world.
- 1.20 at runtime (the claim rests on the comparisons above).
- Sodium, Iris and shader packs, and other mods that change `LevelRenderer` or the GL state behind
  `GlStateManager`'s back. If such a mod leaves `GlStateManager`'s cache out of step with OpenGL, the overlay's
  own `RenderSystem` calls can be skipped by the cache (as any vanilla draw's would).
- The cost of the `glGet` queries and of drawing with one `ShaderInstance.apply` per part (the terrain applies
  its shader once per layer and only changes a uniform per chunk; the per-part `drawWithShader` follows the
  stars instead, because the colour is to go through `RenderSystem`).
- `runClient` with this Loom and loader was not tried (not allowed here).

## What the core or the README could serve better

- Nothing in `common/` had to change. It compiles at release 17.
- `OverlayRenderer.Gpu` has no begin and end of the frame's card work, so this layer saves the GL state lazily
  at the first upload or draw and restores it after `frame` returns. A pair of calls around the work of a frame
  would make that explicit; not needed.
- The README's build section says Gradle needs "17 or newer" for versions before 1.20.5; with the Loom used
  here (1.17) it needs 21, and the jar is still compiled for 17.
- The README's table of versions has no row for this directory; that is for whoever owns the README.
