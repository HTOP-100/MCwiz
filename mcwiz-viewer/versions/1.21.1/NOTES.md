# The viewer for Minecraft 1.21 and 1.21.1

A port of `versions/1.21.10` back to 1.21.1 (2026-11-30). The layer has the same three classes and the
same contract (README, "What a version layer does"). `OverlayPayload` is the reference's code unchanged,
`ViewerMod` differs in three lines, and `OverlayGpu` is new: 1.21.1 is before the render-pipeline rewrite
of 1.21.5, so nothing of the reference's `RenderPipeline`/`GpuBuffer`/`RenderPass` code exists here.

Status: it compiles and the tests of `common/` pass; **nothing has been run in the game**. The render
path is built from the game's own code read with `javap`, and the look of the overlay has not been seen
by anyone. Check it with `/mcwizview demo` (README, "Checking a version without a server"), in the
graphics modes Fast or Fancy and in Fabulous.

## Build

```powershell
$env:JAVA_HOME = 'C:\Program Files\Zulu\zulu-21'
$env:Path = "$env:JAVA_HOME\bin;" + $env:Path
$env:GRADLE_USER_HOME = 'D:\Projects\MCwiz-data\gradle-home'
.\gradlew.bat build --no-daemon
```

Result on 2026-11-30 (`clean build --warning-mode all`, Gradle on Zulu 21.0.8): `BUILD SUCCESSFUL`, no
Gradle deprecation warnings; 23 tests (`MaskCachePlanTest` 9, `MaskMesherTest` 9, `OverlayCoreTest` 5), no
failures; `build\libs\mcwiz-viewer-0.1.0+1.21.1.jar`, 66001 bytes, class files major version 65,
`Fabric-Mapping-Namespace: intermediary`, `fabric.mod.json` with `"minecraft": ">=1.21 <=1.21.1"`.

## Versions and where they come from

| What | Version | Source |
|---|---|---|
| Minecraft | 1.21.1 (and 1.21) | `https://meta.fabricmc.net/v2/versions/game` |
| Fabric Loader | 0.19.3 | the 1.21.11 port's choice, already in the shared Gradle home; see below |
| Fabric API | 0.116.18+1.21.1 | `fabric-api` `maven-metadata.xml`: the newest `+1.21.1` build; also what `fabric-example-mod`, branch `1.21.1` (commit `c76c74b07b`, 2026-11-14), names today |
| Loom | 1.17-SNAPSHOT (resolved to 1.17.21) | the build setup of `versions/1.21.11`; see below |
| Gradle | 9.5.1 | the wrapper of `versions/1.21.11`, copied unchanged (`gradlew`, `gradlew.bat`, `gradle/wrapper/`) |
| Java | 21 (Zulu 21.0.8) | runs Gradle and is the `release` the code is compiled for; 1.21 and 1.21.1 need Java 21 |

The example mod's branches for 1.21 and 1.21.1 are regenerated from fabricmc.net's template and today
name Loom 1.19-SNAPSHOT, Gradle 9.8.2, and loader 0.20.1. Loom 1.18 and 1.19 run only on Java 25 (Loom's
Gradle module metadata; table in `versions/1.21.11/NOTES.md`), against the README's "21 for 1.20.5 to
1.21.11". Loom 1.17 is the newest that runs on 21, it builds this old game version without complaint
(plugin id `net.fabricmc.fabric-loom-remap`, the remapping plugin), and it and Gradle 9.5.1 were already
in the shared Gradle home. The loader version only provides the loader API at compile time: the jar asks
for `fabricloader >=0.16.0` (from `common/`), and Fabric API 0.116.18 itself asks for `>=0.15.11` and
`"minecraft": ">=1.21- <1.21.2-"` (its `fabric.mod.json`), so the jar's own bound is the real one.

## Differences from the reference, file by file

`build.gradle`: the one of `versions/1.21.11` (plugin id `net.fabricmc.fabric-loom-remap`), otherwise
the reference's: `common/` as source directories (main, test, resources), the same `processResources`
expansion, the same test setup, `release` from `java_version`.

`settings.gradle`: the root project name only.

`gradle.properties`: the versions above; `minecraft_dependency=>=1.21 <=1.21.1` (see "The family");
`org.gradle.jvmargs=-Xmx1536m`, `org.gradle.daemon=false`.

`OverlayPayload`: no change. `ResourceLocation.fromNamespaceAndPath` (since 1.21), `CustomPacketPayload`,
its `Type` record and `codec(StreamMemberEncoder, StreamDecoder)`, `StreamCodec`, and
`RegistryFriendlyByteBuf` all exist with the reference's signatures.

`ViewerMod`, API by API:

| Reference (1.21.10) | 1.21.1 |
|---|---|
| `ViewerCore<GpuBuffer>` | `ViewerCore<VertexBuffer>` |
| `net.fabricmc.fabric.api.client.rendering.v1.world.WorldRenderEvents.END_MAIN` | `net.fabricmc.fabric.api.client.rendering.v1.WorldRenderEvents.AFTER_TRANSLUCENT` (fabric-rendering-v1 5.2.1); its context is `net.fabricmc.fabric.api.client.rendering.v1.WorldRenderContext` |
| `new KeyMapping(String, InputConstants.Type, int, KeyMapping.Category)`, `KeyMapping.Category.MISC` | `new KeyMapping(String, InputConstants.Type, int, String)`, `KeyMapping.CATEGORY_MISC` (`"key.categories.misc"`, a constant the compiler inlines) |
| `PayloadTypeRegistry.playC2S()`/`playS2C()`, `ClientPlayNetworking.registerGlobalReceiver(Type, PlayPayloadHandler)`, `canSend(Type)`, `send(CustomPacketPayload)`, `context.client()`, `ClientPlayConnectionEvents.DISCONNECT`, `KeyBindingHelper.registerKeyBinding`, `ClientTickEvents.END_CLIENT_TICK`, `ClientCommandRegistrationCallback.EVENT`, `ClientCommandManager.literal`/`argument`, `FabricClientCommandSource.sendFeedback` | the same signatures, read in the remapped sources jars of fabric-networking-api-v1 4.3.1, fabric-key-binding-api-v1 1.0.47, fabric-lifecycle-events-v1 2.6.0, fabric-command-api-v2 2.2.28 |
| `Player.displayClientMessage`, `Options.renderDistance()`, `Camera.getPosition()`, `Camera.getLookVector()` | the same |

`core.frame(...)` allocates OpenGL buffers during uploads. The same exception handler covers
uploads and drawing. The layer logs the first failure and suspends rendering until
`/mcwizview clear` or reconnect. When a resource reload temporarily leaves the shader unavailable,
the layer skips that draw and tries again next frame.

## The render path

### The hook: `WorldRenderEvents.AFTER_TRANSLUCENT`

Fabric fires it (`WorldRendererMixin`, fabric-rendering-v1 5.2.1) at the call of
`Options.getCloudsType()` in `LevelRenderer.renderLevel`, which occurs once in that method (bytecode
offset 2445 in the 1.21.1 jar). What `renderLevel` does around it, read with `javap -c`:

- Offsets 703 to 722: `RenderSystem.getModelViewStack().pushMatrix().mul(frustumMatrix)`,
  `applyModelViewMatrix()`, before entities; popped at 2625. So at this event the model-view stack does
  hold the camera rotation. Fabric's Javadoc of `AFTER_TRANSLUCENT` ("The render state matrix will not
  include camera transformation") is stale for this version. The layer does not use the stack anyway; see
  "Matrices".
- Fast and Fancy (`transparencyChain == null`): translucent terrain (`renderSectionLayer(translucent)`,
  which writes depth), then lines and the remaining buffered entity batches, tripwire, particles; then the
  event. Everything goes to the main target, so the depth buffer at the event holds opaque and translucent
  terrain and entities.
- Fabulous: translucent terrain and tripwire into `translucentTarget` (after `copyDepthFrom(main)`),
  particles into `particlesTarget` between `PARTICLES_TARGET.setupRenderState()` and
  `clearRenderState()`; the clear lambda (`RenderStateShard.method_23522`) binds the main target again
  when shader transparency is on. Then the event. So in Fabulous the overlay is drawn into the main target
  against the main depth buffer, which holds opaque terrain and solid entities only.
- After the event: clouds (in Fabulous into `cloudsTarget`), weather and the world border (in Fabulous
  into `weatherTarget`), then in Fabulous `transparencyChain.process`, then `renderDebug`, where Fabric
  fires `LAST` (and `END` at the return).

Why not `LAST` or `END`: in Fabulous the post chain `shaders/post/transparency.json` ends with a `blit`
pass whose out target is `minecraft:main`, and `PostPass.process` calls `outTarget.clear(...)` before
drawing; `RenderTarget.clear` clears colour and, since the main target uses depth, depth too. At `LAST`
the world's depth is gone in Fabulous, and the overlay would show through terrain. In Fast and Fancy `LAST`
would work and would draw after clouds and weather, but it would then be a different point in the frame
from the reference's and from this layer's own Fabulous path; `AFTER_TRANSLUCENT` is the place that
matches the reference's `END_MAIN`: after translucent terrain, before clouds and weather.

What follows from the choice (by reading, not seen):

- Fast and Fancy: water, stained glass, and ice in front of a part write depth, so the part is hidden
  behind them rather than tinted. Clouds and rain are drawn after the overlay and blend over it where they
  lie behind a part but in front of the terrain or sky behind it (the overlay writes no depth). The
  reference has the same order (translucent terrain before `END_MAIN`, clouds and weather after).
- Fabulous: the overlay becomes part of the main colour, which the `transparency` program treats as the
  opaque bottom layer at the main depth. Translucent layers (water, glass, particles, clouds, weather, item
  entities) are composited over every pixel where they lie in front of the opaque surface, also where
  they lie behind the overlay. A part above water with the sea behind it is tinted by the water; a part
  under water is seen through it, tinted, not hidden. To do better the overlay would have to go into one
  of the translucent targets with a depth of its own, which the composite treats as one layer per target;
  not tried.

### The shader

`GameRenderer.getPositionColorShader()`, a static getter returning the core shader `position_color` as a
`ShaderInstance` (how later versions fetch shaders was not looked at). In the 1.21.1 client jar its
uniforms are `ModelViewMat`, `ProjMat`, and `ColorModulator`; the vertex shader is `ProjMat * ModelViewMat *
vec4(Position, 1.0)`, the fragment shader discards alpha 0 and outputs `vertexColor * ColorModulator`. No
fog and no samplers. The layer passes the shader to `drawWithShader` directly and never calls
`RenderSystem.setShader`, so the game's current shader stays as it was.

### Modelled on: the stars

`LevelRenderer.createStars` builds a `QUADS` mesh once and keeps it on the card: `new
VertexBuffer(VertexBuffer.Usage.STATIC)`, `bind()`, `upload(MeshData)`, `VertexBuffer.unbind()`. The star
draw in `renderSky` (offsets 949 to 1021): `RenderSystem.setShaderColor(b, b, b, b)`, `starBuffer.bind()`,
`starBuffer.drawWithShader(poseStack.last().pose(), projectionMatrix, GameRenderer.getPositionShader())`,
`VertexBuffer.unbind()`, then `setShaderColor(1, 1, 1, 1)`, `disableBlend()`, `defaultBlendFunc()`. The
layer does the same per part, with these differences: the position-colour shader instead of the position
shader, the per-part offset in the model-view matrix, and the state put back to what it was rather than to
the defaults the sky assumes.

What the calls do, in 1.21.1:

- `VertexBuffer.upload(MeshData)` uploads the vertices with `glBufferData`, binds the shared sequential
  quad index buffer (`RenderSystem.getSequentialBuffer(QUADS)`, which grows as needed) into the vertex
  array, and closes the `MeshData`. The vertex array must be bound first, as `createStars` does, or the
  index buffer binding lands in another vertex array.
- `drawWithShader(modelView, projection, shader)` on the render thread is `shader.setDefaultUniforms(mode,
  modelView, projection, window)`, `shader.apply()`, `draw()`, `shader.clear()`. `setDefaultUniforms` sets
  `ModelViewMat` and `ProjMat` from the arguments and `ColorModulator` from `RenderSystem.getShaderColor()`.
  `apply()` uses the program and uploads dirty uniforms; it touches no blend state (core shaders have no
  `BlendMode` in this version; only post-effect programs do). `clear()` uses program 0, which is what every
  vanilla draw leaves behind.
- `VertexBuffer.draw()` is `RenderSystem.drawElements(GL_TRIANGLES, indexCount, type)` over the whole
  buffer. The layer draws the whole buffer: each handle holds exactly the `quadCount` that the core passes
  with it, because the core takes both from the same upload.

The upload. `Gpu.upload` gets the core's baked vertices (16 bytes each, native order). They are fed to a
`BufferBuilder(ByteBufferBuilder, QUADS, POSITION_COLOR)` vertex by vertex (`addVertex(x, y, z)`, then
`setColor` with the four colour bytes in memory order), `buildOrThrow()`, and uploaded once; nothing is
built or uploaded again per frame. The `ByteBufferBuilder` is the layer's own, sized exactly
(`ensureCapacity` only grows when more is asked than the capacity) and freed right after the upload; the
`Tesselator`'s shared one is not used, because a part of up to 32 MB would stay allocated in it. Feeding a
`BufferBuilder` costs a few native writes per vertex on the render thread; the core sends at most 4 MB of
vertices (262144) per frame. `DefaultVertexFormat.POSITION_COLOR` is `Position` (3 floats) and `Color` (4
unsigned bytes), 16 bytes, the core's layout; the layer checks the size and throws otherwise.

### Matrices

`context.positionMatrix()` and `context.projectionMatrix()` are the two matrices `renderLevel` receives
(`WorldRenderContextImpl.prepare` stores them under those names). `GameRenderer.renderLevel` makes the
first from the camera's rotation alone (`new Matrix4f().rotation(camera.rotation().conjugate(...))`) and
the second from the perspective with view bobbing and the nausea effect multiplied in. `renderSectionLayer`
hands exactly these two to the terrain shader as `ModelViewMat` and `ProjMat`, with the section's offset to
the camera in `ChunkOffset`. The overlay uses `ModelViewMat = positionMatrix * translate(offset)` with the
core's offset of the part's origin to the camera, so a part goes through the same transform as terrain.
One `Matrix4f` is reused for all parts; `Uniform.set(Matrix4f)` copies it.

### State: what is set and how it is put back

Set for the draw, all through `RenderSystem` (which keeps `GlStateManager`'s cache in step): blend on,
`blendFuncSeparate(SRC_ALPHA, ONE_MINUS_SRC_ALPHA, ONE, ONE_MINUS_SRC_ALPHA)` (the game's
`TRANSLUCENT_TRANSPARENCY`, read in `RenderStateShard`), depth test on,
`depthFunc(GL_LEQUAL)`, `depthMask(false)`, polygon offset fill on with factor 0 and units -1 (normal depth
bias, as the labeling mod uses on newer versions, to avoid gaps at steps without moving faces), cull on
(faces counter-clockwise seen from outside; OpenGL's default front face and culled face are counter-clockwise
and back, and no class under `com/mojang` or `net/minecraft/client` in the 1.21.1 jar references `glFrontFace`
or `glCullFace`), and per part the shader colour and the bound vertex array. The blend factors are those of
the reference's `BlendFunction.TRANSLUCENT` too (checked in the 1.21.10 jar).

Put back, in a `finally`: the blend flag, the four blend factors, the depth test flag, the depth function,
the depth mask, the polygon offset fill flag and its factor/units, the cull flag, and the shader colour, to
the values they had before. `GlStateManager` keeps its copy of that state in private fields without getters
(`BLEND`, `DEPTH`, `POLY_OFFSET`, `CULL`), and a mod without a mixin cannot read them, so the layer reads
the values from OpenGL (`glIsEnabled`, `glGetInteger`, `glGetBoolean`, `glGetFloat`: twelve queries, once per
frame and only in frames that draw something) and restores them through `RenderSystem`. The shader colour is
copied from `RenderSystem.getShaderColor()`, which returns the live array. The vertex array is left as the
game's own code leaves it after every `VertexBuffer` draw (sky, stars, terrain): `VertexBuffer.unbind()`,
which binds vertex array 0 and calls `BufferUploader.invalidate()`, so the game binds its immediate buffer
again on the next immediate draw. `upload` also ends with `unbind()`, and leaves `GL_ARRAY_BUFFER` bound to
the uploaded buffer, as every vanilla upload does. Not touched: the blend equation (every vanilla program
that sets one sets `add`), colour mask, polygon mode, textures, the framebuffer binding, the viewport.

What vanilla leaves at this point, for reference: `ParticleEngine.render` turns the depth test on and ends
with `depthMask(true)` and `disableBlend()`.

How sure: fairly sure that the transform, the depth test against the world, the blending order, and the
state handling are what the game's own code does for comparable draws, because each call was read in the
1.21.1 bytecode. Not sure about anything on screen. The parts most likely to be wrong unnoticed: the
cost of the twelve state queries per frame (a driver that queues GL commands on another thread, such as
NVIDIA's threaded optimisation, has to catch up for the first one), and the Fabulous artefacts described
under "The hook".

## The family: 1.21 and 1.21.1

The same sources were built against 1.21 in a scratch copy, `D:\Projects\MCwiz-data\tmp\viewer-family-1.21`
(copies of `common/` and of this directory, `diff -r` identical to the originals), with
`gradlew assemble '-Pminecraft_version=1.21' '-Pfabric_api_version=0.102.0+1.21'` (the newest `+1.21`
Fabric API; the build files are the ones here). The quotes matter in PowerShell: unquoted, it passes
`-Pminecraft_version=1` and `.21` as separate arguments, Loom fails with "Failed to find minecraft version: 1",
and leaves an empty directory `caches\fabric-loom\1` in the Gradle home (removed after that attempt).
Results:

- The layer compiles unchanged, and all 30 classes are byte-identical with those built against 1.21.1:
  the Mojang-named output of `compileJava` and the classes in the remapped, intermediary-named jars. The
  jars differ only in `Fabric-Minecraft-Version` in the manifest and the version string in
  `fabric.mod.json`.
- Identical classes only say that every name and descriptor the layer uses exists in both versions under
  the same intermediary name. What the game does there was compared too: `javap -p -c` of both mapped jars,
  constant pool indices stripped, shows no difference at all in `LevelRenderer`, `GameRenderer`, `Camera`,
  `VertexBuffer`, `BufferBuilder`, `ByteBufferBuilder`, `MeshData`, `BufferUploader`, `VertexFormat`,
  `DefaultVertexFormat`, `ShaderInstance`, `Uniform`, `RenderSystem` and its `AutoStorageIndexBuffer`,
  `GlStateManager`, `RenderTarget`, `PostPass`, `PostChain`, `RenderStateShard`, `ParticleEngine`,
  `KeyMapping`, `CustomPacketPayload`, `ResourceLocation`. As a control, `SharedConstants` does differ
  (`WORLD_VERSION` 3953 and 3955). The shader files `core/position_color.json`, `.vsh`, `.fsh`,
  `post/transparency.json`, `program/transparency.fsh`, `program/blit.json` are byte-identical in the two
  client jars.
- fabric-rendering-v1 of Fabric API 0.102.0+1.21 (5.0.5) and of 0.116.18+1.21.1 (5.2.1): `WorldRendererMixin`,
  `WorldRenderEvents`, and `WorldRenderContextImpl` are the same source, so `AFTER_TRANSLUCENT` fires at the
  same place with the same matrices. Fabric API 0.116.18+1.21.1 itself declares `>=1.21- <1.21.2-`.

Hence `minecraft_dependency=>=1.21 <=1.21.1`. Fabric Loader 0.19.3's `VersionPredicate.parse` accepts 1.21,
1.21.1-rc.1, and 1.21.1 and refuses 1.21-rc.1, 1.20.6, 1.21.2-beta.1, and 1.21.2. 1.21.1-rc1 is inside the
range and was not compared.

## Not verified

- Nothing ran in the game; no client was started. The look of `/mcwizview demo` (the sphere east of the
  player, the three bars to the south-east, hidden by terrain in front, the far side visible through the
  near side, no seams) has to be checked by a person, in Fast or Fancy and in Fabulous, also with water
  and clouds behind and in front of a part.
- The plugin channel, the command, the key binding (it should appear under "Miscellaneous" in the controls
  screen), and leaving a world were not exercised.
- That restoring blend, depth, and cull from `glGet` values is right when another mod changed OpenGL state
  behind `GlStateManager`'s back: the restore then also corrects `GlStateManager`'s copy; the opposite case,
  where the copy says on and OpenGL says off, makes the layer's own `enable` calls no-ops. Not looked at.
- Sodium, Iris with shader packs, and other renderer mods on 1.21.1.
- The cost of the per-frame state queries and of feeding up to 4 MB of vertices per frame through a
  `BufferBuilder`.
- Fabric API builds for 1.21 older than 0.102.0 (the jar accepts any Fabric API) and 1.21.1-rc1.
- `runClient` with this Loom and loader.

## What the core could have done instead

Nothing was needed from `common/`. One thing would save work here: `Gpu.upload` hands over the vertices
already in the game's `POSITION_COLOR` layout, and in this version the only public way onto the card is a
`MeshData`, so the layer copies them vertex by vertex through a `BufferBuilder`. That is a layer matter
(a raw copy into a `ByteBufferBuilder` and a hand-made `MeshData.DrawState` would also work, but leans on
more internals) and needs no change in the core.
