# The viewer for Minecraft 1.21.4

A port of `versions/1.21.10` back to 1.21.4 (2026-11-30). The layer has the same three classes and
follows the same contract (README, "What a version layer does"). 1.21.4 comes before the render
rewrite of 1.21.5, so `OverlayGpu` is written anew; `OverlayPayload` is unchanged and `ViewerMod`
changes in three places. Status: it compiles and the tests of `common/` pass; **nothing has been
run in the game**, so the look of the overlay is not verified.

## Build

```powershell
$env:JAVA_HOME = 'C:\Program Files\Zulu\zulu-21'
$env:Path = "$env:JAVA_HOME\bin;" + $env:Path
$env:GRADLE_USER_HOME = 'D:\Projects\MCwiz-data\gradle-home'
.\gradlew.bat build --no-daemon
```

Result on 2026-11-30 (also with `--warning-mode all`, which printed no deprecation): `BUILD
SUCCESSFUL`; 23 tests (`MaskCachePlanTest` 9, `MaskMesherTest` 9, `OverlayCoreTest` 5), no failures,
none skipped; `build\libs\mcwiz-viewer-0.1.0+1.21.4.jar`, 66665 bytes, class files major version 65,
remapped to intermediary (`Fabric-Mapping-Namespace: intermediary`). Its `fabric.mod.json` says
`"minecraft": "1.21.4"`, `"java": ">=21"`. Every reference the layer's classes make to the game
(67 members) was looked up in Loom's intermediary 1.21.4 jar and exists there.

## Versions and where they come from

| What | Version | Source |
|---|---|---|
| Minecraft | 1.21.4 | |
| Fabric Loader | 0.19.3 | `fabric-example-mod`, branch `1.21.4`, commits `8195cf3adc` (2026-06-27) and `601a7358d8` (2026-08-15) |
| Fabric API | 0.119.4+1.21.4 | `fabric-api` `maven-metadata.xml` (lastUpdated 2026-11-24): the newest `+1.21.4` build; also the example branch's value at those commits and today |
| Loom | 1.17-SNAPSHOT (resolved to 1.17.21) | the same commits |
| Gradle | 9.5.1 | the wrapper of the same commits |
| Java | 21 (Zulu 21) | runs Gradle and is the `release` the code is compiled for; the example mod and Fabric API 0.119.4 both require Java 21 |

This is the setup of `versions/1.21.11` with other game and Fabric API versions, and it is exactly
what the example mod's 1.21.4 branch shipped from June to August 2026. Today that branch says Loom
1.19-SNAPSHOT, Gradle 9.8.2, and loader 0.20.1; by the table in `versions/1.21.11/NOTES.md` (not
checked again here) Loom 1.18 and later need Gradle to run on Java 25, against the README's
"21 for 1.20.5 to 1.21.11". Gradle 9.5.1 was already in the shared Gradle home.

For players the real lower bounds come from Fabric API 0.119.4+1.21.4, whose `fabric.mod.json`
depends on `fabricloader >=0.16.9`, `minecraft >=1.21.4- <1.21.5-`, `java >=21`; the jar itself only
asks for `fabricloader >=0.16.0` (from `common/`).

## Differences from the reference, file by file

`build.gradle`: a copy of `versions/1.21.11/build.gradle`. Against the reference only the plugin id
differs (`net.fabricmc.fabric-loom-remap`, the id under which Loom 1.14 and later publish the plugin
for obfuscated game versions). `common/` is compiled in as source directories (main, test, resources),
`processResources` expands the same three values, `release` comes from `java_version`.

`settings.gradle`: the root project name only.

`gradle.properties`: the versions above; `minecraft_dependency=1.21.4`;
`org.gradle.jvmargs=-Xmx1536m` instead of `-Xmx2G`.

Wrapper: `gradlew`, `gradlew.bat`, and `gradle/wrapper/` copied from `versions/1.21.11`; its
`gradle-wrapper.jar` is byte for byte the reference's, only `distributionUrl` says 9.5.1 instead of
8.14.2.

`OverlayPayload`: unchanged. `ResourceLocation.fromNamespaceAndPath`, `CustomPacketPayload.Type(
ResourceLocation)`, `CustomPacketPayload.codec(StreamMemberEncoder, StreamDecoder)`,
`RegistryFriendlyByteBuf`, and `StreamCodec` exist in 1.21.4 with the reference's signatures.

`ViewerMod`:
- The mesh handle `H` is `com.mojang.blaze3d.vertex.VertexBuffer` instead of `GpuBuffer`.
- `KeyMapping(String, InputConstants.Type, int, String)`: the category is a string, the translation
  key of the heading, and `KeyMapping.CATEGORY_MISC` is `"key.categories.misc"`. 1.21.10's
  `KeyMapping.Category` does not exist.
- The render event is `net.fabricmc.fabric.api.client.rendering.v1.WorldRenderEvents.LAST`
  (`fabric-rendering-v1` 10.2.1) instead of `...rendering.v1.world.WorldRenderEvents.END_MAIN`; its
  context is `...rendering.v1.WorldRenderContext`, whose pose stack is `matrixStack()` instead of
  `matrices()`. Why `LAST` is the same place as `END_MAIN` is under "The render path".
- Everything else has the reference's signatures, checked with `javap` on the class files of the
  Fabric API 0.119.4 modules: `PayloadTypeRegistry.playC2S()/playS2C().register(Type, StreamCodec)`,
  `ClientPlayNetworking.registerGlobalReceiver(Type, PlayPayloadHandler)` with `Context.client()`,
  `canSend(Type)`, `send(CustomPacketPayload)`, `ClientPlayConnectionEvents.DISCONNECT`
  `(ClientPacketListener, Minecraft)`, `KeyBindingHelper.registerKeyBinding`,
  `ClientTickEvents.END_CLIENT_TICK`, `ClientCommandManager.literal/argument`,
  `ClientCommandRegistrationCallback.EVENT` `(CommandDispatcher, CommandBuildContext)`,
  `FabricClientCommandSource.sendFeedback(Component)`.

`OverlayGpu`, API by API:

| Reference (1.21.10) | Here (1.21.4) |
|---|---|
| `GpuDevice.createBuffer(name, USAGE_VERTEX, ByteBuffer)` | `new VertexBuffer(BufferUsage.STATIC_WRITE)`; the baked vertices fed once into a `BufferBuilder` (quads, `DefaultVertexFormat.POSITION_COLOR`) on a `ByteBufferBuilder` of its own, sized to the mesh; `VertexBuffer.bind()` and `upload(MeshData)`; the `ByteBufferBuilder` is freed right after. Nothing is built or uploaded per frame. |
| `GpuBuffer.close()` | `VertexBuffer.close()` (deletes the vertex buffer and the vertex array) |
| `RenderPipeline` from `DEBUG_FILLED_SNIPPET` with cull, without depth write | State set through `RenderSystem`: `enableBlend`, `blendFuncSeparate(SRC_ALPHA, ONE_MINUS_SRC_ALPHA, ONE, ONE_MINUS_SRC_ALPHA)` (the game's `TRANSLUCENT_TRANSPARENCY`), `enableDepthTest`, `depthFunc(GL_LEQUAL)`, `depthMask(false)`, `enablePolygonOffset`, `polygonOffset(-0.1f, -1.0f)` (same depth bias as `labeling-mod`'s `withDepthBias(-0.1f, -1.0f)`), `enableCull`; shader `CoreShaders.POSITION_COLOR` |
| `DynamicUniforms.Transform` per part (model-view, colour) | Per part a model-view matrix handed to `VertexBuffer.drawWithShader(modelView, projection, shader)`, and `RenderSystem.setShaderColor(r, g, b, a)`, which `CompiledShaderProgram.setDefaultUniforms` copies into the shader's `ColorModulator` |
| `RenderPass`, the sequential index buffer, `drawIndexed` | `VertexBuffer.bind()` and `drawWithShader`, which runs `setDefaultUniforms`, `apply`, `draw` (`RenderSystem.drawElements`), and `clear`. A mesh without index data gets the game's shared sequential quad index buffer (`RenderSystem.getSequentialBuffer(QUADS)`) bound into its vertex array at upload, and `draw` reads that buffer's index type when it draws. |
| Colour and depth views of the main target, with the output overrides | Nothing to choose: OpenGL draws into the bound framebuffer, which at `LAST` is the main target (see below) |
| `client.gameRenderer.getMainCamera()` | `context.camera()`, the camera `GameRenderer` passed to this render; `getPosition()` and `getLookVector()` as in 1.21.10 |
| Shared exception handler for `core.frame` and drawing | The layer also restores the saved OpenGL state in `finally` if an upload or draw fails |
| (nothing to restore) | The OpenGL state is read before the first change of a frame and put back at its end (see below) |

The shader is fetched with `Minecraft.getShaderManager().getProgram(CoreShaders.POSITION_COLOR)`, the
1.21.2 way (a `ShaderProgram` record naming `minecraft:core/position_color` and its vertex format,
compiled into a `CompiledShaderProgram`), every frame, because a resource reload compiles it anew. It
is not set through `RenderSystem.setShader`, so the shader the game's immediate drawing uses is left
alone. When `getProgram` returns null during a resource reload, the layer skips that draw and
tries again next frame. `position_color` in 1.21.4 (`.vsh`, `.fsh`, `.json` read from the client jar) has the
uniforms `ModelViewMat`, `ProjMat`, `ColorModulator`, no samplers and no fog, and discards only
vertices of alpha 0; the vertices here are white with alpha 255. The reference's pipeline uses the
same shader name.

`BufferBuilder.setColor` writes red, green, blue, alpha in that byte order (`putRgba`: ARGB to ABGR,
stored little-endian), the order the baked vertices have. The layer reads the four bytes and passes
them on rather than assuming white, and checks that `POSITION_COLOR` is 16 bytes a vertex, as
`MaskMesher.VERTEX_BYTES` says.

## The render path

### The hook

`WorldRenderEvents.LAST`. In `fabric-rendering-v1` 10.2.1 it is `@Inject(method = "method_62214",
at = @At("RETURN"))` on `LevelRenderer` (read from the annotations of the compiled
`WorldRendererMixin`; the refmap maps `method_62214` to the lambda of `addMainPass` with the
descriptor of the main pass). The tail of that lambda in 1.21.4 (`javap -c` on the mapped jar) is:
solid, cutout-mipped, and cutout terrain; entities; block entities; the solid block outline; debug
renderers; translucent item sheets and glints; block breaking; the water mask; then, after clearing the
translucent target and copying the main depth into it when that target exists, `renderSectionLayer(
translucent)`, `renderSectionLayer(tripwire)`, the translucent block outline, `bufferSource.endBatch()`,
`profiler.pop()`, return. So `LAST` comes after translucent terrain, inside the frame pass that
reads and writes the main target. This corresponds to where the reference's `END_MAIN` fires in
1.21.10: at the last `endBatch()` of that version's main-pass lambda, after translucent terrain, per
`versions/1.21.11/NOTES.md` (not read again in the 1.21.10 jar here).

The bound framebuffer at that point is the main target: the main pass calls
`main.bindWrite(false)` before the entities, and every output state of the game's render types that
binds another target (translucent, item entity, particles, weather, clouds) rebinds
`getMainRenderTarget().bindWrite(false)` in its clean-up (the lambdas of `RenderStateShard`; traced
through the bootstrap methods for `TRANSLUCENT_TARGET`, whose setup binds the translucent target when
there is one and the main target otherwise; the other four lambda pairs have the same shape).
`LevelRenderer.renderLevel` pushes `positionMatrix` (the camera's rotation) onto
`RenderSystem.getModelViewStack()` before it builds the frame graph and pops it after
`FrameGraphBuilder.execute`, and `RenderSystem.getModelViewMatrix()` returns that stack, so the camera
rotation is there during `LAST`. `context.matrixStack()` is the `PoseStack` the main pass creates
(Fabric captures it at its `new`), and `checkPoseStack` keeps it at identity between the stages.

`AFTER_TRANSLUCENT` would also do: Fabric adds it as a frame pass of its own that reads and writes
the main target, just before the clouds pass, so it too comes before particles, clouds, weather, and
the fabulous composite. `LAST` was taken because it is the reference's place and its context carries
the main pass's pose stack.

### What the overlay does with translucent things, by graphics mode

- Fast and fancy: translucent terrain is drawn into the main target and writes depth (its composite
  state sets no write mask, so the builder's default `COLOR_DEPTH_WRITE` applies). Water, stained glass,
  and ice in front of an overlay face therefore hide it like any block; an underwater build is not
  visible from above the water.
- Fabulous: translucent terrain went to the translucent target, which has its own depth (the main
  depth copied in, then its own writes); the main depth holds opaque geometry only. The overlay, drawn
  into the main target, is hidden only by opaque geometry. The transparency pass after it
  (`shaders/post/transparency.fsh`) takes the main colour, overlay included, as the bottom layer at the
  main depth and blends every other layer (translucent, item entities, particles, weather, clouds) that
  is nearer than that depth over it, farthest first. Since the overlay writes no depth, its pixels count
  as lying at the opaque surface behind them: water in front of an overlay face tints it, which is
  right, and water behind the face but in front of the ground behind it tints it too, as if the face
  lay under water.
- In all modes, particles, rain, and clouds come after `LAST` and are depth-tested against a depth
  buffer the overlay did not write to, so those that lie behind an overlay face but in front of what is
  behind it are drawn over the face.

All three follow from drawing inside the main pass without writing depth, which the reference does too;
none of it was looked at on screen.

### The draw, and what it was modelled on

The game's own draw of a buffer it keeps on the card, read with `javap -c`:
`SkyRenderer.renderStars` pushes the model-view stack and multiplies the pose in, sets the shader
colour and fog, calls `VertexBuffer.drawWithRenderType(RenderType.stars())`, and puts colour and fog
back; `drawWithRenderType` is `setupRenderState()`, `bind()`,
`drawWithShader(RenderSystem.getModelViewMatrix(), RenderSystem.getProjectionMatrix(),
RenderSystem.getShader())`, `VertexBuffer.unbind()`, `clearRenderState()`. The layer does the same
with its own state instead of a render type: no render type matches (the debug quads type does not
cull and writes depth), and a render type's clean-up sets the game's defaults rather than what was
there. The values come from the game's state shards: `TRANSLUCENT_TRANSPARENCY` (above), the
`<=` depth test (`enableDepthTest`, `depthFunc(515)`), the write mask (`depthMask`), and `CULL`
(`enableCull`).

Per frame, with the parts farthest first:

- model-view = `RenderSystem.getModelViewMatrix()` × `context.matrixStack().last().pose()` ×
  translation by the part's offset, which the core took relative to the camera in doubles. The
  uniform copies the matrix, so one `Matrix4f` serves all parts.
- projection = `RenderSystem.getProjectionMatrix()`. `GameRenderer.renderLevel` sets it to the same
  `Matrix4f` (with view bobbing) that it hands to `LevelRenderer.renderLevel`, whose main pass draws
  the terrain with it; the overlay's depth is therefore computed as the terrain's.
- `RenderSystem.setShaderColor(part colour)`, `VertexBuffer.bind()`, `drawWithShader(...)`: one draw
  call per part. The vertices are never touched again after the upload.

### State set and put back

Changed by the layer and put back at the end of every frame in which it uploaded, released, or drew
anything: blend on or off, the four blend factors, depth test on or off, depth function, depth mask,
polygon offset on or off and its factor and units, face culling on or off, the shader colour
(`RenderSystem.getShaderColor()`, copied, since it returns the array `RenderSystem` keeps), the bound
vertex array, the `GL_ARRAY_BUFFER` binding (changed by uploads), and the current program
(`drawWithShader` ends with `glUseProgram(0)`). `GlStateManager`
keeps its copy of this state private and has no getters, so the values are read from OpenGL itself
(`glIsEnabled`, `glGetBoolean`, `glGetFloat`, `GlStateManager._getInteger`) before the first change and put back
through `RenderSystem` and `GlStateManager`, so that `GlStateManager`'s copy agrees with OpenGL
afterwards. `GlStateManager` keeps no copy of the vertex array, buffer, or program bindings. Before the
vertex array is put back, `BufferUploader.invalidate()` is called, as `VertexBuffer.bind` and `unbind`
do, so that the game's immediate drawing binds its own buffer again.

From the state shards, the game's resting state between its draws at this point is blend off with the
default factors, depth test off with `LEQUAL`, depth mask on, cull on, shader colour 1, 1, 1, 1, so in
a plain game the restore writes those back.

Assumed and not touched: colour mask (all channels on), blend equation (add), polygon mode (fill),
cull face (back), front face (counter-clockwise, the order `MaskMesher.corners` produces), the bound
framebuffer and viewport, textures (`position_color` has no samplers, so `apply` and `clear` bind none).

Cost: per frame with anything to do, 15 OpenGL state queries and one cached shader colour read plus one shader lookup; per part a vertex array
bind, the default uniforms, `glUseProgram`, the uniform upload, and `glDrawElements`. Per mesh one Java
loop over its vertices on the render thread; the core uploads at most 4 MB a frame (262144 vertices).

### How sure

Every call and every piece of state above exists as described in the 1.21.4 jar (`javap -p` and
`javap -c`), and the draw follows the stars path call for call apart from the state, which is set
directly. Fairly sure it draws what the reference draws; not sure about anything a person would see,
which nobody has looked at.

## 1.21.3

The same sources were compiled against 1.21.3 with Fabric API 0.114.1+1.21.3 (`fabric-rendering-v1`
8.0.8) in a scratch copy under `D:\Projects\MCwiz-data\tmp`, deleted afterwards: `compileJava` and
`remapJar` succeed. The two remapped jars reference exactly the same 170 external classes and members,
by intermediary name and descriptor. On 1.21.3 `LAST` is injected at the same place (`method_62214`,
`RETURN`), the tail of the main pass is call for call the same, and `CoreShaders.POSITION_COLOR`
exists. So the 1.21.4 jar would probably also run on 1.21.3 with `minecraft_dependency` widened to
`>=1.21.3 <1.21.5`; that was not done, because nothing was run on either version. The jar says
1.21.4 only.

## Not verified

- Nothing ran in the game: no client was started. `/mcwizview demo` (the sphere east of the player,
  the three bars to the south-east, hidden by terrain in front, the far side visible through the near
  side, no seams) has to be checked by a person, in fast or fancy and in fabulous.
- The plugin channel, the command, the key binding, and leaving a world were not exercised either.
- The behaviour with translucent things above is read from the code only.
- Sodium, Iris and shader packs, and ImmediatelyFast on 1.21.4 were not looked at. The restore
  assumes `GlStateManager`'s copy of the state matched OpenGL before the layer ran; a mod that changes
  OpenGL state behind `GlStateManager` would break that, and the game's own drawing with it.
- That 15 OpenGL state queries and one cached shader colour read per frame cost nothing worth measuring is an assumption.
- After a failure the layer stops calling `core.frame`, as the reference does, so the meshes stay on
  the card until the next world frame after `/mcwizview clear` or reconnect.
- `runClient` with this Loom and loader was not tried.
- The sources jar Loom wrote into `.gradle\loom-cache\remapped_mods` for `fabric-networking-api-v1`
  4.4.0 shows the old `FabricPacket` API, while its class files and the original sources jar in the
  Gradle cache have the payload API. Every Fabric API signature above was therefore taken from the
  class files.
