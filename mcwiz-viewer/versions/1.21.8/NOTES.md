# The viewer for Minecraft 1.21.6 to 1.21.8

A port of `versions/1.21.10` back to 1.21.8 (2026-11-30). The layer has the same three classes and the same
contract (README, "What a version layer does"). Built against 1.21.8; the jar declares `>=1.21.6 <=1.21.8`
(see "The family" for what that rests on). Status: it compiles and the tests of `common/` pass; **nothing
has been run in the game**, so the look of the overlay is not verified.

## Build

```powershell
$env:GRADLE_USER_HOME = 'D:\Projects\MCwiz-data\gradle-home'
$env:JAVA_HOME = 'C:\Program Files\Zulu\zulu-21'
$env:Path = "$env:JAVA_HOME\bin;" + $env:Path
.\gradlew.bat build --no-daemon
```

Result on 2026-11-30: `BUILD SUCCESSFUL`; 23 tests (`MaskCachePlanTest` 9, `MaskMesherTest` 9, `OverlayCoreTest` 5),
no failures, none skipped; `build\libs\mcwiz-viewer-0.1.0+1.21.8.jar`, 64709 bytes, class files major version 65,
`Fabric-Mapping-Namespace: intermediary`, `fabric.mod.json` with `"minecraft": ">=1.21.6 <=1.21.8"`.
A full rebuild with `--warning-mode all --rerun-tasks` printed no warning or deprecation. The first configure of a
new game version downloads and remaps the game (1.5 to 3 minutes here); later builds take about 20 seconds.

Depth: the overlay pipeline uses normal depth with `withDepthBias(-0.1f, -1.0f)` (as in the labeling mod's
proposal renderer) instead of a mesh offset, so coplanar faces do not gap. `core.frame` and its uploads are inside
the render error guard.

## Versions and where they come from

| What | Version | Source |
|---|---|---|
| Minecraft | 1.21.8 | target of the port |
| Fabric Loader | 0.19.3 | `fabric-example-mod`, branch `1.21.8`, commits `2a02f94615` (2026-06-27) and `369296da87` (2026-08-15) |
| Fabric API | 0.136.1+1.21.8 | `fabric-api` `maven-metadata.xml`: the newest `+1.21.8` build; also the value of the example branch at those commits |
| Loom | 1.17-SNAPSHOT (resolved to 1.17.21) | the same example commits |
| Gradle | 9.5.1 | the wrapper of the same commits |
| Java | 21 (Zulu 21.0.8) | runs Gradle and is the `release` the code is compiled for |

The example branch is regenerated from fabricmc.net's template every few weeks. Its head today (`8d15369809`,
2026-10-24) says Loom 1.19-SNAPSHOT, Gradle 9.8.2, and loader 0.20.1. By the table of Loom requirements in
`versions/1.21.11/NOTES.md` (from Loom's Gradle module metadata), Loom 1.18 and later need Gradle to run on Java 25,
so I took the last state of the branch with Loom 1.17. That is the same Loom, Gradle, and loader as `versions/1.21.11`,
and all three were in the shared Gradle home already. An older commit (`4f7432f00b`, 2026-04-08) used Loom 1.15,
Gradle 9.3.0, and loader 0.18.6 with the same Fabric API.

For the family builds (below): Fabric API 0.129.0+1.21.7 and 0.128.2+1.21.6, the newest builds for those versions in
`maven-metadata.xml`. They are also what the example branches `1.21.7` and `1.21.6` name today.

Each Fabric API build declares one game version (`0.136.1+1.21.8`: `"minecraft": ">=1.21.8- <1.21.9-"`, and
likewise for the other two) and `fabricloader >=0.16.13`. A player therefore runs the Fabric API of their own game
version, and the real loader lower bound is 0.16.13, not the `>=0.16.0` that `common/`'s `fabric.mod.json` asks for.

## Differences from the reference, file by file

`build.gradle`: the plugin id `net.fabricmc.fabric-loom-remap`, as in `versions/1.21.11` and in the example branch
for 1.21.8 (in every commit of it I read, back to the one with Loom 1.15). Everything else is the reference's: `common/` as source directories (main, test,
resources), the same `processResources` expansion, the same test setup, `release` from `java_version`.

`settings.gradle`: the root project name only.

`gradle.properties`: the versions above; `minecraft_dependency=>=1.21.6 <=1.21.8`; `-Xmx1536m`.

Wrapper: `gradlew`, `gradlew.bat`, and `gradle-wrapper.jar` are copies (the jar has the same SHA-256 as the
reference's); `gradle-wrapper.properties` points at Gradle 9.5.1, copied from `versions/1.21.11`.

`OverlayPayload`: unchanged.

`ViewerMod`:
- World render event. 1.21.8's Fabric API (`fabric-rendering-v1` 12.6.0) has the old API:
  `net.fabricmc.fabric.api.client.rendering.v1.WorldRenderEvents`, and not `...v1.world.WorldRenderEvents`. Its
  events are `START`, `AFTER_SETUP`, `BEFORE_ENTITIES`, `AFTER_ENTITIES`, `BEFORE_BLOCK_OUTLINE`, `BLOCK_OUTLINE`,
  `BEFORE_DEBUG_RENDER`, `AFTER_TRANSLUCENT`, `LAST`, and `END`; there is no `END_MAIN`. The layer registers on `LAST`
  (`Last.onLast(WorldRenderContext)`); why this one is under "The render path".
- Key binding. 1.21.8 has `KeyMapping(String, InputConstants.Type, int, String category)` and no
  `KeyMapping.Category`. The layer passes `KeyMapping.CATEGORY_MISC`, a compile-time constant
  (`"key.categories.misc"`) that javac inlines. It is one of the seven vanilla categories in `KeyMapping`'s static
  initialiser.

`OverlayGpu`:
- `WorldRenderContext` comes from the old package (`net.fabricmc.fabric.api.client.rendering.v1`).
- The pose stack is `context.matrixStack()` instead of `context.matrices()`. It is `@Nullable` in
  `WorldRenderContextImpl`: `prepare` clears it at the start of every frame, and it is set when the main pass creates
  its `PoseStack`. At `LAST` it is always set, but the layer treats null as the identity instead of throwing; that
  is the only change in behaviour.

Checked as a whole: I compared the constant pools of the two shipped (remapped) jars, keeping every class, method,
field, and string reference of the layer classes. They differ in exactly these places, and in no other reference
to the game, to blaze3d, or to Fabric API:
- the render event classes and `END_MAIN`/`LAST`;
- `matrices()`/`matrixStack()`;
- the `KeyMapping` constructor and `KeyMapping$Category.MISC` (`class_304$class_11900`) against the string
  `"key.categories.misc"`;
- `player.position()`, which is the same `Entity.position()` in source but has another intermediary name in
  each version (`method_19538` in 1.21.8, `method_73189` in 1.21.10).

## The render path

**The hook: `WorldRenderEvents.LAST`.** In 1.21.8's `LevelRenderer` (read with `javap -c` on the mapped jar):
- `renderLevel` pushes the camera matrix (its `Matrix4f` argument) onto `RenderSystem.getModelViewStack()` before
  it builds the frame graph, and pops it after `FrameGraphBuilder.execute`.
- `addMainPass` adds the frame pass `"main"`. That pass reads and writes `LevelTargetBundle.main`, which is
  `Minecraft.getMainRenderTarget()` imported into the graph, and also the translucent, item-entity, weather, and
  entity-outline targets when they exist. Its body is the lambda `method_62214`.
- The lambda draws:
  1. the opaque terrain group;
  2. entities and block entities;
  3. the opaque block outline;
  4. the debug renderer;
  5. glint, banner, and similar batches;
  6. the destroy progress and the water mask;
  7. `copyDepthFrom(main)` into the translucent target (Fabulous only);
  8. the `TRANSLUCENT` and `TRIPWIRE` terrain groups;
  9. the translucent block outline.

  It then calls `bufferSource.endBatch()`, pops the profiler, and returns.

Fabric 12.6.0 fires `LAST` at `@At("RETURN")` of `method_62214`. At that point translucent terrain is drawn, the
frame pass that owns the main target is still running, and the main target's depth texture holds the world's
depth.

The reference's `END_MAIN` (`fabric-rendering-v1` 16.2.0) fires at `INVOKE:LAST` of
`MultiBufferSource$BufferSource.endBatch()` in the same lambda, and the tail of that lambda in 1.21.10 is the same
sequence. So the only difference is that the last `endBatch()` runs before the overlay instead of after it. That call
flushes the batched lines of the translucent block outline, so those lines are now drawn under the overlay instead of
over it.

Not chosen: `AFTER_TRANSLUCENT`. In 1.21.8 Fabric adds it as a frame pass of its own (`"afterTranslucent"`, reading and
writing `main`), inserted at the `Options.getCloudsType()` call in `renderLevel`. That is after the particles pass, so
it is not the place the reference draws. Its documentation also says the model-view matrix there lacks the camera
transformation (from the `renderLevel` code it does not seem to, but I did not rely on it).

**Blaze3d, signatures.** `javap -p` on the mapped jars of 1.21.10 (from `C:\Users\admin\.gradle\caches\fabric-loom`)
and 1.21.8 (from `D:\Projects\MCwiz-data\gradle-home\caches\fabric-loom`) is identical for these classes:
- `RenderPass`, `RenderPipeline`, `RenderPipeline$Builder`, `RenderPipeline$Snippet`;
- `GpuDevice`, `GpuBufferSlice`, `GpuTextureView`;
- `DynamicUniforms`, `DynamicUniforms$Transform` (five components, line width included, in both);
- `RenderSystem$AutoStorageIndexBuffer`, `VertexFormat$Mode`, `VertexFormat$IndexType`;
- `CustomPacketPayload`, `ResourceLocation`, `InputConstants$Type`.

Where the listings differ, nothing the layer uses changed:
- `GpuBuffer`: `size` is a public field in 1.21.8.
- `RenderTarget`: `viewWidth` and `viewHeight` are extra in 1.21.8.
- `RenderSystem`: 1.21.8 has `setModelOffset`, `getModelOffset`, `resetModelOffset`, `getQuadVertexBuffer`, and
  another `flipFrame`.
- `CommandEncoder`: `writeToTexture` takes an `IntBuffer` in 1.21.8.
- `Camera`: `FOG_DISTANCE_SCALE` exists in 1.21.8; `getPosition()` and `getLookVector()` exist in both.

**Blaze3d, behaviour.** I compared bytecode method by method (constant-pool indices removed).
- Identical: `RenderPipeline$Builder` (`build()` defaults to `LEQUAL_DEPTH_TEST` and `PolygonMode.FILL`),
  `DynamicUniforms`, `DynamicUniforms$Transform`, `RenderSystem$AutoStorageIndexBuffer`, all of `GlRenderPass`, and
  `GlDevice.getOrCompilePipeline`. The `RenderSystem` methods the layer calls are identical too: `bindDefaultUniforms`
  (binds `Projection`, `Fog`, `Globals`, `Lighting`), `getModelViewMatrix`, `getDynamicUniforms`,
  `getSequentialBuffer`, and `getDevice`. So a pipeline nobody registered is still compiled on first use.
- Different, but not on the overlay's path:
  - `GlCommandEncoder.executeDraw`: 1.21.10 allows draws without vertices; 1.21.8 throws when slot 0 has no vertex
    buffer, and the layer always sets one.
  - `GlBuffer.close`: an `unmapBuffer` overload.
  - `DynamicUniformStorage.writeUniform(s)`: a log message only.
  - `GlDevice`: the AMD shader workaround has another name (and is also run from `clearPipelineCache`), and texture
    creation passes an `IntBuffer` instead of a `ByteBuffer` to `_texImage2D`.
  - `RenderPipeline`: a UI-shuffle debug sort key.
- `RenderSystem.outputColorTextureOverride` and `outputDepthTextureOverride` are set only by `GuiRenderer` and
  `PictureInPictureRenderer` and are set back to null afterwards, so they are null during the world render.
  `DynamicUniforms.reset()` is called once per frame, from `RenderSystem.flipFrame`.

**The pipeline.** `RenderPipelines.DEBUG_FILLED_SNIPPET` is built by the same bytecode in 1.21.8 and 1.21.10:
- `MATRICES_PROJECTION_SNIPPET` (uniform buffers `DynamicTransforms` and `Projection`);
- shaders `core/position_color`;
- `BlendFunction.TRANSLUCENT`;
- `POSITION_COLOR`, `QUADS`.

It does not turn depth writing off in either version (1.21.11 added that), and the layer turns it off itself.

The shader files `position_color.vsh`, `position_color.fsh`, `dynamictransforms.glsl`, and `projection.glsl` differ
only in their first line: `#version 150` in 1.21.8, `#version 330` in 1.21.10. The vertex shader ignores
`ModelOffset`. The fragment shader multiplies by `ColorModulator` and discards alpha 0.

**Modelled on** the game's own `RenderType$CompositeRenderType.draw(MeshData)` in 1.21.8 (read with `javap -c`).
Compared call by call with 1.21.10's, it differs in one argument: `writeTransform(getModelViewMatrix(), colour,
RenderSystem.getModelOffset(), getTextureMatrix(), getShaderLineWidth())`, where 1.21.10 passes a new zero vector as
the offset. 1.21.8's model offset is a field of `RenderSystem` that nothing in the game jar sets except
`RenderSystem` itself (`setModelOffset` has no caller outside it), and the shader ignores it. The layer passes zero,
as the reference does. The rest of `draw` is the reference's sequence:
1. the sequential index buffer for the mode;
2. the colour view, and the depth view if the target uses depth, each with the output overrides;
3. `createRenderPass(name, colour, empty, depth, empty)`;
4. `setPipeline`, `bindDefaultUniforms`, `setUniform("DynamicTransforms", ...)`;
5. `setVertexBuffer(0, ...)`, `setIndexBuffer`, `drawIndexed(0, 0, count, 1)`.

The layer draws many parts in one pass, one transform each, as the reference does. The transform is
`getModelViewMatrix() * matrixStack().last().pose() * translate(offset)`. The pose stack is the only one the
lambda creates. The lambda checks after its groups of draws that the stack is back at its root (`checkPoseStack`),
so the product is the camera rotation, as in the reference.

How sure: as sure as a comparison can make me. Every member the draw uses was compared by signature and by
bytecode, and the hook sits in the same lambda, one `endBatch()` later. I have no evidence about what a person would see,
because nobody has looked.

## The family: 1.21.6 and 1.21.7

What I did: scratch copies under `D:\Projects\MCwiz-data\tmp\viewer-1.21.8-family`. They hold `common/src` and
`versions/1.21.6` and `versions/1.21.7`, with build files, `gradle.properties`, and layer sources identical to this
directory (checked with `diff -r`). Each was built with:

```powershell
.\gradlew.bat assemble testClasses --no-daemon -Pminecraft_version=1.21.7 -Pfabric_api_version=0.129.0+1.21.7
.\gradlew.bat assemble testClasses --no-daemon -Pminecraft_version=1.21.6 -Pfabric_api_version=0.128.2+1.21.6
```

Both compiled unchanged. The four layer classes (`ViewerMod`, `ViewerMod$1`, `OverlayGpu`, `OverlayPayload`) have
the same SHA-256 in all three builds. That holds for javac's output in Mojang names (`build\classes`) and for the
remapped intermediary classes in the jars. The jars differ only in `META-INF/MANIFEST.MF` and in the `version` of
`fabric.mod.json`. So every name and descriptor the layer links against exists with the same intermediary name in
1.21.6, 1.21.7, and 1.21.8, and the same for their Fabric APIs. The tests were compiled there but not run: the
fixture path in `build.gradle` (`../../../data-pipeline/tests/fixtures`) does not exist beside the scratch copies.

What the range rests on besides linking:
- 1.21.7 against 1.21.8: the normalised bytecode of all these classes is identical: `LevelRenderer`,
  `RenderPipelines`, `RenderType$CompositeRenderType`, `RenderSystem`, `RenderPipeline`(`$Builder`), `RenderPass`,
  `RenderTarget`, `GpuDevice`, `GpuBuffer`, `GpuBufferSlice`, `GpuTextureView`, `CommandEncoder`, `DynamicUniforms`
  (`$Transform`), `DynamicUniformStorage`, `GlDevice`, `GlCommandEncoder`, `GlRenderPass`, `Camera`, and `KeyMapping`.
- 1.21.6 against 1.21.8: the same, except:
  - `CommandEncoder.copyToBuffer` and its `GlCommandEncoder` body are new in 1.21.7;
  - `GlDevice` gained the AMD dummy-shader workaround in 1.21.7;
  - in `RenderPipelines`, the GUI pipeline `GUI_INVERT` is new in 1.21.7, `GUI_TEXT_HIGHLIGHT` changed from the
    logic op `OR_REVERSE` to `BlendFunction.ADDITIVE`, and `CROSSHAIR` takes its blend from the new constant
    `BlendFunction.INVERT` instead of building one in place.

  None of these is on the overlay's path. `LevelRenderer`, the main-pass lambda included, is identical, so `LAST`
  fires at the same place.
- The shader files above are identical in all three.
- `fabric-rendering-v1` is 12.4.0 in both Fabric API 0.128.2+1.21.6 and 0.129.0+1.21.7, and 12.6.0 in 0.136.1+1.21.8.
  Their `WorldRendererMixin`, `WorldRenderEvents`, `WorldRenderContext`, and `WorldRenderContextImpl` sources are
  identical.

## Not verified

- Nothing ran in the game: no client was started. A person has to check `/mcwizview demo` (the sphere east of the
  player, the three bars to the south-east, hidden by terrain in front, far side visible through the near side, no
  seams) on 1.21.8, and ideally on 1.21.6 too.
- The plugin channel, the command, the key binding, and leaving a world were not exercised.
- Only the newest Fabric API of each game version was compiled against and read; older builds for 1.21.6 to 1.21.8
  were not checked. Players with an older Fabric API could in principle lack something.
- Fabulous graphics, Sodium, Iris, and shader packs were not looked at. `LAST` relies on Fabric's mixin into the
  vanilla lambda `method_62214`, and a renderer that replaces that code may move or drop the event.
- Release candidates and pre-releases are outside `>=1.21.6` and were not considered.
- `runClient` with this Loom and loader was not tried.
