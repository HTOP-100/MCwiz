# The viewer for Minecraft 1.21.11

A port of `versions/1.21.10` (2026-11-30). The layer has the same three classes and the same contract
(README, "What a version layer does"). Status: it compiles and the tests of `common/` pass; **nothing
has been run in the game**, so the look of the overlay is not verified.

Depth: the overlay pipeline uses normal depth with `withDepthBias(-0.1f, -1.0f)` (as in the labeling mod's
proposal renderer) instead of a mesh offset, so coplanar faces do not gap. `core.frame` and its uploads are
inside the render error guard.

## Build

```powershell
$env:GRADLE_USER_HOME = 'D:\Projects\MCwiz-data\gradle-home'
$env:JAVA_HOME = 'C:\Program Files\Zulu\zulu-21'
$env:Path = "$env:JAVA_HOME\bin;" + $env:Path
.\gradlew.bat build --no-daemon
```

The `Path` line matters: `gradlew` and `gradlew.bat` (copied unchanged from the reference) start
`java` from `PATH` and ignore `JAVA_HOME`. With Java 25 first on `PATH` and `JAVA_HOME` at 21,
`gradlew --version` reports "Launcher JVM: 25.0.4". Gradle 9.5.1 starts on 25 too, so a build would
probably still work (it compiles with `release = 21`), but that was not tried.

Result on 2026-11-30: `BUILD SUCCESSFUL`; 23 tests (`MaskCachePlanTest` 9, `MaskMesherTest` 9,
`OverlayCoreTest` 5), no failures; `build\libs\mcwiz-viewer-0.1.0+1.21.11.jar`, 64658 bytes, class
files major version 65, remapped to intermediary (`Fabric-Mapping-Namespace: intermediary`).
`--warning-mode all` shows no Gradle deprecation.

## Versions and where they come from

| What | Version | Source |
|---|---|---|
| Minecraft | 1.21.11 | `https://meta.fabricmc.net/v2/versions/game` (stable) |
| Fabric Loader | 0.19.3 | `fabric-example-mod`, branch `1.21.11`, commit `8cd77ea6f8` (2026-08-15) |
| Fabric API | 0.141.6+1.21.11 | `fabric-api` `maven-metadata.xml`: the newest `+1.21.11` build; also the example branch's value since `8cd77ea6f8` |
| Loom | 1.17-SNAPSHOT (resolved to 1.17.21) | example branch, commits `a0d8d7abc0` (2026-06-27) and `8cd77ea6f8` |
| Gradle | 9.5.1 | the wrapper of the same commits |
| Java | 21 (Zulu 21.0.8) | runs Gradle and is the `release` the code is compiled for |

Why not what the example branch says today. The branch is regenerated from fabricmc.net's template
every few weeks, so it does not show what was used when 1.21.11 came out; its current commit
(`8272aadc86`, 2026-10-24) says Loom 1.19-SNAPSHOT, Gradle 9.8.2, loader 0.20.1. Loom's Gradle module
metadata (`fabric-loom-<v>.module` on maven.fabricmc.net) says what each Loom needs:

| Loom | Gradle API | JVM that runs Gradle |
|---|---|---|
| 1.11 to 1.13 | 8.14 | 21 |
| 1.14, 1.15 | 9.2.0 | 21 |
| 1.16 | 9.4.0 | 21 |
| 1.17 | 9.5.0 | 21 |
| 1.18 | 9.7.0 | **25** |
| 1.19 | 9.8.0 | **25** |

1.18 and 1.19 would mean running Gradle on Java 25, against the README's "21 for 1.20.5 to 1.21.11",
so 1.17 is the newest Loom that keeps Java 21, and the example branch did ship it for 1.21.11 with
Gradle 9.5.1 and loader 0.19.3. The loader is the one of that commit rather than the newest stable
(0.20.1, paired in the template only with Loom 1.19). It only provides the loader API at compile time;
the jar asks for `fabricloader >=0.16.0` (from `common/`), and Fabric API 0.141.6 itself requires
`>=0.17.3`, so that is the real lower bound for players.

The Gradle version had to change: the reference's Loom 1.11 runs on Gradle 8.14, every Loom from 1.14
on needs Gradle 9. Only `distributionUrl` in `gradle-wrapper.properties` differs from the reference;
`gradlew`, `gradlew.bat`, and `gradle-wrapper.jar` are copies.

## Differences from the reference, file by file

`build.gradle`: the plugin id is `net.fabricmc.fabric-loom-remap`, as in the example branch for
1.21.11. It is the same artifact as `fabric-loom` (`LoomRemapGradlePlugin` only applies `fabric-loom`).
Everything else is the reference's: `common/` as source directories (main, test, resources), the same
`processResources` expansion, the same test setup, `release` from `java_version`.

`settings.gradle`: the root project name only.

`gradle.properties`: the versions above; `minecraft_dependency=1.21.11` (an exact version in
`fabric.mod.json`); `org.gradle.jvmargs=-Xmx1536m` instead of `-Xmx2G` (enough for this build).

`OverlayPayload`:
- `net.minecraft.resources.ResourceLocation` is called `Identifier` in 1.21.11's Mojang names, with the
  same `fromNamespaceAndPath`. Same intermediary class (`class_2960`).

`OverlayGpu`:
- `Identifier` for the pipeline's location, as above.
- `Camera.getPosition()` is gone; `Camera.position()` returns the same field `position`
  (in 1.21.10 `position()` already existed and delegated to `getPosition()`).
- `Camera.getLookVector()` (a `Vector3f`) is `Camera.forwardVector()` (a `Vector3fc`), the same field
  `forwards` and the same intermediary method (`method_19335`). `Camera.setRotation`, which fills
  `forwards`, is the same bytecode in both versions.
- `DynamicUniforms.Transform` has four components instead of five: the line width is gone, and the
  `DynamicTransforms` block in `shaders/include/dynamictransforms.glsl` lost `float LineWidth`. The
  overlay passed 0 there, so nothing is lost.

`ViewerMod`: no code change, only the class comment. Every Fabric API call it makes has the same
signature (`KeyBindingHelper`, `ClientPlayNetworking`, `ClientPlayConnectionEvents`,
`PayloadTypeRegistry`, `ClientCommandManager`, `ClientCommandRegistrationCallback`,
`FabricClientCommandSource`, `ClientTickEvents`, `WorldRenderEvents`); the sources of those classes in
the two Fabric API versions differ only in imports (`org.jspecify` instead of `org.jetbrains`
annotations) and `Identifier` in signatures the layer does not call. `KeyMapping(String,
InputConstants.Type, int, KeyMapping.Category)` and `KeyMapping.Category.MISC` still exist (1.21.11
added a constructor with a sort order).

A check of the whole: the constant pools of the two shipped jars, compared by intermediary name and
descriptor, differ in exactly three references, the ones above (the `Transform` constructor, the camera
position getter, `forwardVector` returning `Vector3fc`). Every other reference to the game, to blaze3d,
and to Fabric API is identical.

## The render path

The rendering classes did change between 1.21.10 and 1.21.11, but not in anything the layer uses
besides the `Transform` record. Checked with `javap -p` on the mapped jars of both versions
(1.21.10 from `C:\Users\admin\.gradle\caches\fabric-loom\minecraftMaven\...\minecraft-merged-1.21.10-...jar`,
1.21.11 from the same path under `D:\Projects\MCwiz-data\gradle-home`), with `javap -c` where behaviour
mattered:

- Changed but not used by the layer: `RenderPass.bindSampler` became `bindTexture(name, view, GpuSampler)`;
  buffer sizes and offsets became `long` (`GpuBuffer`, `GpuBufferSlice`,
  `GpuDevice.createBuffer(Supplier, int, long)`); `RenderTarget` lost its filter mode; `VertexFormat.Mode`
  lost `LINE_STRIP` and gained `POINTS`; `RenderSystem` lost the shader texture, texture matrix, and line
  width state; `RenderType` moved to `net.minecraft.client.renderer.rendertype` and its state shards
  became `RenderSetup`.
- Unchanged and used: `GpuDevice.createBuffer(Supplier, int, ByteBuffer)`, `GpuBuffer.USAGE_VERTEX` (32 in
  both), `createCommandEncoder`, `CommandEncoder.createRenderPass(Supplier, GpuTextureView, OptionalInt,
  GpuTextureView, OptionalDouble)`, `RenderPass.setPipeline`, `setUniform(String, GpuBufferSlice)`,
  `setVertexBuffer`, `setIndexBuffer`, `drawIndexed(int, int, int, int)`,
  `RenderSystem.getSequentialBuffer` and `AutoStorageIndexBuffer` (identical), `getModelViewMatrix`,
  `getDynamicUniforms().writeTransforms`, `bindDefaultUniforms` (binds `Projection`, `Fog`, `Globals`,
  `Lighting` in both), `outputColorTextureOverride`, `outputDepthTextureOverride`, `RenderTarget.useDepth`,
  `getColorTextureView`, `getDepthTextureView`, `Minecraft.getMainRenderTarget`.
- The pipeline. `RenderPipelines.DEBUG_FILLED_SNIPPET` is in both versions `MATRICES_PROJECTION_SNIPPET`
  (uniform buffers `DynamicTransforms` and `Projection`), shaders `core/position_color`,
  `BlendFunction.TRANSLUCENT`, `POSITION_COLOR`, `QUADS`; 1.21.11 adds `withDepthWrite(false)` to the
  snippet, which the layer sets anyway. The defaults of `RenderPipeline.Builder.build()` are the same
  (depth test `LEQUAL_DEPTH_TEST`, cull on, polygon mode fill). The shader files `position_color.vsh`,
  `position_color.fsh`, and `projection.glsl` are identical; `dynamictransforms.glsl` differs only by the
  removed `LineWidth`. A pipeline nobody registered is still compiled on first use
  (`GlDevice.getOrCompilePipeline`, called from the render pass), as the reference relies on.
- The hook. `fabric-rendering-v1` 16.2.0 (1.21.10) and 16.2.10 (1.21.11): `WorldRenderEvents`,
  `WorldRenderContext`, and `AbstractWorldRenderContext` are the same apart from annotations, and
  `END_MAIN` is fired from the same place in its `LevelRendererMixin`: at the last
  `MultiBufferSource.BufferSource.endBatch()` of the main-pass lambda of `LevelRenderer.addMainPass`
  (`method_62214`), after translucent terrain and the block outline. The tail of that lambda is the same
  in both versions' bytecode, it creates exactly one `PoseStack` (the one `context.matrices()` returns),
  and `LevelRenderer.renderLevel` pushes the view matrix onto `RenderSystem`'s model-view stack before
  `addMainPass` and pops it after `FrameGraphBuilder.execute` in both, so
  `getModelViewMatrix() * context.matrices().last().pose()` is the camera's rotation as before.
- Modelled on: the game's own `net.minecraft.client.renderer.rendertype.RenderType#draw(MeshData)` in
  1.21.11 (read with `javap -c`). Its blaze3d calls are the layer's: `writeTransform(getModelViewMatrix(),
  colour, offset, texture matrix)` with four arguments, the sequential index buffer for the mode, the
  colour view and (if the target uses depth) the depth view with the output overrides,
  `createRenderPass(name, colour, empty, depth, empty)`, `setPipeline`, `bindDefaultUniforms`,
  `setUniform("DynamicTransforms", ...)`, `setVertexBuffer(0, ...)`, `setIndexBuffer`,
  `drawIndexed(0, 0, count, 1)`. Compared call by call with 1.21.10's
  `RenderType.CompositeRenderType#draw`, the differences are only in `RenderType`'s own state handling
  (texture bindings with samplers, the layering transform on the model-view stack, no line width).
  The layer draws many parts in one pass, one transform each, as the reference does.

How sure: fairly sure the overlay draws as it does on 1.21.10, because every call and every piece of
state it depends on was compared and found equal or changed only by name. Not sure about anything a
person would see on screen, which nobody has looked at.

## Not verified

- Nothing ran in the game: no client was started. `/mcwizview demo` (the sphere east of the player, the
  three bars to the south-east, hidden by terrain in front, far side visible through the near side, no
  seams) has to be checked by a person.
- The plugin channel, the command, the key binding, and leaving a world were not exercised either.
- Fabulous graphics, Sodium, and shader packs on 1.21.11 were not looked at.
- `runClient` with this Loom and loader was not tried.
- A build with Gradle running on Java 25 was not tried (see Build).
- On the first configure Loom printed "Cannot remap modifiers because it does not exist in any of the
  targets [] or their parents." It comes from Loom's `SourceRemapperService`, i.e. from remapping the
  sources jars of the dependencies for an IDE, did not appear again, and does not touch the jar. Not
  traced further.
