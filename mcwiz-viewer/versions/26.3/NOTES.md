# The viewer for Minecraft 26.3

A port of `versions/1.21.10` (2026-11-30). The layer has the same three classes and the same contract
(README, "What a version layer does"). The build passes the 32 common tests.
The in-game check used a local Paper server with the PepeLand 9 index and OpenGL.

26.2 and 26.1 need layers of their own (`versions/26.2`, `versions/26.1`); see the end of this file.

## Build

```powershell
$env:GRADLE_USER_HOME = 'D:\Projects\MCwiz-data\gradle-home'
$env:JAVA_HOME = 'C:\Program Files\Zulu\zulu-25'
$env:Path = "$env:JAVA_HOME\bin;" + $env:Path
.\gradlew.bat build --no-daemon
```

The `Path` line matters: `gradlew` and `gradlew.bat`, copied unchanged from the reference, start `java`
from `PATH` and ignore `JAVA_HOME`. Loom 1.19 runs only on Java 25.

Result on 2026-11-30 (`clean build --warning-mode all`): `BUILD SUCCESSFUL`, no Gradle deprecation
warnings; 23 tests (`MaskCachePlanTest` 9, `MaskMesherTest` 9, `OverlayCoreTest` 5), no failures;
`build\libs\mcwiz-viewer-0.1.0+26.3.jar`, 64762 bytes, class files major version 69, manifest
`Fabric-Mapping-Namespace: official` (nothing is remapped from 26.1 on).

## Versions and where they come from

| What | Version | Source |
|---|---|---|
| Minecraft | 26.3 | `https://meta.fabricmc.net/v2/versions/game` (stable; 26.4 is at pre-release 2) |
| Fabric Loader | 0.20.1 | `https://meta.fabricmc.net/v2/versions/loader` (newest stable); also the example branch |
| Fabric API | 0.167.0+26.3 | `fabric-api` `maven-metadata.xml`: newest `+26.3` build; also the example branch |
| Loom | 1.19-SNAPSHOT, resolved to 1.19.6 | `fabric-example-mod`, branch `26.3`, commit `bcd474b5cd` (2026-11-28) |
| Gradle | 9.8.2 | the wrapper of the same commit |
| Java | 25 (Zulu 25.0.4) | Loom 1.19.6's Gradle module metadata: `org.gradle.jvm.version` 25, plugin API 9.8.0 |

The setup for unobfuscated versions is Fabric's blog post "Fabric for Minecraft 26.1"
(fabricmc.net, 2026-03-14) and the example branch: plugin `net.fabricmc.fabric-loom` (the old
`fabric-loom` id remaps and is for 1.21.11 and older), no `mappings` line, `implementation` instead of
`modImplementation`, and `jar` makes the release jar (there is no `remapJar`). The blog posts for 26.2 and
26.3 name older Loom and Gradle versions (1.17 and 9.5.1 or 9.6.0) "at the time of writing"; the example
branch is newer and is what was used.

## The build, against the reference's

`build.gradle` keeps the reference's shape: `common/` compiled in as source directories with its tests
and resources, the same `processResources` expansion, the same test setup, `release` from
`java_version`. Changed: the plugin id, the `mappings` line removed, `modImplementation` to
`implementation`. `settings.gradle` also lists `mavenCentral()` for plugins, as the example does.
`gradle.properties`: `org.gradle.jvmargs=-Xmx1536m` instead of 2G.

## The layer, against the reference's, API by API

Fabric API (the same names exist in 26.1.2 and 26.2):

| Reference (1.21.10) | 26.3 |
|---|---|
| `PayloadTypeRegistry.playC2S()` / `playS2C()` | `serverboundPlay()` / `clientboundPlay()` |
| `ClientCommandManager.literal` / `argument` | `ClientCommands.literal` / `argument` |
| `KeyBindingHelper.registerKeyBinding` (`fabric-key-binding-api-v1`) | `KeyMappingHelper.registerKeyMapping` (`fabric-key-mapping-api-v1`) |
| `WorldRenderEvents.END_MAIN` (`rendering.v1.world`), `WorldRenderContext` | `LevelRenderEvents.END_MAIN` (`rendering.v1.level`), `LevelRenderContext` |

Unchanged: `ClientTickEvents.END_CLIENT_TICK`, `ClientPlayNetworking` (`registerGlobalReceiver`,
`canSend`, `send`), `ClientPlayConnectionEvents.DISCONNECT`, `ClientCommandRegistrationCallback.EVENT`,
`FabricClientCommandSource.sendFeedback`.

The game, outside rendering:

| Reference | 26.3 |
|---|---|
| `ResourceLocation.fromNamespaceAndPath` | `Identifier.fromNamespaceAndPath` |
| `new KeyMapping(name, InputConstants.Type.KEYSYM, GLFW.GLFW_KEY_UNKNOWN, Category.MISC)` | `new KeyMapping(name, InputConstants.UNKNOWN.getValue(), Category.MISC)`, as the game declares its own unbound `key.spectatorOutlines`. 26.3 replaced GLFW with SDL: there is no GLFW class, `InputConstants.Type` is `KEYBOARD`/`MOUSE`, and the unknown key is keyboard 0, no longer -1 |
| `player.displayClientMessage(text, true)` | `player.sendOverlayMessage(text)` (goes to `ChatListener.handleOverlay`, the action bar) |

Rendering (`OverlayGpu`). The render API moved from `com.mojang.blaze3d.{buffers,systems,pipeline,textures}`
to `com.mojang.renderpearl.api.{buffers,commands,device,pipeline,textures}`; `RenderSystem`,
`RenderTarget`, `DefaultVertexFormat` stay in `com.mojang.blaze3d`.

| Reference | 26.3 |
|---|---|
| `RenderPipeline.builder(RenderPipelines.DEBUG_FILLED_SNIPPET).withCull(true).withDepthWrite(false)` | The snippet is private and there is no `withDepthWrite`. Its parts, read from `RenderPipelines.<clinit>`, are repeated: bind group layouts `GLOBALS`, `PROJECTION`, `DYNAMIC_TRANSFORMS`; shaders `core/position_color`; `ColorTargetState(BlendFunction.TRANSLUCENT)`; vertex binding 0 `POSITION_COLOR`; `PrimitiveTopology.QUADS`; `DepthStencilState(CompareOp.GREATER_THAN_OR_EQUAL, false, 0.01f, 1.0f)` (positive slope and constant bias for reversed depth). Then `withCull(true)` |
| depth test less-or-equal (implicit) | greater-or-equal: depth is reversed from 26.2 on (`RenderSystem.DEFAULT_DEPTH_CLEAR_VALUE` 0.0, `DepthStencilState.DEFAULT` is greater-or-equal with writing) |
| `pass.setPipeline(PIPELINE)` | `pass.setPipeline(RenderSystem.getCompiledPipeline(PIPELINE))`. `PipelineCache.get` compiles a pipeline it does not hold yet (blocking, once) with the shader source of the loaded resources, and keeps it until the next resource reload |
| `RenderSystem.getModelViewMatrix()` times the event's pose | `RenderSystem.getModelViewMatrixCopy()` alone, as `CloudRenderer` does. The context's `poseStack()` is `@Nullable` from 26.2 on and is the one `submitFeatures` made, back at identity |
| `DynamicUniforms.Transform(mv, colour, offset, texture matrix, line width)` | `DynamicGpuData.Transform(mv, colour, offset, texture matrix)` (`RenderSystem.getDynamicUniforms()` returns `DynamicGpuData`; it grows when a frame needs more) |
| `getSequentialBuffer(VertexFormat.Mode.QUADS)`, `VertexFormat.IndexType` | `getSequentialBuffer(PrimitiveTopology.QUADS)`, `IndexType`; `getBuffer(int)` still requests the count and ensures the storage |
| `Minecraft.getMainRenderTarget()` with `RenderSystem.outputColorTextureOverride` / `outputDepthTextureOverride` | `context.gameRenderer().mainRenderTarget()`; the overrides no longer exist in 26.3. `useDepth` became `hasDepth()` |
| `createRenderPass(label, colour, OptionalInt.empty(), depth, OptionalDouble.empty())` | `createRenderPass(label, colour, Optional.<Vector4fc>empty(), depth, OptionalDouble.empty())` |
| `setVertexBuffer(0, buffer)` | `setVertexBuffer(0, buffer.slice())` |
| `drawIndexed(baseVertex, firstIndex, indexCount, instanceCount)` | `drawIndexed(indexCount, instanceCount, firstIndex, vertexOffset, firstInstance)`: `drawIndexed(quads * 6, 1, 0, 0, 0)` |
| camera `getPosition()`, `getLookVector()` | position from the render state, `context.levelState().cameraRenderState.pos` (what the frame was drawn from; `Camera.extractRenderState` copies `Camera.position()` there), look from `context.gameRenderer().mainCamera().forwardVector()` |

Unchanged: `RenderSystem.getDevice().createBuffer(label, GpuBuffer.USAGE_VERTEX, bytes)` and `close()`,
`RenderSystem.bindDefaultUniforms`, `setIndexBuffer`, the `DynamicTransforms` uniform per draw, the
transforms written before the pass opens, the error handling (log once, stop until `/mcwizview clear` or reconnect).

## The render path and what it is modelled on

Where: `LevelRenderEvents.END_MAIN`. Fabric fires it at the return of `LevelRenderer.lambda$addMainPass$0`
(`LevelRendererMixin` in `fabric-rendering-v1` 27.3.2, read from its sources jar). In 26.3 that lambda
opens and closes the main render pass (solid terrain and features, and with improved transparency off the
translucent ones, clouds, and weather), then runs the order-independent transparency, which composites
into the main target, then the entity outline, see-through features, and always-on-top gizmos, each in a
pass that is closed again. So at `END_MAIN` no pass is open (`FrontendCommandEncoder.createRenderPass`
would throw otherwise), the main target holds the finished world in colour and its depth, and the
model-view stack still holds the camera's view rotation (`LevelRenderer.render` pushes
`CameraRenderState.viewRotationMatrix` before running the frame graph and pops it after). The projection
bound by `bindDefaultUniforms` is the level's, set by `GameRenderer` before `LevelRenderer.render`;
nothing in `LevelRenderer` changes it.

Modelled on, in the game jar (read with `javap`):

- the pipeline on `RenderPipelines.DEBUG_FILLED_SNIPPET`, as the reference was; `DEBUG_QUADS` is that
  snippet with a location and `withCull(false)`;
- the draw on `CloudRenderer.render(RenderPass, RenderPipeline)`: `getModelViewMatrixCopy()` into a
  `DynamicTransforms` slice, `getSequentialBuffer(QUADS)`, `setPipeline(getCompiledPipeline(...))`,
  `setIndexBuffer`, `setVertexBuffer`, `drawIndexed(6 * quads, 1, 0, 0, 0)`;
- opening the pass on `LevelRenderer`'s own main pass: `getDevice().createCommandEncoder()` (the device's
  one shared encoder, `FrontendGpuDevice.encoder`; the game never calls `submit` after its passes either)
  `.createRenderPass(label, main colour view, Optional.empty(), main depth view, OptionalDouble.empty())`,
  then `bindDefaultUniforms`.

Checked against the game besides compiling: `core/position_color.vsh` computes
`ProjMat * ModelViewMat * Position` and the fragment shader `vertexColor * ColorModulator` without OIT
defines; `POSITION_COLOR` is `RGB32_FLOAT` + `RGBA8_UNORM`, 16 bytes, the core's layout; the main target
is `RGBA8_UNORM` with `D32_FLOAT` depth and `ColorTargetState(BlendFunction)` defaults to `RGBA8_UNORM`;
`FrontendRenderPass` checks that the pipeline has as many colour targets as the pass has attachments
(one), that index and vertex buffers are set, and that `firstInstance` is 0 where unsupported, which the
draw satisfies; the sky's static vertex buffers are created with `USAGE_VERTEX` and data, as here.

`core.frame` (including `Gpu.upload`) and the draw share the error guard that switches off a failing overlay.
For the slope bias regression check, see [Reversed depth check](../../README.md#reversed-depth-check).
The check does not measure first-frame pipeline compilation time.

## Which game versions the jar runs on

`fabric.mod.json` says `"minecraft": "26.3"` (exactly; a predicate without operator is `=` in Fabric
Loader 0.20.1's `VersionPredicateParser`). That rests on compiling and testing against 26.3 and on
the reading above. 26.4 is not covered: it is not released, and its snapshots were not looked at. A later
26.3.x hotfix would need a check; the example mod's `~26.3` would admit it unchecked.

Fabric Loader: `common/`'s `fabric.mod.json` asks for `>=0.16.0`, but Fabric API 0.167.0+26.3 itself
requires `>=0.19.3`, so that is the limit in practice.

## 26.2 and 26.1.2

The same sources do not compile against either (scratch copies in `D:\Projects\MCwiz-data\tmp\viewer26x`):
the `com.mojang.renderpearl` packages exist only in 26.3. `ViewerMod` and `OverlayPayload` compile
everywhere apart from the `GpuBuffer` import; all differences are in rendering. So there are two more
layers, each building on its own: `versions/26.2` (jar for 26.2) and `versions/26.1` (one jar for 26.1,
26.1.1, and 26.1.2). Their `NOTES.md` list what differs.

## Not verified

- The experimental Vulkan backend was not tested.
- Other Fabric API builds for 26.3 than 0.167.0. `"fabric-api": "*"` in `common/` lets the jar load with
  older ones, whose API was not compared.
- Mods that replace the renderer (Sodium, Iris) were not looked at; Fabric says such renderers call the
  event invokers themselves.
