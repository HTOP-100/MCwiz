# The viewer for Minecraft 26.2

A port of `versions/1.21.10` (2026-11-30), made together with `versions/26.3`; read that directory's
`NOTES.md` first, this file lists what differs. The build passes the 32 common tests.
The in-game check used a local Paper server with the PepeLand 9 index and OpenGL.

Why a layer of its own: the 26.3 sources do not compile against 26.2. 26.3 moved the render API to
`com.mojang.renderpearl`; in 26.2 it is still in `com.mojang.blaze3d`, with some other differences
below. `ViewerMod` and `OverlayPayload` are the 26.3 ones; only `ViewerMod`'s `GpuBuffer` import differs.

## Build

As for 26.3 (Java 25 first on `Path`, `GRADLE_USER_HOME` on D:, `.\gradlew.bat build --no-daemon`).
Result on 2026-11-30 (`clean build --warning-mode all`): `BUILD SUCCESSFUL`, no deprecation warnings;
23 tests (`MaskCachePlanTest` 9, `MaskMesherTest` 9, `OverlayCoreTest` 5), no failures;
`build\libs\mcwiz-viewer-0.1.0+26.2.jar`, 64674 bytes, class files major version 69,
`Fabric-Mapping-Namespace: official`.

## Versions and where they come from

| What | Version | Source |
|---|---|---|
| Minecraft | 26.2 | `https://meta.fabricmc.net/v2/versions/game` (stable) |
| Fabric Loader | 0.20.1 | `https://meta.fabricmc.net/v2/versions/loader` (newest stable); also the example branch |
| Fabric API | 0.161.0+26.2 | `fabric-api` `maven-metadata.xml`: newest `+26.2` build; also the example branch |
| Loom | 1.19-SNAPSHOT, resolved to 1.19.6 | `fabric-example-mod`, branch `26.2`, commit `1eb2bde4d2` (2026-10-24) |
| Gradle | 9.8.2 | the wrapper of the same commit |
| Java | 25 (Zulu 25.0.4) | Loom 1.19.6 runs only on 25 |

`build.gradle` is the 26.3 one, unchanged; see there for the unobfuscated Loom setup.

## The layer, against the reference's, API by API

Fabric API and the game outside rendering: as in 26.3 (`serverboundPlay`/`clientboundPlay`,
`ClientCommands`, `KeyMappingHelper`, `LevelRenderEvents.END_MAIN`, `Identifier`, `sendOverlayMessage`),
with one difference in what the key code means: 26.2 still uses GLFW, `InputConstants.UNKNOWN` is
`KEYSYM` -1 and the three-argument `KeyMapping` constructor uses `KEYSYM`, so
`new KeyMapping(name, InputConstants.UNKNOWN.getValue(), MISC)` is exactly the reference's
`KEYSYM, GLFW_KEY_UNKNOWN`.

Rendering (`OverlayGpu`):

| Reference (1.21.10) | 26.2 |
|---|---|
| `RenderPipeline.builder(RenderPipelines.DEBUG_FILLED_SNIPPET).withCull(true).withDepthWrite(false)` | The snippet is private and there is no `withDepthWrite`. Its parts, read from `RenderPipelines.<clinit>`, are repeated: bind group layouts `GLOBALS` and `MATRICES_PROJECTION` (`DynamicTransforms` and `Projection` in one; 26.3 splits them); shaders `core/position_color`; `ColorTargetState(BlendFunction.TRANSLUCENT)`; vertex binding 0 `POSITION_COLOR`; `PrimitiveTopology.QUADS` (`com.mojang.blaze3d`); `DepthStencilState(CompareOp.GREATER_THAN_OR_EQUAL, false)` (`CompareOp` in `com.mojang.blaze3d.platform`). Then `withCull(true)` |
| depth test less-or-equal | greater-or-equal: 26.2 already reverses depth (`DEFAULT_DEPTH_CLEAR_VALUE` 0.0) |
| `.withDepthBias(-0.1f, -1.0f)` on the pipeline builder | 26.2 uses `DepthStencilState(CompareOp.GREATER_THAN_OR_EQUAL, false, 0.01f, 1.0f)`. Both terms are positive because nearer fragments have greater depth. |
| `pass.setPipeline(PIPELINE)` | unchanged: 26.2 has no compiled-pipeline step |
| `RenderSystem.getModelViewMatrix()` times the event's pose | `RenderSystem.getModelViewMatrixCopy()` alone, as 26.2's `CloudRenderer` does; the context's pose stack is the one `submitFeatures` made, back at identity |
| `DynamicUniforms.Transform(mv, colour, offset, texture matrix, line width)` | `DynamicUniforms.Transform(mv, colour, offset, texture matrix)` |
| `getSequentialBuffer(VertexFormat.Mode.QUADS)`, `VertexFormat.IndexType` | `getSequentialBuffer(PrimitiveTopology.QUADS)`, `com.mojang.blaze3d.IndexType` |
| `Minecraft.getMainRenderTarget()` | `context.gameRenderer().mainRenderTarget()`; the output overrides and `useDepth` are as in the reference |
| `createRenderPass(label, colour, OptionalInt.empty(), depth, OptionalDouble.empty())` | `Optional.<Vector4fc>empty()` for the clear colour |
| `setVertexBuffer(0, buffer)` | `setVertexBuffer(0, buffer.slice())` |
| `drawIndexed(baseVertex, firstIndex, indexCount, instanceCount)` | `drawIndexed(indexCount, instanceCount, firstIndex, vertexOffset, firstInstance)` |
| camera `getPosition()`, `getLookVector()` | `context.levelState().cameraRenderState.pos`, `context.gameRenderer().mainCamera().forwardVector()` |

## The render path and what it is modelled on

`END_MAIN` fires at the return of `LevelRenderer.lambda$addMainPass$0` (`fabric-rendering-v1` 25.3.3,
read from its sources jar). In 26.2 that lambda is built like 1.21.10's: no main render pass is held
open (each draw opens its own), the main target holds opaque terrain, entities, and translucent terrain
and features; clouds, weather, and always-on-top gizmos are later frame passes, and with improved
transparency the translucent targets are composited after it, as in the reference. The model-view stack
holds the view rotation (`LevelRenderer.render` pushes `viewRotationMatrix` around the frame graph). The
output overrides are only set around the always-on-top features and in GUI rendering, so at `END_MAIN`
they are normally empty; the layer honours them as the game's `PreparedRenderType` does.

Modelled on 26.2's `CloudRenderer.render`, which opens its own pass on `mainRenderTarget()`'s colour and
depth with `createRenderPass(label, colour, Optional.empty(), depth, OptionalDouble.empty())`, then
`setPipeline`, `bindDefaultUniforms`, `DynamicTransforms` from `getModelViewMatrixCopy()`,
`setIndexBuffer(getSequentialBuffer(QUADS).getBuffer(6 * quads), type)`, `drawIndexed(6 * quads, 1, 0, 0, 0)`;
the pipeline on `DEBUG_FILLED_SNIPPET`. `core/position_color` is unchanged (`ProjMat * ModelViewMat`,
`vertexColor * ColorModulator`); `POSITION_COLOR` is `RGB32_FLOAT` + `RGBA8_UNORM`, 16 bytes.

`core.frame` (including `Gpu.upload`) and the draw share the error guard that switches off a failing overlay.
With constant bias alone, a roof flickered during camera turns. For the slope bias regression
check, see [Reversed depth check](../../README.md#reversed-depth-check).

## Which game versions the jar runs on

`"minecraft": "26.2"`, exactly: the only 26.2 release, compiled and tested against it. Fabric API
0.161.0+26.2 requires Fabric Loader `>=0.18.4`, above the `>=0.16.0` of `common/`.

## Not verified

- 26.2 offers an experimental Vulkan backend; nothing was tried on it.
- Other Fabric API builds for 26.2 than 0.161.0 (the oldest `+26.2` builds target 26.2 snapshots).
