# The viewer for Minecraft 26.1, 26.1.1, and 26.1.2

A port of `versions/1.21.10` (2026-11-30), made together with `versions/26.3`; read that directory's
`NOTES.md` for the unobfuscated Loom setup, this file lists what differs. One jar, built against 26.1.2,
for all three 26.1 releases. Status: it compiles and the tests of `common/` pass; **nothing has been
run in the game**. Check it with `/mcwizview demo`.

Why a layer of its own: the 26.3 sources do not compile against 26.1.2. 26.1 still renders the way
1.21.9 to 1.21.11 do (one render pass per draw, `VertexFormat.Mode`, four-argument `drawIndexed`, depth
not reversed), so its `OverlayGpu` is the reference's with the names of 26.1. `ViewerMod` and
`OverlayPayload` are the 26.3 ones; only `ViewerMod`'s `GpuBuffer` import differs.

## Build

As for 26.3 (Java 25 first on `Path`, `GRADLE_USER_HOME` on D:, `.\gradlew.bat build --no-daemon`).
Result on 2026-11-30 (`clean build --warning-mode all`): `BUILD SUCCESSFUL`, no deprecation warnings;
23 tests (`MaskCachePlanTest` 9, `MaskMesherTest` 9, `OverlayCoreTest` 5), no failures;
`build\libs\mcwiz-viewer-0.1.0+26.1.2.jar`, 64792 bytes (named after the version it is built against, as
the reference's), class files major version 69, `Fabric-Mapping-Namespace: official`.

## Versions and where they come from

| What | Version | Source |
|---|---|---|
| Minecraft | 26.1.2 | `https://meta.fabricmc.net/v2/versions/game` (stable; also 26.1 and 26.1.1) |
| Fabric Loader | 0.20.1 | `https://meta.fabricmc.net/v2/versions/loader` (newest stable); also the example branch |
| Fabric API | 0.155.3+26.1.2 | `fabric-api` `maven-metadata.xml`: newest `+26.1.2` build; also the example branch |
| Loom | 1.19-SNAPSHOT, resolved to 1.19.6 | `fabric-example-mod`, branch `26.1.2`, commit `10ea2384a5` (2026-10-24) |
| Gradle | 9.8.2 | the wrapper of the same commit |
| Java | 25 (Zulu 25.0.4) | Loom 1.19.6 runs only on 25; Fabric API for 26.1.x declares `"java": ">=25"` |

`build.gradle` is the 26.3 one, unchanged.

## The layer, against the reference's, API by API

Fabric API and the game outside rendering: as in 26.3 (`serverboundPlay`/`clientboundPlay`,
`ClientCommands`, `KeyMappingHelper`, `LevelRenderEvents.END_MAIN` with `LevelRenderContext`,
`Identifier`, `sendOverlayMessage`). 26.1 still uses GLFW: `InputConstants.UNKNOWN` is `KEYSYM` -1 and the
three-argument `KeyMapping` constructor uses `KEYSYM`, so `new KeyMapping(name,
InputConstants.UNKNOWN.getValue(), MISC)` is exactly the reference's `KEYSYM, GLFW_KEY_UNKNOWN`.

Rendering (`OverlayGpu`), everything else as in the reference:

| Reference (1.21.10) | 26.1 |
|---|---|
| `RenderPipeline.builder(RenderPipelines.DEBUG_FILLED_SNIPPET).withCull(true).withDepthWrite(false)` | The snippet is private, and 26.1's builder has no `withBlend`/`withDepthWrite` (colour-target and depth-stencil states instead; whether 1.21.11 already changed this was not looked at). Its parts, read from `RenderPipelines.<clinit>`, are repeated: `withUniform("DynamicTransforms", UNIFORM_BUFFER)` and `withUniform("Projection", UNIFORM_BUFFER)` (its `MATRICES_PROJECTION_SNIPPET`, also private); shaders `core/position_color`; `ColorTargetState(BlendFunction.TRANSLUCENT)`; `withVertexFormat(POSITION_COLOR, VertexFormat.Mode.QUADS)`; `DepthStencilState(CompareOp.LESS_THAN_OR_EQUAL, false, -0.1f, -1.0f)`. Then `withCull(true)` |
| `withDepthBias(-0.1f, -1.0f)` | 26.1 has no builder method; `DepthStencilState` carries the slope factor and constant (`-0.1f, -1.0f`, pulling fragments towards the camera on normal depth, as in the labeling mod) |
| depth test less-or-equal | the same: 26.1's `DepthStencilState.DEFAULT` is less-or-equal; depth is reversed only from 26.2 on |
| `DynamicUniforms.Transform(mv, colour, offset, texture matrix, line width)` | `DynamicUniforms.Transform(mv, colour, offset, texture matrix)` |
| `context.matrices()` | `context.poseStack()` (the pose stack the main pass made; checked for null though it is set by then) |
| camera `getPosition()`, `getLookVector()` | `context.levelState().cameraRenderState.pos`, `getMainCamera().forwardVector()` |

Unchanged from the reference: `Minecraft.getMainRenderTarget()` with the output overrides and
`useDepth`, `RenderSystem.getModelViewMatrix()`, `getSequentialBuffer(VertexFormat.Mode.QUADS)` and
`VertexFormat.IndexType`, `createRenderPass(label, colour, OptionalInt.empty(), depth, OptionalDouble.empty())`,
`setPipeline(PIPELINE)`, `setVertexBuffer(0, buffer)`, `drawIndexed(0, 0, quads * 6, 1)`.

## The render path and what it is modelled on

`END_MAIN` fires at the return of `LevelRenderer.lambda$addMainPass$0` (`fabric-rendering-v1` 23.3.1 for
26.1.2 and 23.0.4 for 26.1 and 26.1.1; their `LevelRendererMixin` injections are identical, read from the
sources jars). As in 1.21.10: no pass is open there, the view rotation is on the model-view stack
(`renderLevel` pushes the matrix it is given around the frame graph), and `CloudRenderer` draws with
`getModelViewMatrix()`. The draw is the reference's, which is modelled on the game's debug quads; the
pipeline is `DEBUG_FILLED_SNIPPET` as read from 26.1.2. `core/position_color` is unchanged;
`POSITION_COLOR` is three floats and four normalized bytes, 16 bytes.

How sure: this layer is the closest to the reference, which a person has used in the game; the
differences are renames and the pipeline written out instead of taken from the snippet. Still only
compiled.

## Which game versions the jar runs on

`"minecraft": ">=26.1 <=26.1.2"`: 26.1, 26.1.1, and 26.1.2. What the claim rests on:

- The same sources compile against 26.1 (Fabric API 0.145.1+26.1) and 26.1.1 (0.145.4+26.1.1), and the
  tests pass, in scratch builds under `D:\Projects\MCwiz-data\tmp\viewer26x\mcwiz-viewer\versions\check-*`.
- The four class files of the layer come out byte for byte the same against all three (SHA-256 compared),
  so every class, field, and method the jar refers to, with its descriptor, exists in 26.1 and 26.1.1 as in
  26.1.2: the jar built against 26.1.2 links on them.
- The bytecode of `LevelRenderer.lambda$addMainPass$0`, where the overlay is drawn, is the same in all
  three (constant-pool indices aside), and Fabric's injection points are the same.

Not covered: 26.1 snapshots and pre-releases (excluded by `>=26.1`) and 26.2 (its own layer). Fabric API
0.155.3+26.1.2 itself requires Fabric Loader `>=0.18.4`, above `common/`'s `>=0.16.0`.

## Not verified

- Nothing was run.
- Behaviour that bytecode equality of the main pass does not show, for example inside `RenderPass` or the
  shaders of 26.1 and 26.1.1; only 26.1.2's shaders were read.
- Fabric API builds other than the newest of each of the three versions.
- Errors of `core.frame` (including `Gpu.upload`) and drawing are caught by the render error guard and switch the overlay off; only the first throw is logged.
