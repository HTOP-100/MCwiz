<p align="center">
  <img src="assets/icon.png" alt="MCwiz" width="96" height="96">
</p>

<h1 align="center">MCwiz</h1>

<p align="center">
  Voxel-level detection of player-built structures in Minecraft worlds.<br>
  A two-stage neural detector (2D BEV U-Net + 3D Voxel U-Net) packaged as a Paper server plugin and a Fabric overlay viewer.
</p>

<p align="center">
  <img src="assets/showcase.gif" alt="MCwiz detecting player-built structures in Minecraft" width="760">
  <br>
  <em>Voxel detections on PepeLand 9 (BEV v7 + 3D Voxel U-Net v6): natural terrain, water, trees, and vanilla structures stay unmasked while player-built structures light up object by object.</em>
</p>

---

MCwiz scans Minecraft Overworld chunks and separates **player-built blocks** from **natural terrain** and **vanilla generated structures** (villages, trial chambers, ancient cities, strongholds, shipwrecks, ruined portals, monuments, etc.) — without needing the world seed or a clean reference world at runtime.

Detected blocks are stored in a SQLite index (`mcwiz.db`), grouped into 3D connected builds, queried with CoreProtect-style commands in-game, and optionally streamed as colour-coded 3D overlays to players running **MCwiz Viewer**.

## Components

| Component | Path | Purpose |
|---|---|---|
| **MCwiz Plugin** | [`mcwiz-plugin/`](mcwiz-plugin/README.md) | Paper server plugin (one jar for **1.18.2 – 26.x**, Java 17+). Runs ONNX inference on CPU, maintains the SQLite build index, answers `/mcwiz` queries, integrates optionally with CoreProtect, and streams masks over `mcwiz:overlay`. |
| **MCwiz Viewer** | [`mcwiz-viewer/`](mcwiz-viewer/README.md) | Fabric client mod for **1.20 – 26.3**. Draws player-built structures as holographic masks, segmented heuristically. |
| **Data & Training Pipeline** | `data-pipeline/` | Python package (`mcwiz-data`) + optional Rust Anvil reader (`mcwiz-anvil`) for clean-seed diff mining, dataset generation, training, evaluation, offline world indexing, and ONNX bundle export. |
| **Dev Tools** | `labeling-mod/`, `paper-plugin/` | Internal Fabric/Paper review tools used during dataset curation and model evaluation. |
| **Model Weights** | [`tripleTung/MCwiz`](https://huggingface.co/tripleTung/MCwiz) | PyTorch checkpoints (`bev_pairs_v7_ruins_hnw4`, `voxel_v6`) and exported ONNX bundle on Hugging Face. |

## Quick Start

### 1. Server (Paper 1.18.2 – 26.x)

1. Download `mcwiz-plugin-0.1.0.jar` from [Releases](https://github.com/HTOP-100/MCwiz/releases) and place it in your server's `plugins/` folder.
2. Start the server. On first boot, Paper downloads `onnxruntime` into `libraries/` and MCwiz unpacks the bundled models (`bev_pairs_v7_ruins_hnw4@0.2 + voxel_v6`) into `plugins/MCwiz/bundle/`.
3. Run `/mcwiz scan here 128` (or `/mcwiz scan world`) and query found structures with `/mcwiz near` or `/mcwiz lookup`.

See [`mcwiz-plugin/README.md`](mcwiz-plugin/README.md) for all commands, permissions, CoreProtect integration, and CPU budget tuning.

### 2. Client Overlay (Optional — Fabric + Fabric API)

Install [Fabric API](https://modrinth.com/mod/fabric-api) and the single `mcwiz-viewer-0.1.0+<version>.jar` matching your Minecraft version from [Releases](https://github.com/HTOP-100/MCwiz/releases). You need the `mcwiz.overlay` permission on the server (granted to ops by default).

| Viewer JAR | Minecraft versions | Java | Notes |
|---|---|---|---|
| `mcwiz-viewer-0.1.0+26.3.jar` | 26.3 | 25 | OpenGL verified (experimental Vulkan untested) |
| `mcwiz-viewer-0.1.0+26.2.jar` | 26.2 | 25 | OpenGL verified (experimental Vulkan untested) |
| `mcwiz-viewer-0.1.0+26.1.2.jar` | 26.1 – 26.1.2 | 25 | |
| `mcwiz-viewer-0.1.0+1.21.11.jar` | 1.21.11 | 21 | |
| `mcwiz-viewer-0.1.0+1.21.10.jar` | 1.21.9 – 1.21.10 | 21 | |
| `mcwiz-viewer-0.1.0+1.21.8.jar` | 1.21.6 – 1.21.8 | 21 | |
| `mcwiz-viewer-0.1.0+1.21.4.jar` | 1.21.4 | 21 | |
| `mcwiz-viewer-0.1.0+1.21.1.jar` | 1.21 – 1.21.1 | 21 | |
| `mcwiz-viewer-0.1.0+1.20.1.jar` | 1.20 – 1.20.1 | 17 | |

**Viewer commands & controls:**
- `/mcwizview on | off | toggle` — toggle the overlay (bindable key in Controls)
- `/mcwizview palette` — cycle the 24 object colours locally (bindable key in Controls)
- `/mcwizview radius auto` *(default)* — follows your effective chunk render distance (capped by the server) and only draws masks whose chunks are loaded
- `/mcwizview radius <blocks>` — fixed horizontal radius (`32..512`, capped by the server), allowed to extend past chunk render distance
- `/mcwizview status`, `/mcwizview clear`, `/mcwizview demo [off]`, `/mcwizview help`

## How the Detector Works

MCwiz uses a **two-stage** pipeline (a fast 2D overview pass followed by a detailed 3D pass) so large worlds can be scanned quickly on CPU without losing voxel-level accuracy:

1. **Stage 1 — 2D BEV U-Net (`bev_pairs_v7_ruins_hnw4`)**: Extracts 91 bird's-eye-view channels (surface/subsurface material & shape summaries, height gradients, vertical profiles) across six overlapping 64×64×64 height windows and proposes candidate columns likely to contain player edits.
2. **Stage 2 — 3D Voxel U-Net (`voxel_v6`)**: Runs only on tiles proposed by Stage 1 (plus tiles seeded by rare player-only blocks or neighbour spillover). It reads a `64×64×64` core with an 8-block context margin (`80³` block-kind tensor) and classifies every non-air voxel into three classes: `natural`, `generated`, or `player`.
3. **Grouping & Indexing**: Predicted player voxels are connected in 3D across tile boundaries into build objects, indexed with bounding boxes, block counts, material summaries, and compressed bitmasks in SQLite.

### Automated Dataset Construction

Rather than hand-labeling millions of voxels, training supervision was generated automatically by diffing a large played survival world (**PepeLand 9**) against clean seed-matched worlds, stripping natural world-gen noise and untouched vanilla structures, mining hard negatives from generated ruins/structures and unplayed worlds, and normalizing block vocabularies across game versions.

## Evaluation & Known Limits

Evaluated on held-out Anvil regions (never seen during training):

| Benchmark | Result |
|---|---|
| **Held-out PepeLand 9 tiles** (4,369 tiles, 727.4M voxels) | Player voxels: **94.2% precision**, **92.5% recall**, **87.5% IoU** |
| **Untouched generated structures** (586 held-out tiles across 14 structure types) | **99.7% recall** as `generated`; only **0.085%** of structure voxels misclassified as `player` |
| **Unseen world — Hermitcraft 10** (222 Overworld regions, vanilla 1.21.8) | **4,961 objects** (6.20M voxels) found in 11.2 min; **99.6%** coverage of non-natural block kinds, **99.0%** of redstone components |
| **Java ONNX ↔ PyTorch parity** (PepeLand `r.4.0`) | Features within `6e-8`, Stage-1 probs within `2e-6`, 3 of 57,167 voxels differ, identical 33 objects (~31 s/region on 4 CPU threads) |

**Known limits:**
- **Overworld only** (`Y -64..320`); Nether and End worlds are not scanned.
- **Edge-case misses**: standalone Nether portals, builds made almost exclusively in the style of untouched vanilla generated structures, and surface sculk carpets can occasionally be confused with generated/natural terrain.
- **Object grouping**: builds connected by continuous player-placed blocks (such as roads linking houses in a town) are grouped into a single object.
- **Viewer on 26.2 / 26.3**: verified with OpenGL; Minecraft's experimental Vulkan renderer has not been tested.

## Building from Source

- **Server plugin**: see [`mcwiz-plugin/README.md`](mcwiz-plugin/README.md).
- **Client viewer**: see [`mcwiz-viewer/README.md`](mcwiz-viewer/README.md).
- **Python pipeline**: install `data-pipeline/` in a Python virtualenv (`pip install -e data-pipeline`); optionally build the Rust Anvil reader in `data-pipeline/rust/mcwiz-anvil` with `maturin develop --release`.

## License

Released under the [MIT License](LICENSE).
