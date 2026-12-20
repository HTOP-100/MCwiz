"""Everything the plugin needs to run the detector itself, as one directory: the bundle.

    bundle.json         which models, with which settings; the name the index knows the bundle by
    bev.onnx            first stage: features (N, 91, 64, 64) -> probability per column (N, 64, 64)
    voxel.onnx          second stage: kinds (1, 80, 80, 80), world_y (1,) -> 1 where the block of the
                        64^3 core is a player's (1, 64, 64, 64)
    block_tables.json   per block: how the palette names it, what the first stage counts it as,
                        which kind the second stage reads it as
    parity/             tiles of a real region with what this side computes for them, for the
                        plugin's tests

The plugin repeats none of the rules about block names. `block_tables.json` is the result of
running them here over every block of the game's block report, so a rule changed on this side
reaches the plugin by exporting again. The plugin does repeat the arithmetic (the features of a
column, the tiling, the grouping); the `parity` files are what holds the two together.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from mcwiz_data.convert.palette import IGNORED_PROPERTIES, MATERIAL_GROUPS, BlockPalette
from mcwiz_data.detection.bev_features import (
    AIR_BLOCKS,
    FRACTION_GROUPS,
    KIND_MATERIALS,
    KIND_SHAPES,
    BEVFeatureExtractor,
    _matches_group,
    block_material_and_shape,
    feature_config_for,
    feature_version_of,
    kind_plane_count,
)
from mcwiz_data.detection.bev_proposals import load_target_world_model
from mcwiz_data.detection.bev_scanner import assemble_tile, load_region_sections
from mcwiz_data.detection.kind_vocabulary import AIR_INDEX, OTHER_INDEX
from mcwiz_data.detection.train_voxel import load_voxel_model
from mcwiz_data.detection.voxel_model import CLASS_PLAYER, core_view
from mcwiz_data.detection.voxel_proposals import RARE_SEED_KINDS, _LazyRegionKinds
from mcwiz_data.detection.voxel_tiles import (
    CORE_SIZE,
    WINDOW_HEIGHT,
    WINDOWS,
    Y_MAX,
    Y_MIN,
    kind_lookup,
    outside_kind_index,
    vocabulary_kind,
)
from mcwiz_data.io.anvil import default_states, overworld_region_dir
from mcwiz_data.io.unified import BlockState


BUNDLE_FORMAT = "mcwiz_bundle_v1"
TABLES_FORMAT = "mcwiz_block_tables_v1"
# Block ids the game no longer has; worlds of older versions hold them.
LEGACY_BLOCKS = ("grass", "chain")
OPSET = 18


class BevServing(nn.Module):
    """The first stage as the plugin calls it: probabilities, not logits."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(features)).squeeze(1)


class VoxelServing(nn.Module):
    """The second stage as the plugin calls it: the verdict on the core, one byte per block."""

    def __init__(self, model: nn.Module, margin: int):
        super().__init__()
        self.model = model
        self.margin = margin

    def forward(self, kinds: torch.Tensor, world_y: torch.Tensor) -> torch.Tensor:
        logits = self.model(kinds, world_y)
        return (core_view(logits, self.margin).argmax(dim=1) == CLASS_PLAYER).to(torch.uint8)


def bundle_name(bev_model_dir: Path, voxel_model_dir: Path, threshold: float) -> str:
    """The name of a bundle in the index; `index.build` names its bundle the same way."""
    return f"{Path(bev_model_dir).name}@{threshold:g}+{Path(voxel_model_dir).name}"


def block_tables(report: dict, vocab: list[str], aliases: dict[str, str], feature_version: int) -> dict:
    """What the plugin must know about each block, from the rules of this side.

    Per block id (without namespace):
      g  the name the palette gives the block (`oak_planks` is `wood_planks`), when it differs
      a  true for air
      b  [groups, material plane, shape plane]: the bits of `FRACTION_GROUPS` the block belongs to,
         and the planes of the first stage's counts it adds to (shape -1 for none)
      k  the kind index of the second stage: a number, or, where it depends on the block's state,
         {"props": [names], "values": {"v1,v2": index}, "default": index}
    """
    palette = BlockPalette()
    kind_index = {kind: i for i, kind in enumerate(vocab)}
    material_plane = {material: i for i, material in enumerate(KIND_MATERIALS)}
    shape_plane = {shape: len(KIND_MATERIALS) + 1 + i for i, shape in enumerate(KIND_SHAPES)}
    other_plane = len(KIND_MATERIALS)

    def kind_of(key: str) -> int:
        kind = vocabulary_kind(key)
        return kind_index.get(aliases.get(kind, kind), OTHER_INDEX)

    def entry(block_id: str, states: Iterable[dict]) -> dict:
        base = block_id.removeprefix("minecraft:")
        grouped = MATERIAL_GROUPS.get(base, base)
        out: dict = {}
        if grouped != base:
            out["g"] = grouped
        if grouped in AIR_BLOCKS:
            out["a"] = True
            out["b"] = [0, -1, -1]
            out["k"] = AIR_INDEX
            return out
        groups = sum(1 << i for i, group in enumerate(FRACTION_GROUPS) if _matches_group(grouped, group, feature_version))
        material, shape = block_material_and_shape(grouped)
        out["b"] = [groups, material_plane.get(material, other_plane), shape_plane[shape] if shape else -1]

        # The kind of every state, and the properties it depends on.
        by_state: dict[tuple, int] = {}
        names: list[str] = []
        for state in states:
            properties = {k: str(v) for k, v in (state.get("properties") or {}).items() if k not in IGNORED_PROPERTIES}
            names = sorted(properties)
            key = palette._normalize(BlockState(block_id, properties))
            by_state[tuple(properties[name] for name in names)] = kind_of(key)
        kinds = set(by_state.values())
        default_state = next((s for s in states if s.get("default")), None)
        default_properties = {k: str(v) for k, v in ((default_state or {}).get("properties") or {}).items()}
        default_kind = by_state.get(tuple(default_properties.get(name, "") for name in names), next(iter(kinds)))
        if len(kinds) == 1:
            out["k"] = default_kind
            return out
        matters = []
        for position, name in enumerate(names):
            seen: dict[tuple, set] = {}
            for values, kind in by_state.items():
                seen.setdefault(values[:position] + values[position + 1:], set()).add(kind)
            if any(len(found) > 1 for found in seen.values()):
                matters.append(position)
        table: dict[str, int] = {}
        for values, kind in by_state.items():
            reduced = ",".join(values[position] for position in matters)
            if table.setdefault(reduced, kind) != kind:
                raise ValueError(f"the kind of {block_id} is not a function of {[names[p] for p in matters]}")
        out["k"] = {"props": [names[p] for p in matters], "values": table, "default": default_kind}
        return out

    blocks = {}
    for block_id, block in sorted(report.items()):
        blocks[block_id.removeprefix("minecraft:")] = entry(block_id, block["states"])
    for name in LEGACY_BLOCKS:
        if name not in blocks:
            blocks[name] = entry("minecraft:" + name, [{"default": True}])
    return {
        "format": TABLES_FORMAT,
        "ignored_properties": sorted(IGNORED_PROPERTIES),
        "groups": list(FRACTION_GROUPS),
        "planes": kind_plane_count(),
        "other_plane": other_plane,
        "default_states": {k.removeprefix("minecraft:"): v for k, v in sorted(default_states().items())},
        "blocks": blocks,
    }


def _export_onnx(bev_model: nn.Module, voxel_model: nn.Module, channels: int, margin: int, out_dir: Path) -> None:
    side = CORE_SIZE + 2 * margin
    features = torch.zeros((1, channels, CORE_SIZE, CORE_SIZE), dtype=torch.float32)
    torch.onnx.export(
        BevServing(bev_model).eval(), (features,), str(out_dir / "bev.onnx"),
        input_names=["features"], output_names=["probability"],
        dynamic_axes={"features": {0: "batch"}, "probability": {0: "batch"}}, opset_version=OPSET, dynamo=False,
    )
    kinds = torch.zeros((1, side, side, side), dtype=torch.int64)
    torch.onnx.export(
        VoxelServing(voxel_model, margin).eval(), (kinds, torch.zeros((1,), dtype=torch.float32)),
        str(out_dir / "voxel.onnx"), input_names=["kinds", "world_y"], output_names=["player"],
        opset_version=OPSET, dynamo=False,
    )


def _write_parity(
    out_dir: Path,
    world_dir: Path,
    region_name: str,
    palette_path: Path,
    bev_model: nn.Module,
    bev_config: dict,
    voxel_model: nn.Module,
    voxel_config: dict,
    tiles: int,
) -> dict:
    """Tiles of one region with what this side computes for them, and what ONNX Runtime makes of the two models.

    The first-stage tiles are those with the most blocks that are neither stone nor air, the
    second-stage tiles those of the same places: busy tiles exercise every channel.
    """
    import onnxruntime as ort

    parity_dir = out_dir / "parity"
    if parity_dir.exists():
        shutil.rmtree(parity_dir)
    parity_dir.mkdir(parents=True)
    parts = region_name.split(".")
    region = (int(parts[1]), int(parts[2]))
    region_dir = overworld_region_dir(world_dir)
    palette = BlockPalette.load(palette_path)
    air_id = palette.get_or_add(BlockState("minecraft:air"))
    chunks = load_region_sections(region_dir / f"{region_name}.mca", palette)
    extractor = BEVFeatureExtractor.from_palette(palette, config=feature_config_for(bev_config))
    vocab = list(voxel_config["vocab"])
    aliases = dict(voxel_config.get("kind_aliases") or {})
    margin = int(voxel_config["margin"])
    kind_of = kind_lookup(palette, vocab, aliases)
    lazy = _LazyRegionKinds(chunks, kind_of, air_id, region_dir=region_dir, region=region, palette=palette,
                            vocab=vocab, aliases=aliases)

    # Rank the tiles by how many different blocks they hold.
    candidates = []
    for window in range(WINDOWS):
        slab = assemble_tile(chunks, 0, Y_MIN + window * WINDOW_HEIGHT, 0, (512, WINDOW_HEIGHT, 512), air_id=air_id)
        for lx in range(0, 512, CORE_SIZE):
            for lz in range(0, 512, CORE_SIZE):
                volume = slab[lx:lx + CORE_SIZE, :, lz:lz + CORE_SIZE]
                candidates.append((len(np.unique(volume)), window, lx, lz))
    candidates.sort(reverse=True)
    # The busiest tiles, plus the first and the last of the region for its corners.
    chosen = [c[1:] for c in candidates[:tiles]] + [(1, 0, 0), (2, 448, 448)]

    bev_session = ort.InferenceSession(str(out_dir / "bev.onnx"), providers=["CPUExecutionProvider"])
    voxel_session = ort.InferenceSession(str(out_dir / "voxel.onnx"), providers=["CPUExecutionProvider"])
    device = next(bev_model.parameters()).device
    entries = []
    worst_probability = 0.0
    flipped = 0
    for number, (window, lx, lz) in enumerate(chosen):
        y_start = Y_MIN + window * WINDOW_HEIGHT
        volume = assemble_tile(chunks, lx, y_start, lz, (CORE_SIZE, WINDOW_HEIGHT, CORE_SIZE), air_id=air_id)
        features = extractor.extract(volume, y_offset=y_start)
        with torch.no_grad():
            expected = torch.sigmoid(bev_model(torch.from_numpy(features[None]).to(device))).squeeze(1)[0].cpu().numpy()
        got = bev_session.run(None, {"features": features[None]})[0][0]
        worst_probability = max(worst_probability, float(np.abs(expected - got).max()))

        kinds = lazy.cut(window, lx, lz, margin, outside_index=outside_kind_index(vocab))
        world_y = float(y_start - margin)
        with torch.no_grad():
            logits = voxel_model(torch.from_numpy(kinds[None].astype(np.int32)).to(device),
                                 torch.tensor([world_y], dtype=torch.float32, device=device))
        player = (core_view(logits, margin).argmax(dim=1) == CLASS_PLAYER)[0].cpu().numpy()
        onnx_player = voxel_session.run(None, {"kinds": kinds[None].astype(np.int64),
                                               "world_y": np.array([world_y], dtype=np.float32)})[0][0].astype(bool)
        flipped += int((player != onnx_player).sum())

        stem = f"tile_{number:02d}"
        features.astype("<f4").tofile(parity_dir / f"{stem}.features.f32")
        expected.astype("<f4").tofile(parity_dir / f"{stem}.probability.f32")
        kinds.astype("<u2").tofile(parity_dir / f"{stem}.kinds.u16")
        np.packbits(player.ravel(), bitorder="little").tofile(parity_dir / f"{stem}.player.bits")
        entries.append({
            "window": window, "local_x": lx, "local_z": lz, "y_start": y_start, "world_y": world_y, "stem": stem,
            "non_air": int((volume != air_id).sum()), "player_voxels": int(player.sum()),
            "marked_at_0_2": int((expected >= 0.2).sum()),
        })
    manifest = {
        "world_dir": str(world_dir), "region": region_name, "tiles": entries,
        "layout": "features: float32 LE (channels, 64, 64) in C order, X before Z; probability: float32 LE (64, 64);"
                  " kinds: uint16 LE (80, 80, 80) in X, Y, Z; player: bits of (64, 64, 64) in X, Y, Z, bit i in byte"
                  " i / 8 at position i % 8",
        "onnx_against_pytorch": {"max_probability_difference": worst_probability, "player_voxels_that_differ": flipped},
    }
    (parity_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest["onnx_against_pytorch"]


def export_plugin_bundle(
    bev_model_dir: str | Path,
    voxel_model_dir: str | Path,
    blocks_report: str | Path,
    out_dir: str | Path,
    threshold: float = 0.2,
    min_area: int = 4,
    overlap: bool = True,
    overlap_gate: float = 0.1,
    spillover_rounds: int = 4,
    min_object_voxels: int = 4,
    parity_world: str | Path | None = None,
    parity_region: str | None = None,
    palette_path: str | Path | None = None,
    parity_tiles: int = 6,
) -> dict:
    """Write the bundle of two models into `out_dir`; with a world and a region, the parity files too."""
    bev_model_dir, voxel_model_dir, out_dir = Path(bev_model_dir), Path(voxel_model_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bev_model, bev_config, _ = load_target_world_model(bev_model_dir, device="cpu")
    voxel_model, voxel_config, _ = load_voxel_model(voxel_model_dir, device="cpu")
    if bev_config.get("structure_channel"):
        raise ValueError("A first-stage model with the structure channel cannot be served from a world alone")
    feature_version = feature_version_of(bev_config)
    vocab = list(voxel_config["vocab"])
    aliases = dict(voxel_config.get("kind_aliases") or {})
    margin = int(voxel_config["margin"])
    channels = int(bev_config["in_channels"])

    _export_onnx(bev_model, voxel_model, channels, margin, out_dir)
    report = json.loads(Path(blocks_report).read_text(encoding="utf-8"))
    tables = block_tables(report, vocab, aliases, feature_version)
    (out_dir / "block_tables.json").write_text(json.dumps(tables, separators=(",", ":"), sort_keys=True), encoding="utf-8")

    feature_config = feature_config_for(bev_config)
    name = bundle_name(bev_model_dir, voxel_model_dir, threshold)
    bundle = {
        "format": BUNDLE_FORMAT,
        "name": name,
        "y_min": Y_MIN,
        "y_max": Y_MAX,
        "bev": {
            "model": "bev.onnx", "source": bev_model_dir.name, "feature_version": feature_version,
            "channels": channels, "tile": CORE_SIZE, "window_height": WINDOW_HEIGHT, "windows": WINDOWS,
            "threshold": threshold, "min_area": min_area, "overlap": bool(overlap), "overlap_gate": overlap_gate,
            "smooth_size": feature_config.smooth_size, "world_min_y": feature_config.world_min_y,
            "world_max_y": feature_config.world_max_y,
        },
        "voxel": {
            "model": "voxel.onnx", "source": voxel_model_dir.name, "core": CORE_SIZE, "margin": margin,
            "vocab": vocab, "air_index": AIR_INDEX, "other_index": OTHER_INDEX,
            "outside_index": outside_kind_index(vocab),
            "rare_kinds": [i for i, kind in enumerate(vocab) if kind in RARE_SEED_KINDS],
            "spillover_rounds": spillover_rounds, "min_object_voxels": min_object_voxels,
            "kind_aliases": aliases,
        },
        "tables": "block_tables.json",
    }
    result = {"name": name, "blocks": len(tables["blocks"]), "out_dir": str(out_dir)}
    if parity_world is not None and parity_region is not None:
        if palette_path is None:
            raise ValueError("The parity files need --palette")
        result["parity"] = _write_parity(
            out_dir, Path(parity_world), parity_region, Path(palette_path), bev_model, bev_config,
            voxel_model, voxel_config, parity_tiles,
        )
        bundle["parity"] = "parity/manifest.json"
    (out_dir / "bundle.json").write_text(json.dumps(bundle, indent=1), encoding="utf-8")
    for file in ("bev.onnx", "voxel.onnx", "block_tables.json"):
        result[file] = (out_dir / file).stat().st_size
    return result
