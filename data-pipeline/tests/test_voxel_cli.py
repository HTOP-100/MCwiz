from __future__ import annotations

import json

import numpy as np
import pytest
from click.testing import CliRunner

from mcwiz_data.cli import main
from mcwiz_data.detection import voxel_tiles as voxel_tiles_module


VOCAB = ["air", "other", "stone", "water", "dirt", "cobblestone", "planks", "mossy_stone_bricks", "glass", "iron_block"]
AIR, OTHER, STONE, WATER, DIRT, COBBLE, PLANKS, MOSSY, GLASS, IRON = range(len(VOCAB))
NATURAL, GENERATED, PLAYER = 0, 1, 2
CORE = 8
MARGIN = 4
SIDE = CORE + 2 * MARGIN
CORE_SLICE = (slice(MARGIN, MARGIN + CORE),) * 3


def touches(mask: np.ndarray) -> np.ndarray:
    """Voxels with one of their six face neighbours in `mask`."""
    padded = np.pad(mask, 1)
    out = np.zeros(mask.shape, dtype=bool)
    for axis in range(3):
        for shift in (-1, 1):
            out |= np.roll(padded, shift, axis=axis)[1:-1, 1:-1, 1:-1]
    return out


def label_tile(kinds: np.ndarray) -> np.ndarray:
    """Planks are a player's, cobblestone only where it touches planks, mossy bricks are generated."""
    labels = np.zeros(kinds.shape, dtype=np.uint8)
    labels[kinds == MOSSY] = GENERATED
    labels[kinds == PLANKS] = PLAYER
    labels[(kinds == COBBLE) & touches(kinds == PLANKS)] = PLAYER
    return labels


def make_tile(rng: np.random.Generator) -> np.ndarray:
    kinds = np.zeros((SIDE, SIDE, SIDE), dtype=np.uint16)
    kinds[:, :5, :] = STONE
    kinds[:, 5, :] = DIRT
    kinds[rng.integers(0, SIDE, 10), 6, rng.integers(0, SIDE, 10)] = COBBLE
    x, z = (int(value) for value in rng.integers(3, 9, 2))
    kinds[x:x + 3, 6:9, z:z + 3] = PLANKS
    kinds[x + 3, 6:8, z] = COBBLE
    kinds[x - 1, 6, z + 1] = COBBLE
    wall_x = int(rng.integers(0, SIDE - 2))
    kinds[wall_x:wall_x + 2, 6:10, 12:14] = MOSSY
    return kinds


def write_dataset(path, tiles: list[dict]) -> None:
    """Write tiles in the `mcwiz_voxel_tiles_v1` format. A tile is a dict of kinds, labels, region, and tags."""
    path.mkdir(parents=True)
    manifest = []
    for number, tile in enumerate(tiles):
        kinds = np.asarray(tile["kinds"], dtype=np.uint16)
        labels = np.asarray(tile["labels"], dtype=np.uint8)
        marked = np.ones((CORE, CORE), dtype=np.uint8)
        name = f"tile_{number:05d}.npz"
        np.savez_compressed(path / name, kinds=kinds, labels=labels, marked=marked)
        core_kinds, core_labels = kinds[CORE_SLICE], labels[CORE_SLICE]
        entry = {
            "file": name,
            "region": tile["region"],
            "world_x": 64 * number,
            "world_y": 0,
            "world_z": 0,
            "marked_columns": int(marked.sum()),
            "solid_voxels": int((core_kinds != AIR).sum()),
            "player_voxels": int((core_labels == PLAYER).sum()),
            "generated_voxels": int((core_labels == GENERATED).sum()),
            "removed_voxels": 0,
        }
        if tile.get("tags"):
            entry["tags"] = list(tile["tags"])
        manifest.append(entry)
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "config.json").write_text(json.dumps({
        "format": "mcwiz_voxel_tiles_v1",
        "core_shape": [CORE, CORE, CORE],
        "margin": MARGIN,
        "classes": ["natural", "generated", "player"],
        "vocab": VOCAB,
        "air_index": 0,
        "other_index": 1,
    }))


def learnable_tiles(count: int, regions: int, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    tiles = []
    for number in range(count):
        kinds = make_tile(rng)
        tiles.append({"kinds": kinds, "labels": label_tile(kinds), "region": f"r.{number % regions}.0.mca"})
    return tiles


HELP_OPTIONS = {
    "build-kind-vocabulary": ["PALETTES...", "-o, --output"],
    "build-voxel-tiles": [
        "--palette", "--vocab", "--structures", "--proposals-dir", "--region", "--min-marked-columns", "--tag",
        "--allow-missing-clean-chunks", "--workers", "--max-tiles-per-region",
    ],
    "build-structure-voxel-tiles": [
        "--palette", "--vocab", "--kind", "--all-kinds", "--max-tiles-per-kind", "--min-generated-voxels",
        "--region", "--exclude-region", "--region-prefix", "--tag", "--workers", "--seed",
    ],
    "train-voxel": [
        "--epochs", "--batch-size", "--lr", "--base-channels", "--embed-dim", "--class-weights",
        "--val-regions-from", "--val-ratio", "--seed", "--num-workers", "--amp", "--no-amp",
        "--world-y", "--no-world-y", "--dilated-bottleneck", "--no-dilated-bottleneck", "--naturalize-prob",
        "--exclude-sample-tag", "--max-samples", "--device",
    ],
    "eval-voxel-tiles": [
        "--model-dir", "--region", "--min-player-voxels", "--batch-size", "--num-workers", "--device",
        "-o, --output",
    ],
    "export-voxel-proposals": [
        "--model-dir", "--palette", "--region", "--min-player-voxels", "--rejected-dir",
        "--batch-size", "--device", "--resume", "--spillover-rounds",
        "--seed-rare-blocks", "--no-seed-rare-blocks", "--anchor", "--no-anchor",
    ],
}


@pytest.mark.parametrize("command", sorted(HELP_OPTIONS))
def test_help_lists_the_options(command):
    result = CliRunner().invoke(main, [command, "--help"])
    assert result.exit_code == 0, result.output
    for option in HELP_OPTIONS[command]:
        assert option in result.output, option


def test_build_kind_vocabulary_merges_palettes(tmp_path):
    first = tmp_path / "first.json"
    first.write_text(json.dumps({"block_to_id": {
        "minecraft:air": 0,
        "minecraft:stone": 1,
        "minecraft:oak_trapdoor[half=top]": 2,
        "minecraft:cave_air": 3,
    }, "group_variants": True}))
    second = tmp_path / "second.json"
    second.write_text(json.dumps({"block_to_id": {
        "minecraft:air": 0,
        "minecraft:spruce_trapdoor": 1,
        "minecraft:cobblestone": 2,
    }, "group_variants": True}))
    output = tmp_path / "vocab" / "kinds.json"

    result = CliRunner().invoke(main, ["build-kind-vocabulary", str(first), str(second), "-o", str(output)])

    assert result.exit_code == 0, result.output
    assert json.loads(output.read_text()) == ["air", "<other>", "<outside>", "cobblestone", "stone", "wood_trapdoor"]
    assert "Kinds: 6 from 2 palette(s)" in result.output


def test_build_voxel_tiles_passes_its_options(tmp_path, monkeypatch):
    calls = []

    def fake_build(**kwargs):
        calls.append(kwargs)
        return {
            "tiles": 5, "marked_tiles": 9, "skipped_missing_clean_chunks": 1, "marked_columns": 400,
            "solid_voxels": 1000, "natural_voxels": 2000, "generated_voxels": 30, "player_voxels": 70,
            "removed_voxels": 4, "instance_voxels": 55, "skipped_landscape_proposals": 6, "regions": 2,
            "regions_with_tiles": 1, "regions_passed_over": 3, "output_dir": str(kwargs["output_dir"]),
        }

    monkeypatch.setattr(voxel_tiles_module, "build_voxel_tiles", fake_build)
    for name in ("target", "clean", "marks", "proposals"):
        (tmp_path / name).mkdir()
    for name in ("palette.json", "vocab.json", "structures.json"):
        (tmp_path / name).write_text("{}")
    base = [
        "build-voxel-tiles", str(tmp_path / "target"), str(tmp_path / "clean"), str(tmp_path / "marks"),
        str(tmp_path / "out"), "--palette", str(tmp_path / "palette.json"), "--vocab", str(tmp_path / "vocab.json"),
    ]

    result = CliRunner().invoke(main, base)
    assert result.exit_code == 0, result.output
    assert calls[0]["proposals_dir"] is None
    assert calls[0]["regions"] is None and calls[0]["structures"] is None
    assert (calls[0]["min_marked_columns"], calls[0]["workers"], calls[0]["max_tiles_per_region"]) == (8, 1, None)
    assert calls[0]["vocab"] == tmp_path / "vocab.json" and calls[0]["palette_path"] == tmp_path / "palette.json"
    assert "Tiles: 5 written of 9 marked; skipped 1 lacking clean chunks and 3 over --max-tiles-per-region" in result.output
    assert "70 player, 30 generated" in result.output
    assert "proposal id" not in result.output

    result = CliRunner().invoke(main, base + [
        "--structures", str(tmp_path / "structures.json"), "--proposals-dir", str(tmp_path / "proposals"),
        "--region", "r.4.0", "--region", "r.0.5", "--tag", "clean_world", "--min-marked-columns", "16",
        "--allow-missing-clean-chunks", "--workers", "3", "--max-tiles-per-region", "2",
    ])
    assert result.exit_code == 0, result.output
    call = calls[1]
    assert call["proposals_dir"] == tmp_path / "proposals"
    assert call["structures"] == tmp_path / "structures.json"
    assert list(call["regions"]) == ["r.4.0", "r.0.5"] and list(call["tags"]) == ["clean_world"]
    assert (call["min_marked_columns"], call["workers"], call["max_tiles_per_region"]) == (16, 3, 2)
    assert call["allow_missing_clean_chunks"] is True
    assert "Voxels with a proposal id: 55; landscape-layer proposals left out: 6" in result.output


def test_build_voxel_tiles_command_matches_the_function_signature():
    """Every keyword the command passes must exist in `build_voxel_tiles`, also while that module changes."""
    import inspect

    parameters = inspect.signature(voxel_tiles_module.build_voxel_tiles).parameters
    for name in (
        "target_world_dir", "clean_world_dir", "marks_dir", "output_dir", "palette_path", "vocab", "structures",
        "regions", "min_marked_columns", "tags", "allow_missing_clean_chunks", "workers", "max_tiles_per_region",
        "proposals_dir",
    ):
        assert name in parameters, name


def test_train_voxel_then_eval_voxel_tiles(tmp_path):
    tiles = learnable_tiles(10, regions=4)
    tiles[9]["tags"] = ["clean_world"]
    write_dataset(tmp_path / "data", tiles)
    held_out = tmp_path / "first_stage_config.json"
    held_out.write_text(json.dumps({"val_regions": ["r.3.0.mca"], "best_epoch": 4}))
    runner = CliRunner()

    result = runner.invoke(main, [
        "train-voxel", str(tmp_path / "data"), str(tmp_path / "model"),
        "--epochs", "2", "--batch-size", "2", "--lr", "0.01", "--base-channels", "4", "--embed-dim", "4",
        "--class-weights", "1", "1", "2", "--val-regions-from", str(held_out), "--exclude-sample-tag", "clean_world",
        "--no-amp", "--device", "cpu",
    ])

    assert result.exit_code == 0, result.output
    assert (tmp_path / "model" / "voxel_unet.pt").exists()
    config = json.loads((tmp_path / "model" / "config.json").read_text())
    assert config["class_weights"] == [1.0, 1.0, 2.0]
    assert (config["epochs"], config["batch_size"], config["base_channels"], config["embed_dim"]) == (2, 2, 4, 4)
    assert config["val_regions"] == ["r.3.0.mca"] and config["exclude_tags"] == ["clean_world"]
    assert (config["train_samples"], config["val_samples"]) == (7, 2)
    assert "Tiles: 7 train, 2 val" in result.output
    assert f"Best epoch {config['best_epoch'] + 1} (val_player_iou)" in result.output
    assert "Model saved to:" in result.output

    result = runner.invoke(main, [
        "eval-voxel-tiles", str(tmp_path / "data"), "--model-dir", str(tmp_path / "model"), "--device", "cpu",
    ])

    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "model" / "eval_voxel_tiles.json").read_text())
    assert report["regions"] == ["r.3.0"] and report["held_out"] is True and report["tiles"] == 2
    assert "Evaluated 2 tiles from 1 held-out regions" in result.output
    assert "false rejected" in result.output and "256..1023" in result.output
    for row in report["by_threshold"]:
        assert any(line.split()[:1] == [str(row["min_predicted_player_voxels"])] for line in result.output.splitlines())
    assert "Player voxels: precision=" in result.output

    other = tmp_path / "other.json"
    result = runner.invoke(main, [
        "eval-voxel-tiles", str(tmp_path / "data"), "--model-dir", str(tmp_path / "model"), "--device", "cpu",
        "--region", "r.0.0", "--min-player-voxels", "16", "-o", str(other),
    ])

    assert result.exit_code == 0, result.output
    assert json.loads(other.read_text())["min_player_voxels"] == 16
    assert "regions (NOT all held out)" in result.output
