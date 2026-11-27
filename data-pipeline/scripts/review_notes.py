"""Read position notes from the review server log and say what the model saw at each one.

While flying over the review server, type `/tp ~ ~ ~` and then a chat message.
The server log records the exact position of the teleport and the message, so
every pair becomes a note. A chat message that is only three numbers also opens
a note at that position.

For each note this prints the region, whether the model trained on it, the
generated structures nearby, and which blocks are over-represented in the
columns the model marks there. From that it guesses a cause, so that a batch of
"false positive here" notes can be sorted without visiting them again.

The first argument may also be a JSON file written by `--json` on an earlier
run. The notes are then read from it, so the same spots can be checked against
another model after the server log has rotated away.

Usage:
    python scripts/review_notes.py <server log or notes.json> --model-dir <model> --world <target world>
        --palette <palette.json> [--structures <index.json>] [--after 12:08:30] [--threshold 0.4]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_features import BEVFeatureExtractor, feature_config_for
from mcwiz_data.detection.bev_proposals import load_target_world_model
from mcwiz_data.detection.bev_scanner import assemble_tile, load_region_sections
from mcwiz_data.detection.generated_structures import (
    load_structure_index,
    pieces_by_region,
    structure_cover_planes,
    structure_kind,
)
from mcwiz_data.io.unified import BlockState


TELEPORT = re.compile(r"^\[(\d\d:\d\d:\d\d)\].*Teleported \S+ to (-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\]")
CHAT = re.compile(r"^\[(\d\d:\d\d:\d\d)\].*?<\S+> (.*)$")
COORDINATES = re.compile(r"^\s*(-?\d+(?:\.\d+)?)[ ,]+(-?\d+(?:\.\d+)?)[ ,]+(-?\d+(?:\.\d+)?)\s*$")

# Block families that explain a mark, most specific first.
CAUSES = [
    ("amethyst geode", ("amethyst", "calcite", "smooth_basalt")),
    ("dungeon", ("spawner", "mossy_cobblestone")),
    ("lush cave", ("moss_block", "moss_carpet", "cave_vines", "dripleaf", "spore_blossom", "azalea")),
    ("copper ore vein", ("copper_ore", "raw_copper_block")),
    ("ice", ("packed_ice", "blue_ice")),
    ("tree", ("leaves", "vine", "_log", "wood_log")),
]
RADIUS = 10


def parse_notes(log_path: str | Path) -> list[dict]:
    if Path(log_path).suffix == ".json":
        saved = json.loads(Path(log_path).read_text(encoding="utf-8"))
        return [{"time": note["time"], "pos": note["pos"], "text": list(note["text"])} for note in saved]
    notes: list[dict] = []
    for line in Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines():
        match = TELEPORT.match(line)
        if match:
            notes.append({"time": match.group(1), "pos": [float(match.group(i)) for i in (2, 3, 4)], "text": []})
            continue
        match = CHAT.match(line)
        if not match:
            continue
        coordinates = COORDINATES.match(match.group(2))
        if coordinates:
            notes.append({"time": match.group(1), "pos": [float(v) for v in coordinates.groups()], "text": []})
        elif notes:
            notes[-1]["text"].append(match.group(2))
    return notes


def guess_cause(structures_near: list[str], lifted: list[tuple[float, str, int]]) -> str:
    if structures_near:
        return "generated structure: " + ", ".join(structures_near)
    for cause, parts in CAUSES:
        if any(any(part in name for part in parts) and lift >= 3 for lift, name, _ in lifted):
            return cause
    return "unexplained"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("log", type=Path, help="Server log, or a JSON file written by --json earlier")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--palette", type=Path, required=True)
    parser.add_argument("--structures", type=Path, default=None)
    parser.add_argument("--after", default="00:00:00", help="Only notes from this time of day on, HH:MM:SS")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability from which a column counts as marked; use the one the model is exported at")
    parser.add_argument("--json", type=Path, default=None, help="Also write the notes with their diagnosis here")
    args = parser.parse_args()

    model, config, _ = load_target_world_model(args.model_dir, "cpu")
    held_out = set(config.get("val_regions") or [])
    tile_x, tile_y, tile_z = (int(v) for v in config.get("tile_shape", [64, 64, 64]))
    if config.get("structure_channel") and not args.structures:
        parser.error("this model takes the structure boxes as input; pass --structures")

    pieces: list[tuple[str, list[int]]] = []
    region_pieces: dict = {}
    if args.structures:
        structures = load_structure_index(args.structures)
        region_pieces = pieces_by_region(structures)
        for structure in structures:
            kind = structure_kind(structure["id"])
            pieces.extend((kind, piece["bbox"]) for piece in structure["pieces"])

    notes = [note for note in parse_notes(args.log) if note["time"] >= args.after]
    loaded: dict = {}
    results = []
    causes: Counter = Counter()
    for note in sorted(notes, key=lambda n: (n["pos"][0] // 512, n["pos"][2] // 512, n["time"])):
        x, y, z = (int(np.floor(v)) for v in note["pos"])
        region = (x // 512, z // 512)
        if region not in loaded:
            loaded.clear()
            palette = BlockPalette.load(args.palette)
            air = palette.get_or_add(BlockState("minecraft:air"))
            path = args.world / "region" / f"r.{region[0]}.{region[1]}.mca"
            chunks = load_region_sections(path, palette) if path.exists() else {}
            # The features must be the ones this model was trained on.
            extractor = BEVFeatureExtractor.from_palette(palette, config=feature_config_for(config))
            loaded[region] = (palette, air, chunks, extractor)
        palette, air, chunks, extractor = loaded[region]

        def name(block_id: int) -> str:
            return str(palette.id_to_block.get(int(block_id), block_id)).removeprefix("minecraft:").split("[")[0]

        local_x, local_z = x - region[0] * 512, z - region[1] * 512
        tile_x0, tile_z0 = local_x // tile_x * tile_x, local_z // tile_z * tile_z
        best = None
        # The note may sit just above or below the window the model fired in.
        for window_y in sorted({(y + dy) // tile_y * tile_y for dy in (-20, 0, 20)}):
            if not -64 <= window_y <= 256:
                continue
            volume = assemble_tile(chunks, tile_x0, window_y, tile_z0, (tile_x, tile_y, tile_z), air_id=air)
            features = extractor.extract(volume, y_offset=window_y)
            if config.get("structure_channel"):
                cover = structure_cover_planes(region_pieces.get(region, []), region, [window_y], tile_y)[0][0] > 0
                cover = cover[tile_x0:tile_x0 + tile_x, tile_z0:tile_z0 + tile_z]
                features = np.concatenate([features, cover.astype(np.float32)[None]], axis=0)
            with torch.no_grad():
                marked = torch.sigmoid(model(torch.from_numpy(features)[None]))[0, 0].numpy() >= args.threshold
            near = marked[
                max(local_x - tile_x0 - RADIUS, 0):local_x - tile_x0 + RADIUS + 1,
                max(local_z - tile_z0 - RADIUS, 0):local_z - tile_z0 + RADIUS + 1,
            ].sum()
            if best is None or near > best[0]:
                best = (int(near), window_y, volume, marked)
        near, window_y, volume, marked = best

        structures_near = sorted({
            kind for kind, bbox in pieces
            if bbox[0] - RADIUS <= x <= bbox[3] + RADIUS and bbox[2] - RADIUS <= z <= bbox[5] + RADIUS
            and bbox[1] - 16 <= y <= bbox[4] + 16
        })
        lifted: list[tuple[float, str, int]] = []
        if marked.any() and not marked.all():
            columns = volume.transpose(0, 2, 1)          # (X, Z, Y): an (X, Z) mask selects whole columns
            inside = Counter(name(v) for v in columns[marked].ravel() if v != air)
            outside = Counter(name(v) for v in columns[~marked].ravel() if v != air)
            total_in, total_out = sum(inside.values()), max(sum(outside.values()), 1)
            lifted = sorted((
                ((count / total_in) / max(outside.get(block, 0) / total_out, 1e-4), block, count)
                for block, count in inside.items() if count >= 8
            ), reverse=True)
        cause = guess_cause(structures_near, lifted) if near else "model marks nothing here"
        causes[cause] += 1
        region_name = f"r.{region[0]}.{region[1]}"
        split = "held out" if region_name + ".mca" in held_out else "trained on"
        text = " | ".join(note["text"]) or "(no text)"
        print(f"[{note['time']}] ({x}, {y}, {z}) {region_name} {split}: {text}")
        print(f"    -> {cause}; marks {near} columns within {RADIUS} blocks in window {window_y}..{window_y + tile_y - 1}"
              + ("; over-represented: " + ", ".join(f"{b} x{l:.0f}" for l, b, _ in lifted[:5]) if lifted else ""))
        results.append({**note, "region": region_name, "held_out": split == "held out", "cause": cause,
                        "marked_columns_near": near, "window_y": window_y,
                        "over_represented": [[block, round(lift, 1), count] for lift, block, count in lifted[:8]]})

    print("\nBy guessed cause:")
    for cause, count in causes.most_common():
        print(f"  {count:>3}  {cause}")
    if args.json:
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
