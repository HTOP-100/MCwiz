"""Write the tables the plugin needs about blocks, from the rules of the Python side.

Usage:
    python build_plugin_tables.py <blocks.json> <voxel_model_dir> [--output <materials.json>]

`blocks.json` is the game's block report (see build_block_tables.py). The plugin must name a block
the way the index does: every kind of planks is `wood_planks`, most colours of wool are `wool`. The
rules for that live here (`BlockPalette`, `vocabulary_kind`, the aliases of the model); the plugin
gets the result as a table and repeats none of them.

materials.json holds
  blocks: block id (without namespace) -> the material of the index it is counted under
          ("<other>" for a block the model's vocabulary does not tell apart)
  groups: group name -> materials, for `b:#redstone` and the like
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_features import KIND_FEATURE_VERSION, _matches_group
from mcwiz_data.detection.kind_vocabulary import OTHER_KIND
from mcwiz_data.detection.voxel_tiles import vocabulary_kind
from mcwiz_data.io.unified import BlockState

DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "mcwiz-plugin" / "src" / "main" / "resources" / "mcwiz" / "materials.json"
# Group name in the plugin -> block group of the first stage's features.
FEATURE_GROUPS = {
    "redstone": "redstone", "glass": "glass", "wood": "wood", "light": "light", "stone": "processed_stone",
    "functional": "functional", "crafted": "crafted", "farm": "farm", "plants": "vegetation",
}
STORAGE_PARTS = ("chest", "barrel", "shulker_box")
RAIL_PARTS = ("rail",)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("blocks_json", type=Path)
    parser.add_argument("voxel_model_dir", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    report = json.loads(args.blocks_json.read_text(encoding="utf-8"))
    config = json.loads((args.voxel_model_dir / "config.json").read_text(encoding="utf-8"))
    vocab = set(config["vocab"])
    aliases = dict(config.get("kind_aliases") or {})
    palette = BlockPalette()

    blocks: dict[str, str] = {}
    for block_id, block in sorted(report.items()):
        default = next(state for state in block["states"] if state.get("default"))
        key = palette._normalize(BlockState(block_id, {k: str(v) for k, v in default.get("properties", {}).items()}))
        kind = vocabulary_kind(key)
        kind = aliases.get(kind, kind)
        if kind == "air":
            continue
        blocks[block_id.removeprefix("minecraft:")] = kind if kind in vocab else OTHER_KIND
    # Names the game no longer has but older worlds and people still use.
    for old, new in aliases.items():
        blocks.setdefault(old, new)

    materials = sorted(vocab - {"air", OTHER_KIND, "<outside>"})
    groups = {
        name: [m for m in materials if _matches_group(m, group, KIND_FEATURE_VERSION)]
        for name, group in FEATURE_GROUPS.items()
    }
    groups["storage"] = [m for m in materials if any(part in m for part in STORAGE_PARTS)]
    groups["rails"] = [m for m in materials if any(m == part or m.endswith("_" + part) for part in RAIL_PARTS)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "format": "mcwiz_materials_v1",
        "voxel_model": args.voxel_model_dir.name,
        "blocks": blocks,
        "groups": {name: members for name, members in sorted(groups.items())},
    }, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    told = sum(1 for kind in blocks.values() if kind != OTHER_KIND)
    print(f"{len(blocks)} blocks, {told} told apart, {len(set(blocks.values()))} materials; "
          + ", ".join(f"#{name} {len(members)}" for name, members in sorted(groups.items())))
    print(f"-> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
