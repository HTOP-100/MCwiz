"""Turn the game's own block report into the tables the Anvil readers need.

The report comes from the data generator of a vanilla server jar:

    java -DbundlerMainClass=net.minecraft.data.Main -jar server.jar --reports --output generated

Usage:
    python build_block_tables.py generated/reports/blocks.json --version 26.3 --data-version 5023

Writes `src/mcwiz_data/data/block_default_states.json`: for every block that has properties, the
values of its default state. From 26.3 on a chunk leaves the properties of a default state out,
and `mcwiz_data.io.anvil` puts them back from this table, so that a block reads the same whatever
version saved it. Run it again for every game version that adds blocks; blocks of older versions
stay in the table because no version has removed one yet (the script refuses to drop a block
unless `--allow-removals` is given).

With `--list-new <palette.json>...` it also prints the block ids the report has and the given
palettes have never seen, which is the list to go through when a new version comes out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TABLE_PATH = Path(__file__).resolve().parents[1] / "src" / "mcwiz_data" / "data" / "block_default_states.json"


def default_states(report: dict) -> dict[str, dict[str, str]]:
    table: dict[str, dict[str, str]] = {}
    for block_id, block in report.items():
        if not block.get("properties"):
            continue
        defaults = [state for state in block["states"] if state.get("default")]
        if len(defaults) != 1:
            raise ValueError(f"{block_id} has {len(defaults)} default states")
        table[block_id] = {key: str(value) for key, value in sorted(defaults[0].get("properties", {}).items())}
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("blocks_json", type=Path)
    parser.add_argument("--version", required=True, help="Game version of the report, e.g. 26.3")
    parser.add_argument("--data-version", type=int, required=True, help="DataVersion of that game version")
    parser.add_argument("--output", type=Path, default=TABLE_PATH)
    parser.add_argument("--allow-removals", action="store_true")
    parser.add_argument("--list-new", type=Path, nargs="*", default=None, metavar="PALETTE_JSON")
    args = parser.parse_args()

    report = json.loads(args.blocks_json.read_text(encoding="utf-8"))
    table = default_states(report)
    blocks = sorted(report)

    if args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        gone = sorted(set(previous.get("blocks", [])) - set(blocks))
        if gone and not args.allow_removals:
            print(f"The report lacks {len(gone)} blocks the table has, e.g. {gone[:5]}; "
                  "pass --allow-removals if that is meant", file=sys.stderr)
            return 1
        changed = sorted(
            block for block, defaults in table.items()
            if block in previous.get("defaults", {}) and previous["defaults"][block] != defaults
        )
        if changed:
            print(f"{len(changed)} blocks changed their default state, e.g. {changed[:5]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "format": "mcwiz_block_default_states_v1",
        "version": args.version,
        "data_version": args.data_version,
        "blocks": blocks,
        "defaults": table,
    }, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(blocks)} blocks, {len(table)} with properties -> {args.output}")

    if args.list_new is not None:
        known: set[str] = set()
        for path in args.list_new:
            for key in json.loads(path.read_text(encoding="utf-8"))["block_to_id"]:
                known.add(key.split("[", 1)[0])
        # A palette groups some variants under names that are no block ids (`wood_log`), so a block
        # counts as seen only under its own name; grouped ones are listed too and are easy to tell.
        new = [block for block in blocks if block.removeprefix("minecraft:") not in known]
        print(f"{len(new)} blocks no given palette holds under its own name:")
        for block in new:
            print("  " + block.removeprefix("minecraft:"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
