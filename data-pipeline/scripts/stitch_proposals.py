"""Stitch per-proposal JSON files into per-region JSONL files (with resume)."""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def stitch_proposals(proposals_dir, output_dir):
    proposals_dir = Path(proposals_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find already-completed regions AND which proposal IDs they contain
    done_regions = set()
    partial_ids = defaultdict(set)  # region -> set of proposal IDs already in JSONL
    for f in output_dir.glob("r.*.jsonl"):
        m = re.match(r"^r\.(-?\d+)\.(-?\d+)\.jsonl$", f.name)
        if not m:
            continue
        rkey = (int(m.group(1)), int(m.group(2)))
        # Count lines to check if it's a complete region
        ids = set()
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    ids.add(obj.get("id", ""))
                except json.JSONDecodeError:
                    pass
        partial_ids[rkey] = ids
        done_regions.add(rkey)

    if done_regions:
        print(f"Resuming: {len(done_regions)} regions have JSONL files.")

    pattern = re.compile(r"^diff-r(-?\d+)\.(-?\d+)-.*\.json$")
    regions_to_append = defaultdict(list)

    files = list(proposals_dir.glob("*.json"))
    total = len(files)
    print(f"Scanning {total} proposal files...")

    for i, f in enumerate(files):
        m = pattern.match(f.name)
        if not m:
            continue
        rx, rz = int(m.group(1)), int(m.group(2))
        rkey = (rx, rz)
        # Skip files already in the JSONL
        proposal_id = f.stem  # filename without .json = proposal id
        if rkey in done_regions and proposal_id in partial_ids[rkey]:
            continue
        regions_to_append[rkey].append(f)
        if (i + 1) % 100000 == 0:
            print(f"  Scanned {i+1}/{total} files...")

    new_regions = {k for k in regions_to_append if k not in done_regions}
    append_regions = {k for k in regions_to_append if k in done_regions}
    print(f"New regions: {len(new_regions)}, regions to append: {len(append_regions)}")

    total_new = 0
    skipped = 0

    for i, (rkey, region_files) in enumerate(sorted(regions_to_append.items())):
        rx, rz = rkey
        jsonl_name = f"r.{rx}.{rz}.jsonl"
        jsonl_path = output_dir / jsonl_name
        mode = "a" if rkey in done_regions else "w"
        count = 0
        with open(jsonl_path, mode) as out:
            for f in sorted(region_files):
                try:
                    text = f.read_text()
                    if not text.strip():
                        skipped += 1
                        continue
                    data = json.loads(text)
                    out.write(json.dumps(data, separators=(",", ":")) + "\n")
                    count += 1
                except (json.JSONDecodeError, OSError):
                    skipped += 1
                    continue
        total_new += count
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(regions_to_append)}] +{total_new} proposals ({skipped} skipped)")

    print(f"\nDone. Appended {total_new} proposals across {len(regions_to_append)} regions.")
    if skipped:
        print(f"Skipped {skipped} corrupt/empty files.")
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python stitch_proposals.py <proposals_dir> <output_dir>")
        print("  proposals_dir: folder with per-proposal .json files")
        print("  output_dir: where to write per-region .jsonl files")
        sys.exit(1)
    stitch_proposals(Path(sys.argv[1]), Path(sys.argv[2]))
