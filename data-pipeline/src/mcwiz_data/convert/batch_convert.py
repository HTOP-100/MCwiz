from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mcwiz_data.io import read_schematic
from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.convert.tensorize import tensorize, save_tensor


def batch_convert(
    input_dir: Path,
    output_dir: Path,
    palette_path: Path | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    palette = BlockPalette.load(palette_path) if palette_path else BlockPalette()
    manifest = []

    schematic_files = (
        list(input_dir.rglob("*.litematic"))
        + list(input_dir.rglob("*.schem"))
        + list(input_dir.rglob("*.schematic"))
    )

    for sch_path in schematic_files:
        rel = sch_path.relative_to(input_dir)
        label = rel.parts[0] if len(rel.parts) > 1 else None

        structures = read_schematic(sch_path)
        for i, structure in enumerate(structures):
            structure.label = label
            tensor = tensorize(structure, palette)

            stem = sch_path.stem + (f"_{i}" if len(structures) > 1 else "")
            out_path = output_dir / f"{stem}.npy"
            save_tensor(tensor, out_path)

            manifest.append({
                "file": str(out_path.name),
                "source": str(rel),
                "label": label,
                "shape": list(tensor.shape),
                "block_count": int(np.count_nonzero(tensor)),
            })

    palette.save(output_dir / "palette.json")

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    return {"converted": len(manifest), "palette_size": len(palette)}
