from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from mcwiz_data.io.unified import Structure


FUNCTIONAL_BLOCKS = {
    "chest": "storage", "trapped_chest": "storage", "barrel": "storage",
    "shulker_box": "storage", "ender_chest": "storage",
    "furnace": "production", "blast_furnace": "production",
    "smoker": "production", "brewing_stand": "production",
    "crafting_table": "production", "smithing_table": "production",
    "loom": "production", "stonecutter": "production",
    "anvil": "production", "grindstone": "production",
    "hopper": "logistics", "dropper": "logistics",
    "dispenser": "logistics", "observer": "logistics",
    "piston": "logistics", "sticky_piston": "logistics",
    "rail": "logistics", "powered_rail": "logistics",
    "detector_rail": "logistics", "activator_rail": "logistics",
    "lectern": "administrative", "cartography_table": "administrative",
    "enchanting_table": "administrative",
    "bed": "residential", "respawn_anchor": "residential",
    "campfire": "residential",
}

SIZE_THRESHOLDS = {"tiny": 100, "small": 500, "medium": 2000, "large": 8000}


@dataclass
class StructureFeatures:
    dimensions: tuple[int, int, int]
    block_count: int
    density: float
    primary_materials: list[str]
    functional_profile: dict[str, int]
    vertical_layers: int
    has_interior: bool
    size_category: str


def extract_features(structure: Structure) -> StructureFeatures:
    materials = structure.material_counts()
    top_materials = list(materials.keys())[:5]

    functional_profile: dict[str, int] = {}
    for block_name, count in materials.items():
        category = FUNCTIONAL_BLOCKS.get(block_name)
        if category:
            functional_profile[category] = functional_profile.get(category, 0) + count

    block_count = structure.block_count
    size_cat = "huge"
    for cat, threshold in SIZE_THRESHOLDS.items():
        if block_count <= threshold:
            size_cat = cat
            break

    has_interior = _detect_interior(structure)

    return StructureFeatures(
        dimensions=structure.shape,
        block_count=block_count,
        density=structure.density,
        primary_materials=top_materials,
        functional_profile=functional_profile,
        vertical_layers=structure.height,
        has_interior=has_interior,
        size_category=size_cat,
    )


def _detect_interior(structure: Structure) -> bool:
    air_idx = structure._air_index()
    if air_idx is None:
        return False
    w, h, l = structure.shape
    if w < 3 or h < 3 or l < 3:
        return False
    interior = structure.blocks[1:-1, 1:-1, 1:-1]
    interior_air = np.count_nonzero(interior == air_idx)
    interior_total = interior.size
    return (interior_air / interior_total) > 0.3
