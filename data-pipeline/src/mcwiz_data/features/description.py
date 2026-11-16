from __future__ import annotations

from mcwiz_data.features.extractor import StructureFeatures


MATERIAL_DESCRIPTORS = {
    "stone_bricks": "stone brick", "cobblestone": "cobblestone",
    "oak_planks": "oak wood", "spruce_planks": "spruce wood",
    "wood_planks": "wooden", "wood_log": "log",
    "deepslate": "deepslate", "concrete": "concrete",
    "bricks": "brick", "quartz_block": "quartz",
    "sandstone": "sandstone", "nether_bricks": "nether brick",
    "wool": "wool", "stained_glass": "glass-paneled",
}

FUNCTION_DESCRIPTORS = {
    "storage": "storage-oriented",
    "production": "production-focused",
    "logistics": "with redstone/transport infrastructure",
    "administrative": "administrative",
    "residential": "residential",
}


def generate_description(features: StructureFeatures) -> str:
    parts = []

    parts.append(f"{features.size_category.capitalize()}")

    if features.has_interior:
        parts.append("enclosed")

    mat_desc = _material_descriptor(features.primary_materials)
    if mat_desc:
        parts.append(mat_desc)

    parts.append("structure")

    func_desc = _functional_descriptor(features.functional_profile)
    if func_desc:
        parts.append(func_desc)

    w, h, l = features.dimensions
    dim_note = f"{w}x{h}x{l} blocks"

    sentence = " ".join(parts) + f". Dimensions: {dim_note}."

    if features.density > 0.7:
        sentence += " Densely packed construction."
    elif features.density < 0.2:
        sentence += " Open/sparse layout."

    return sentence


def _material_descriptor(materials: list[str]) -> str:
    if not materials:
        return ""
    primary = materials[0]
    return MATERIAL_DESCRIPTORS.get(primary, primary.replace("_", " "))


def _functional_descriptor(profile: dict[str, int]) -> str:
    if not profile:
        return ""
    dominant = max(profile, key=profile.get)  # type: ignore
    return FUNCTION_DESCRIPTORS.get(dominant, "")
