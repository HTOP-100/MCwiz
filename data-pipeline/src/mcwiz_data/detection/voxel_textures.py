"""Block textures for the voxel viewer, read from a local Minecraft client jar.

The vocabulary of the voxel tiles holds block kinds, not block names: state
and wood are dropped (`wood_planks`, `stone_brick_stairs`, `black_carpet`), and
a few kinds are synthetic (`wood_leaves_placed`, `wood_log_horizontal`). Each
kind is matched to the textures of a representative block: wood becomes oak
(or crimson, bamboo, mangrove where oak has no such block), a shape becomes its
material (`stone_brick_stairs` -> `stone_bricks`), carpets, beds, and banners
become the wool of their dye. A kind without any match (`<other>`, mob heads)
gets the game's magenta and black missing texture, so every drawn block is
textured; `air` and `<outside>` get layer 0 and are never drawn.

Grey textures that the game tints by biome (grass, leaves, water) are tinted
with a fixed plains colour, and animated textures keep their first frame.

The textures are the user's own game files: they are read from the jar and
cached outside the repository (`%LOCALAPPDATA%\\mcwiz\\voxel_viewer`), never
committed or redistributed.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

TEXTURE_SIZE = 16
TEXTURE_PREFIX = "assets/minecraft/textures/block/"
CACHE_VERSION = 2
MISSING_LAYER = 1
MISSING_SOURCE = "<missing>"
FONT_PATH = "assets/minecraft/textures/font/ascii.png"

WOODS = ("oak", "crimson", "bamboo", "mangrove", "spruce")
DYES = (
    "light_blue", "light_gray", "white", "orange", "magenta", "yellow", "lime", "pink",
    "gray", "cyan", "purple", "blue", "brown", "green", "red", "black",
)
SHAPE_SUFFIXES = (
    "_wall_hanging_sign", "_hanging_sign", "_wall_sign", "_sign", "_fence_gate", "_fence",
    "_pressure_plate", "_button", "_stairs", "_slab", "_wall",
)
# Kinds whose texture name cannot be derived by the rules.
SPECIAL = {
    "water": ["water_still"], "bubble_column": ["water_still"], "lava": ["lava_still"],
    "magma_block": ["magma"], "snow_block": ["snow"], "bamboo": ["bamboo_stalk"],
    "beetroots": ["beetroots_stage3"], "carrots": ["carrots_stage3"], "potatoes": ["potatoes_stage3"],
    "wheat": ["wheat_stage7"], "nether_wart": ["nether_wart_stage2"], "cocoa": ["cocoa_stage2"],
    "sweet_berry_bush": ["sweet_berry_bush_stage3"], "chain": ["iron_chain", "chain"],
    "campfire": ["campfire_log"], "soul_campfire": ["soul_campfire_log_lit", "campfire_log"],
    "fire": ["fire_0"], "soul_fire": ["soul_fire_0"], "pointed_dripstone": ["pointed_dripstone_down_tip"],
    "redstone_wire": ["redstone_dust_dot"], "dispenser": ["dispenser_front", "furnace_side"],
    "dropper": ["dropper_front", "furnace_side"], "sticky_piston": ["piston"], "piston_head": ["piston"],
    "moving_piston": ["piston"], "frosted_ice": ["frosted_ice_0"], "decorated_pot": ["terracotta"],
    "sniffer_egg": ["sniffer_egg_not_cracked"], "trial_spawner": ["trial_spawner_side_inactive"],
    "dried_kelp_block": ["dried_kelp"], "lava_cauldron": ["cauldron"], "water_cauldron": ["cauldron"],
    "powder_snow_cauldron": ["cauldron"], "pitcher_plant": ["pitcher_crop_top_stage_4"],
    "suspicious_sand": ["suspicious_sand_0"], "suspicious_gravel": ["suspicious_gravel_0"],
    "heavy_weighted_pressure_plate": ["iron_block"], "light_weighted_pressure_plate": ["gold_block"],
    "chest": ["oak_planks"], "trapped_chest": ["oak_planks"], "ender_chest": ["obsidian"],
    "smooth_quartz": ["quartz_block_bottom"], "smooth_sandstone": ["sandstone_top"],
    "smooth_red_sandstone": ["red_sandstone_top"], "smooth_stone_slab": ["smooth_stone"],
    "stone_slab": ["smooth_stone"], "moss_carpet": ["moss_block"], "wood_wart_block": ["nether_wart_block"],
    "concrete": ["white_concrete"], "wool": ["white_wool"], "stained_glass": ["white_stained_glass"],
    "terracotta": ["terracotta"], "quartz": ["quartz_block"], "purpur": ["purpur_block"],
    "mushroom_stem": ["mushroom_stem"], "wood_wood": ["oak_log"], "stripped_wood_wood": ["stripped_oak_log"],
}
# Kinds that are not drawn at all. Every other kind gets a texture, or the missing texture (MISSING_LAYER).
NO_TEXTURE = {"air", "<outside>"}
# Bottoms that differ from the top of a block with its own top texture.
BOTTOM_OVERRIDE = {
    "grass_block": "dirt", "podzol": "dirt", "mycelium": "dirt", "dirt_path": "dirt",
    "crimson_nylium": "netherrack", "warped_nylium": "netherrack",
}
TINTS = {
    "water": (0.24, 0.42, 0.88),
    "spruce_leaves": (0.38, 0.60, 0.38),
    "birch_leaves": (0.50, 0.65, 0.33),
    "leaves": (0.36, 0.62, 0.20),
    "grass": (0.50, 0.74, 0.32),
    "fern": (0.45, 0.70, 0.30),
    "vine": (0.36, 0.62, 0.20),
    "lily_pad": (0.13, 0.50, 0.19),
    "sugar_cane": (0.50, 0.74, 0.32),
    "stem": (0.55, 0.72, 0.30),
}
UNTINTED_LEAVES = ("cherry_leaves", "azalea_leaves", "flowering_azalea_leaves", "pale_oak_leaves")


@dataclass
class TextureAtlas:
    """Texture layers and, for every kind of the vocabulary, the layer of its top, side, and bottom faces."""

    layers: np.ndarray  # (L, 16, 16, 4) uint8, layer 0 transparent, layer 1 the missing texture
    face_layers: np.ndarray  # (V, 3) uint16: top, side, bottom
    sources: list[str]  # texture name of every kind's side ('' when not drawn, MISSING_SOURCE when unmatched)
    jar: str = ""

    @property
    def coverage(self) -> float:
        """Share of the drawn kinds that have a real texture."""
        drawn = [s for s in self.sources if s]
        return float(np.mean([s != MISSING_SOURCE for s in drawn])) if drawn else 0.0

    def missing(self, vocab: Sequence[str]) -> list[str]:
        return [str(kind) for kind, src in zip(vocab, self.sources) if src == MISSING_SOURCE]


def find_minecraft_jar(version: str = "1.21.10") -> Path | None:
    """The client jar to read textures from: `MCWIZ_MINECRAFT_JAR`, Prism Launcher, then the Fabric Loom cache."""
    explicit = os.environ.get("MCWIZ_MINECRAFT_JAR")
    if explicit and Path(explicit).is_file():
        return Path(explicit)
    appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    candidates = [
        appdata / "PrismLauncher" / "libraries" / "com" / "mojang" / "minecraft" / version / f"minecraft-{version}-client.jar",
        Path.home() / ".gradle" / "caches" / "fabric-loom" / version / "minecraft-client.jar",
        appdata / ".minecraft" / "versions" / version / f"{version}.jar",
    ]
    for path in candidates:
        if path.is_file():
            return path
    prism = appdata / "PrismLauncher" / "libraries" / "com" / "mojang" / "minecraft"
    if prism.is_dir():
        jars = sorted(prism.glob("1.*/minecraft-*-client.jar"), key=lambda p: p.stat().st_mtime, reverse=True)
        if jars:
            return jars[0]
    return None


def _swap_token(name: str, old: str, new: str) -> str:
    return "_".join(new if token == old else token for token in name.split("_"))


def texture_bases(kind: str) -> list[str]:
    """Candidate texture base names for a kind, best first."""
    name = kind.removesuffix("_placed").removesuffix("_horizontal")
    for prefix in ("waxed_", "infested_"):
        name = name.removeprefix(prefix)
    out: list[str] = list(SPECIAL.get(name, []))
    for dye in DYES:
        if name.startswith(dye + "_"):
            rest = name[len(dye) + 1:]
            if rest in ("banner", "wall_banner", "bed", "carpet"):
                out.append(f"{dye}_wool")
            elif rest == "candle_cake":
                out.append("cake")
            break
    if name.endswith("_candle_cake") or name == "candle_cake":
        out.append("cake")
    if name.startswith("potted_"):
        out.append("flower_pot")
    name = name.replace("_wall_fan", "_fan").replace("wall_torch", "torch")
    variants = [_swap_token(name, "wood", wood) for wood in WOODS] if "wood" in name.split("_") else [name]
    for variant in variants:
        stems = [variant]
        for suffix in SHAPE_SUFFIXES:
            if variant.endswith(suffix):
                stems.append(variant[: -len(suffix)])
                break
        for stem in stems:
            out += SPECIAL.get(stem, [])
            out += [stem, stem + "s", stem + "_planks", stem + "_block"]
            if stem.endswith("_wood"):
                out.append(stem[: -len("_wood")] + "_log")
            if stem.endswith("_hyphae"):
                out.append(stem[: -len("_hyphae")] + "_stem")
    return list(dict.fromkeys(out))


def resolve_faces(kind: str, available: set[str]) -> tuple[str, str, str] | None:
    """Texture names for the top, side, and bottom of a kind, or None."""
    if kind in NO_TEXTURE:
        return None

    def first(*names: str) -> str | None:
        return next((n for n in names if n and n in available), None)

    for base in texture_bases(kind):
        if not first(base, base + "_side", base + "_top", base + "_front"):
            continue
        top = first(base + "_top", base, base + "_side", base + "_front")
        side = first(base + "_side", base, base + "_front", base + "_top")
        bottom = first(BOTTOM_OVERRIDE.get(base, ""), base + "_bottom", base + "_top", base, base + "_side")
        if kind.endswith("_horizontal"):
            # The axis (X or Z) was merged away, so bark goes on every face.
            top = bottom = side
        return top, side, bottom  # type: ignore[return-value]
    return None


def _tint_for(texture: str) -> tuple[float, float, float] | None:
    if any(texture.startswith(name) for name in UNTINTED_LEAVES):
        return None
    if texture.startswith("water"):
        return TINTS["water"]
    if texture.endswith("_leaves"):
        return TINTS.get(texture, TINTS["leaves"])
    if texture in ("grass_block_top", "short_grass", "grass_block_side_overlay") or texture.startswith("tall_grass"):
        return TINTS["grass"]
    if texture in ("fern", "large_fern_top", "large_fern_bottom"):
        return TINTS["fern"]
    for token in ("vine", "lily_pad", "sugar_cane"):
        if texture == token:
            return TINTS[token]
    if texture in ("melon_stem", "pumpkin_stem", "attached_melon_stem", "attached_pumpkin_stem"):
        return TINTS["stem"]
    return None


def missing_texture() -> np.ndarray:
    """The game's missing texture: magenta and black squares of 8 pixels."""
    yy, xx = np.mgrid[0:TEXTURE_SIZE, 0:TEXTURE_SIZE]
    magenta = ((yy // 8) + (xx // 8)) % 2 == 0
    layer = np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8)
    layer[..., 3] = 255
    layer[magenta, 0] = 248
    layer[magenta, 2] = 248
    return layer


def _decode(jar: zipfile.ZipFile, texture: str) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(jar.read(TEXTURE_PREFIX + texture + ".png"))) as image:
        rgba = image.convert("RGBA")
        width, height = rgba.size
        if height > width:  # animation strip: first frame
            rgba = rgba.crop((0, 0, width, width))
        if rgba.size != (TEXTURE_SIZE, TEXTURE_SIZE):
            rgba = rgba.resize((TEXTURE_SIZE, TEXTURE_SIZE), Image.NEAREST)
        array = np.asarray(rgba, dtype=np.uint8).copy()
    tint = _tint_for(texture)
    if tint is not None:
        array[..., :3] = np.clip(array[..., :3].astype(np.float32) * np.array(tint), 0, 255).astype(np.uint8)
    return array


def _load_layer(jar: zipfile.ZipFile, texture: str, available: set[str]) -> np.ndarray:
    layer = _decode(jar, texture)
    overlay = texture + "_overlay"
    if overlay in available:  # grass block sides: the tinted fringe over the dirt
        top = _decode(jar, overlay).astype(np.float32)
        alpha = top[..., 3:4] / 255.0
        layer[..., :3] = (layer[..., :3] * (1 - alpha) + top[..., :3] * alpha).astype(np.uint8)
    return layer


def build_texture_atlas(vocab: Sequence[str], jar_path: str | Path) -> TextureAtlas:
    with zipfile.ZipFile(jar_path) as jar:
        available = {
            name[len(TEXTURE_PREFIX):-4] for name in jar.namelist()
            if name.startswith(TEXTURE_PREFIX) and name.endswith(".png") and "/" not in name[len(TEXTURE_PREFIX):]
        }
        layer_of: dict[str, int] = {}
        layers = [np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 4), dtype=np.uint8), missing_texture()]
        face_layers = np.zeros((len(vocab), 3), dtype=np.uint16)
        sources: list[str] = []
        for i, kind in enumerate(vocab):
            if str(kind) in NO_TEXTURE:
                sources.append("")
                continue
            faces = resolve_faces(str(kind), available)
            if faces is None:
                face_layers[i] = MISSING_LAYER
                sources.append(MISSING_SOURCE)
                continue
            for face, texture in enumerate(faces):
                if texture not in layer_of:
                    try:
                        layers.append(_load_layer(jar, texture, available))
                    except Exception:  # noqa: BLE001 - a broken texture shows as missing
                        layer_of[texture] = MISSING_LAYER
                        face_layers[i, face] = MISSING_LAYER
                        continue
                    layer_of[texture] = len(layers) - 1
                face_layers[i, face] = layer_of[texture]
            sources.append(faces[1])
    return TextureAtlas(np.stack(layers), face_layers, sources, str(jar_path))


def default_cache_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    return Path(base) / "mcwiz" / "voxel_viewer"


def load_texture_atlas(
    vocab: Sequence[str], jar_path: str | Path | None = None, cache_dir: str | Path | None = None,
) -> TextureAtlas | None:
    """The atlas for `vocab`, from the cache when the jar and vocabulary are unchanged; None without a jar."""
    jar = Path(jar_path) if jar_path else find_minecraft_jar()
    if jar is None or not jar.is_file():
        return None
    stat = jar.stat()
    key = hashlib.sha1(
        json.dumps([CACHE_VERSION, str(jar), stat.st_size, int(stat.st_mtime), list(map(str, vocab))]).encode()
    ).hexdigest()[:16]
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    path = cache / f"atlas_{key}.npz"
    if path.is_file():
        try:
            with np.load(path) as data:
                return TextureAtlas(data["layers"], data["face_layers"], [str(s) for s in data["sources"]], str(jar))
        except Exception:  # noqa: BLE001 - rebuild a broken cache
            pass
    atlas = build_texture_atlas(vocab, jar)
    try:
        cache.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, layers=atlas.layers, face_layers=atlas.face_layers, sources=np.array(atlas.sources))
    except OSError:
        pass
    return atlas


@dataclass
class BitmapFont:
    """The game's ASCII font: a 128 x 128 RGBA sheet of 16 x 16 glyphs of 8 pixels, and the width of each glyph."""

    sheet: np.ndarray  # (128, 128, 4) uint8
    widths: np.ndarray  # (256,) int, pixels of ink per glyph

    CELL = 8


def load_minecraft_font(jar_path: str | Path | None = None) -> BitmapFont | None:
    from PIL import Image

    jar = Path(jar_path) if jar_path else find_minecraft_jar()
    if jar is None or not jar.is_file():
        return None
    with zipfile.ZipFile(jar) as archive:
        if FONT_PATH not in archive.namelist():
            return None
        with Image.open(io.BytesIO(archive.read(FONT_PATH))) as image:
            sheet = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    cell = sheet.shape[0] // 16
    widths = np.zeros(256, dtype=np.int32)
    for code in range(256):
        row, col = divmod(code, 16)
        ink = sheet[row * cell:(row + 1) * cell, col * cell:(col + 1) * cell, 3].any(axis=0)
        widths[code] = int(np.nonzero(ink)[0].max()) + 1 if ink.any() else 0
    widths[ord(" ")] = 3
    return BitmapFont(sheet, widths)
