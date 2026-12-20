from __future__ import annotations

import json
import os
import struct
import warnings
import zlib
from io import BytesIO
from pathlib import Path
from typing import Iterable

import nbtlib
import numpy as np
import torch
from scipy import ndimage

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.bev_features import (
    BEVFeatureExtractor,
    feature_config_for,
    feature_names_for_version,
    feature_version_of,
)
from mcwiz_data.detection.scanner import merge_detections
from mcwiz_data.detection.seg_model import BEVUNet
from mcwiz_data.io.unified import BlockState
from mcwiz_data.io.anvil import default_states, overworld_region_dir, palette_entry_state


SECTION_SIZE = 16
CHUNKS_PER_REGION = 32
REGION_SIZE = SECTION_SIZE * CHUNKS_PER_REGION
_FAST_ANVIL_WARNED = False
# Palette entry forms the Rust loader must read: 2 means the `id`/`properties` and string forms of 26.3.
FAST_ANVIL_PALETTE_FORMS = 2


class BEVWorldScanner:
    """Scan a world with the detector-v2 BEV segmentation model.

    This scanner turns X/Y/Z voxel tiles into X/Z feature maps, runs a 2D
    segmentation model, and converts connected mask components into the same
    detections.json format used by the existing Fabric visualizer.
    """

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path,
        palette_path: str | Path,
        device: str = "auto",
        threshold: float = 0.5,
        min_area: int = 16,
        min_volume: int = 30,
        x_stride: int | None = None,
        z_stride: int | None = None,
        y_stride: int | None = None,
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.threshold = threshold
        self.min_area = min_area
        self.min_volume = min_volume

        self.config = json.loads(Path(config_path).read_text())
        self.tile_shape = tuple(int(v) for v in self.config.get("tile_shape", [64, 64, 64]))
        if len(self.tile_shape) != 3:
            raise ValueError(f"tile_shape must have 3 dimensions, got {self.tile_shape}")

        in_channels = int(self.config.get("in_channels", len(self.config.get("feature_names", []))))
        base_channels = int(self.config.get("base_channels", 32))
        if in_channels <= 0:
            raise ValueError("BEV model config must include in_channels or feature_names")
        if self.config.get("structure_channel"):
            raise ValueError(
                "This model takes the boxes of generated structures as an input channel, which "
                "BEVWorldScanner cannot provide. Run it with export-bev-proposals instead."
            )
        expected = len(feature_names_for_version(feature_version_of(self.config)))
        if in_channels != expected:
            raise ValueError(
                "BEVWorldScanner serves target-world BEV models with "
                f"{expected} input channels for this feature version, but this model config expects {in_channels}. "
                "Train paired/reviewed data with feature_mode='target' or use a scanner that can provide clean-world inputs."
            )

        self.model = BEVUNet(
            in_channels=in_channels,
            base_channels=base_channels,
            norm=self.config.get("norm", "batch"),
        )
        self.model.load_state_dict(_load_state_dict(model_path, device))
        self.model.to(device)
        self.model.eval()

        self.palette = BlockPalette.load(palette_path)
        self.air_id = self.palette.get_or_add(BlockState("minecraft:air"))
        self.extractor = BEVFeatureExtractor.from_palette(self.palette, config=feature_config_for(self.config))

        tile_x, tile_y, tile_z = self.tile_shape
        self.x_stride = x_stride or tile_x
        self.z_stride = z_stride or tile_z
        self.y_stride = y_stride or max(SECTION_SIZE, tile_y // 2)

        self._validate_strides()

    def scan_world(
        self,
        world_dir: str | Path,
        output_path: str | Path,
        y_min: int = -64,
        y_max: int = 320,
        gap_tolerance: int = 5,
        max_regions: int | None = None,
    ) -> list[dict]:
        world_dir = Path(world_dir)
        region_dir = overworld_region_dir(world_dir)
        region_files = sorted(region_dir.glob("*.mca"))
        if max_regions is not None:
            region_files = region_files[:max_regions]

        print(f"BEV scanning {len(region_files)} regions...")
        all_detections: list[dict] = []
        scanned_regions = 0

        try:
            for i, region_file in enumerate(region_files):
                region_x, region_z = _region_coords(region_file)
                print(f"  [{i + 1}/{len(region_files)}] {region_file.name}... ", end="", flush=True)
                chunks = load_region_sections(region_file, self.palette)
                self.extractor = BEVFeatureExtractor.from_palette(self.palette, config=feature_config_for(self.config))
                detections = self._scan_region(chunks, region_x, region_z, y_min, y_max)
                all_detections.extend(detections)
                scanned_regions += 1
                print(f"{len(detections)} raw detections")
        except KeyboardInterrupt:
            print(f"\nStopped early. Scanned {scanned_regions}/{len(region_files)} regions.")

        structures = merge_detections(all_detections, gap_tolerance=gap_tolerance)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps({
            "version": 3,
            "architecture": "bev_unet",
            "prediction_stitching": "region_y_window_mean",
            "threshold": self.threshold,
            "min_area": self.min_area,
            "min_volume": self.min_volume,
            "tile_shape": list(self.tile_shape),
            "x_stride": self.x_stride,
            "z_stride": self.z_stride,
            "y_stride": self.y_stride,
            "y_min": y_min,
            "y_max": y_max,
            "regions_scanned": scanned_regions,
            "regions_total": len(region_files),
            "raw_fragments": len(all_detections),
            "detections": structures,
        }, indent=2))

        print(f"Raw fragments: {len(all_detections)}")
        print(f"Structures after merge: {len(structures)}")
        print(f"Saved to {output_path}")
        return structures

    def _scan_region(
        self,
        chunks: dict[tuple[int, int], dict[int, np.ndarray]],
        region_x: int,
        region_z: int,
        y_min: int,
        y_max: int,
    ) -> list[dict]:
        tile_x, tile_y, tile_z = self.tile_shape
        detections: list[dict] = []

        y_starts = _window_starts(y_min, y_max, tile_y, self.y_stride)
        x_starts = _window_starts(0, REGION_SIZE, tile_x, self.x_stride)
        z_starts = _window_starts(0, REGION_SIZE, tile_z, self.z_stride)
        world_x = region_x * REGION_SIZE
        world_z = region_z * REGION_SIZE

        for y_start in y_starts:
            prob_sum = np.zeros((REGION_SIZE, REGION_SIZE), dtype=np.float32)
            prob_weight = np.zeros((REGION_SIZE, REGION_SIZE), dtype=np.float32)

            for local_x in x_starts:
                for local_z in z_starts:
                    volume = assemble_tile(
                        chunks=chunks,
                        local_x=local_x,
                        y_start=y_start,
                        local_z=local_z,
                        tile_shape=self.tile_shape,
                        air_id=self.air_id,
                    )
                    if not np.any(volume != self.air_id):
                        continue
                    probs = self._predict_volume(volume, y_start)
                    accumulate_probability_tile(prob_sum, prob_weight, probs, local_x, local_z)

            if not prob_weight.any():
                continue

            probs = finalize_probability_map(prob_sum, prob_weight)
            volume = assemble_tile(
                chunks=chunks,
                local_x=0,
                y_start=y_start,
                local_z=0,
                tile_shape=(REGION_SIZE, tile_y, REGION_SIZE),
                air_id=self.air_id,
            )
            detections.extend(detections_from_probability(
                probs=probs,
                volume=volume,
                world_x=world_x,
                y_start=y_start,
                world_z=world_z,
                threshold=self.threshold,
                min_area=self.min_area,
                min_volume=self.min_volume,
                air_id=self.air_id,
            ))
        return detections

    def _predict_volume(self, volume: np.ndarray, y_offset: int) -> np.ndarray:
        features = self.extractor.extract(volume, y_offset=y_offset)
        tensor = torch.from_numpy(features).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.sigmoid(logits).squeeze(0).squeeze(0)
        return probs.cpu().numpy().astype(np.float32)

    def _validate_strides(self) -> None:
        tile_x, tile_y, tile_z = self.tile_shape
        for name, value in [("tile_x", tile_x), ("tile_y", tile_y), ("tile_z", tile_z)]:
            if value <= 0 or value % SECTION_SIZE != 0:
                raise ValueError(f"{name} must be a positive multiple of {SECTION_SIZE}, got {value}")
        for name, value in [("tile_x", tile_x), ("tile_z", tile_z)]:
            if value > REGION_SIZE:
                raise ValueError(f"{name} must fit inside one region ({REGION_SIZE}), got {value}")
        for name, value in [("x_stride", self.x_stride), ("z_stride", self.z_stride), ("y_stride", self.y_stride)]:
            if value <= 0 or value % SECTION_SIZE != 0:
                raise ValueError(f"{name} must be a positive multiple of {SECTION_SIZE}, got {value}")


def detections_from_probability(
    probs: np.ndarray,
    volume: np.ndarray,
    world_x: int,
    y_start: int,
    world_z: int,
    threshold: float,
    min_area: int,
    min_volume: int,
    air_id: int = 0,
) -> list[dict]:
    """Convert a BEV probability mask into detection boxes."""
    mask = np.asarray(probs) >= threshold
    if not mask.any():
        return []

    labeled, num_features = ndimage.label(mask)
    detections: list[dict] = []
    solid = volume != air_id

    for label_id in range(1, num_features + 1):
        component = labeled == label_id
        area = int(component.sum())
        if area < min_area:
            continue

        xz_coords = np.argwhere(component)
        local_x_min = int(xz_coords[:, 0].min())
        local_x_max = int(xz_coords[:, 0].max())
        local_z_min = int(xz_coords[:, 1].min())
        local_z_max = int(xz_coords[:, 1].max())

        component_solid = solid & component[:, None, :]
        if component_solid.any():
            solid_coords = np.argwhere(component_solid)
            local_y_min = int(solid_coords[:, 1].min())
            local_y_max = int(solid_coords[:, 1].max())
            volume_score = int(component_solid.sum())
        else:
            local_y_min = 0
            local_y_max = volume.shape[1] - 1
            volume_score = area

        if volume_score < min_volume:
            continue

        component_probs = probs[component]
        detections.append({
            "min": [world_x + local_x_min, y_start + local_y_min, world_z + local_z_min],
            "max": [world_x + local_x_max, y_start + local_y_max, world_z + local_z_max],
            "volume": volume_score,
            "area": area,
            "mean_score": round(float(component_probs.mean()), 3),
            "max_score": round(float(component_probs.max()), 3),
        })

    detections.sort(key=lambda d: d["mean_score"], reverse=True)
    return detections


def accumulate_probability_tile(
    prob_sum: np.ndarray,
    prob_weight: np.ndarray,
    probs: np.ndarray,
    local_x: int,
    local_z: int,
) -> None:
    """Add one tile prediction to a larger X/Z probability accumulator."""
    probs = np.asarray(probs, dtype=np.float32)
    if probs.ndim != 2:
        raise ValueError(f"probs must be a 2D X/Z map, got shape {probs.shape}")
    if prob_sum.shape != prob_weight.shape:
        raise ValueError(f"Accumulator shapes differ: {prob_sum.shape} vs {prob_weight.shape}")

    x_size, z_size = probs.shape
    x_end = local_x + x_size
    z_end = local_z + z_size
    if local_x < 0 or local_z < 0 or x_end > prob_sum.shape[0] or z_end > prob_sum.shape[1]:
        raise ValueError(
            f"Tile at ({local_x}, {local_z}) with shape {probs.shape} "
            f"does not fit accumulator shape {prob_sum.shape}"
        )

    region = np.s_[local_x:x_end, local_z:z_end]
    prob_sum[region] += probs
    prob_weight[region] += 1.0


def finalize_probability_map(prob_sum: np.ndarray, prob_weight: np.ndarray) -> np.ndarray:
    """Return the mean stitched probability map from accumulated tile predictions."""
    if prob_sum.shape != prob_weight.shape:
        raise ValueError(f"Accumulator shapes differ: {prob_sum.shape} vs {prob_weight.shape}")

    probs = np.zeros(prob_sum.shape, dtype=np.float32)
    valid = prob_weight > 0
    probs[valid] = prob_sum[valid] / prob_weight[valid]
    return probs


def _load_state_dict(model_path: str | Path, device: str):
    try:
        return torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(model_path, map_location=device)


def assemble_tile(
    chunks: dict[tuple[int, int], dict[int, np.ndarray]],
    local_x: int,
    y_start: int,
    local_z: int,
    tile_shape: tuple[int, int, int],
    air_id: int = 0,
) -> np.ndarray:
    """Assemble an `(X, Y, Z)` voxel tile from parsed region chunk sections."""
    tile_x, tile_y, tile_z = tile_shape
    volume = np.full(tile_shape, air_id, dtype=np.int32)

    x_end = local_x + tile_x
    y_end = y_start + tile_y
    z_end = local_z + tile_z

    chunk_x0 = local_x // SECTION_SIZE
    chunk_x1 = (x_end - 1) // SECTION_SIZE
    chunk_z0 = local_z // SECTION_SIZE
    chunk_z1 = (z_end - 1) // SECTION_SIZE
    section_y0 = y_start // SECTION_SIZE
    section_y1 = (y_end - 1) // SECTION_SIZE

    for cx in range(chunk_x0, chunk_x1 + 1):
        for cz in range(chunk_z0, chunk_z1 + 1):
            sections = chunks.get((cx, cz))
            if not sections:
                continue

            chunk_world_x = cx * SECTION_SIZE
            chunk_world_z = cz * SECTION_SIZE
            src_x0 = max(local_x, chunk_world_x)
            src_x1 = min(x_end, chunk_world_x + SECTION_SIZE)
            src_z0 = max(local_z, chunk_world_z)
            src_z1 = min(z_end, chunk_world_z + SECTION_SIZE)

            for sy in range(section_y0, section_y1 + 1):
                section = sections.get(sy)
                if section is None:
                    continue

                section_world_y = sy * SECTION_SIZE
                src_y0 = max(y_start, section_world_y)
                src_y1 = min(y_end, section_world_y + SECTION_SIZE)

                dst_x = slice(src_x0 - local_x, src_x1 - local_x)
                dst_y = slice(src_y0 - y_start, src_y1 - y_start)
                dst_z = slice(src_z0 - local_z, src_z1 - local_z)
                sec_x = slice(src_x0 - chunk_world_x, src_x1 - chunk_world_x)
                sec_y = slice(src_y0 - section_world_y, src_y1 - section_world_y)
                sec_z = slice(src_z0 - chunk_world_z, src_z1 - chunk_world_z)

                volume[dst_x, dst_y, dst_z] = section[sec_x, sec_y, sec_z]

    return volume


def load_region_sections(region_path: str | Path, palette: BlockPalette) -> dict[tuple[int, int], dict[int, np.ndarray]]:
    """Parse one Anvil region into chunk section arrays.

    Uses the optional Rust accelerator when installed. The pure-Python parser
    remains the compatibility fallback.
    """
    if os.environ.get("MCWIZ_DISABLE_FAST_ANVIL") != "1":
        fast = _load_region_sections_fast(region_path, palette)
        if fast is not None:
            return fast
    return _load_region_sections_python(region_path, palette)


def _load_region_sections_fast(
    region_path: str | Path,
    palette: BlockPalette,
) -> dict[tuple[int, int], dict[int, np.ndarray]] | None:
    global _FAST_ANVIL_WARNED
    try:
        import mcwiz_anvil  # type: ignore
    except Exception:
        return None

    if getattr(mcwiz_anvil, "PALETTE_FORMS", 1) < FAST_ANVIL_PALETTE_FORMS:
        # A build from before 26.3 support reads every block of a 26.3 chunk as air, silently.
        if not _FAST_ANVIL_WARNED:
            warnings.warn(
                "mcwiz_anvil was built before Minecraft 26.3 support; using the slow Python Anvil loader. "
                "Rebuild it with `maturin develop --release` in data-pipeline/rust/mcwiz-anvil.",
                RuntimeWarning,
                stacklevel=2,
            )
            _FAST_ANVIL_WARNED = True
        return None

    try:
        chunks, new_keys = mcwiz_anvil.load_region_sections(
            str(region_path),
            dict(palette.block_to_id),
            bool(palette.group_variants),
            default_states(),
        )
        for key in new_keys:
            if key not in palette.block_to_id:
                idx = len(palette.block_to_id)
                palette.block_to_id[key] = idx
                palette.id_to_block[idx] = key
        return chunks
    except Exception as exc:
        if not _FAST_ANVIL_WARNED:
            warnings.warn(
                f"mcwiz_anvil failed; falling back to Python Anvil loader: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            _FAST_ANVIL_WARNED = True
        return None


def _load_region_sections_python(region_path: str | Path, palette: BlockPalette) -> dict[tuple[int, int], dict[int, np.ndarray]]:
    """Parse one Anvil region into chunk section arrays."""
    region_path = Path(region_path)
    data = region_path.read_bytes()
    chunks: dict[tuple[int, int], dict[int, np.ndarray]] = {}

    for cx in range(CHUNKS_PER_REGION):
        for cz in range(CHUNKS_PER_REGION):
            header_offset = 4 * (cx + cz * CHUNKS_PER_REGION)
            raw = struct.unpack_from(">I", data, header_offset)[0]
            if raw == 0:
                continue

            sector_offset = (raw >> 8) * 4096
            if sector_offset + 5 > len(data):
                continue

            length = struct.unpack_from(">I", data, sector_offset)[0]
            compression = data[sector_offset + 4]
            chunk_data = data[sector_offset + 5: sector_offset + 4 + length]

            if compression != 2:
                continue

            try:
                decompressed = zlib.decompress(chunk_data)
                nbt = nbtlib.File.parse(BytesIO(decompressed))
                sections = parse_chunk_sections(nbt, palette)
                if sections:
                    chunks[(cx, cz)] = sections
            except Exception:
                continue

    return chunks


def load_region_chunk_subset(
    region_path: str | Path,
    palette: BlockPalette,
    chunk_coords: Iterable[tuple[int, int]],
) -> dict[tuple[int, int], dict[int, np.ndarray]]:
    """Parse only the requested `(cx, cz)` chunks from one Anvil `.mca` file.

    Reads only the 4 KiB location header and the specific chunk sectors needed,
    avoiding full-region decompression when fetching border margin chunks from
    neighbouring regions.
    """
    region_path = Path(region_path)
    if not region_path.exists():
        return {}
    coords = sorted({
        (int(cx), int(cz))
        for cx, cz in chunk_coords
        if 0 <= int(cx) < CHUNKS_PER_REGION and 0 <= int(cz) < CHUNKS_PER_REGION
    })
    if not coords:
        return {}
    size = region_path.stat().st_size
    if size < 4096:
        return {}

    chunks: dict[tuple[int, int], dict[int, np.ndarray]] = {}
    with region_path.open("rb") as handle:
        header = handle.read(4096)
        if len(header) < 4096:
            return {}
        for cx, cz in coords:
            raw = struct.unpack_from(">I", header, 4 * (cx + cz * CHUNKS_PER_REGION))[0]
            if raw == 0:
                continue
            sector_offset = (raw >> 8) * 4096
            if sector_offset + 5 > size:
                continue
            handle.seek(sector_offset)
            chunk_hdr = handle.read(5)
            if len(chunk_hdr) < 5:
                continue
            length = struct.unpack_from(">I", chunk_hdr, 0)[0]
            compression = chunk_hdr[4]
            if compression != 2 or length <= 1 or sector_offset + 4 + length > size:
                continue
            chunk_data = handle.read(length - 1)
            try:
                decompressed = zlib.decompress(chunk_data)
                nbt = nbtlib.File.parse(BytesIO(decompressed))
                sections = parse_chunk_sections(nbt, palette)
                if sections:
                    chunks[(cx, cz)] = sections
            except Exception:
                continue
    return chunks


def parse_chunk_sections(nbt: nbtlib.File, palette: BlockPalette) -> dict[int, np.ndarray]:
    root = nbt
    if "" in root:
        root = root[""]

    sections: dict[int, np.ndarray] = {}
    for section in root.get("sections", []):
        y = int(section.get("Y", 0))
        block_states = section.get("block_states", {})
        palette_nbt = block_states.get("palette", [])
        if not palette_nbt:
            continue

        local_palette = [palette.get_or_add(palette_entry_state(entry)) for entry in palette_nbt]

        if len(local_palette) == 1:
            blocks = np.full((SECTION_SIZE, SECTION_SIZE, SECTION_SIZE), local_palette[0], dtype=np.int32)
        else:
            blocks = unpack_section(block_states.get("data", []), local_palette)
        sections[y] = blocks
    return sections


def unpack_section(packed_data: list, local_palette: list[int]) -> np.ndarray:
    total = SECTION_SIZE ** 3
    bits_per_block = max(4, (len(local_palette) - 1).bit_length())
    mask = (1 << bits_per_block) - 1
    longs = [int(v) for v in packed_data]
    unsigned = [(v + (1 << 64) if v < 0 else v) for v in longs]

    blocks = np.zeros(total, dtype=np.int32)
    entries_per_long = 64 // bits_per_block
    idx = 0
    for long_val in unsigned:
        for entry in range(entries_per_long):
            if idx >= total:
                break
            local_idx = (long_val >> (entry * bits_per_block)) & mask
            if local_idx < len(local_palette):
                blocks[idx] = local_palette[int(local_idx)]
            idx += 1
    # Minecraft stores section block states in flat order: (y * 16 + z) * 16 + x.
    # The detector pipeline uses (X, Y, Z), so reshape as (Y, Z, X) then transpose.
    return blocks.reshape((SECTION_SIZE, SECTION_SIZE, SECTION_SIZE)).transpose(2, 0, 1).copy()


def _region_coords(region_path: Path) -> tuple[int, int]:
    parts = region_path.stem.split(".")
    return int(parts[1]), int(parts[2])


def _window_starts(y_min: int, y_max: int, window: int, stride: int) -> list[int]:
    y_min = _floor_to_section(y_min)
    y_max = _ceil_to_section(y_max)
    if y_max <= y_min:
        return [y_min]

    starts = list(range(y_min, max(y_min, y_max - window) + 1, stride))
    final = y_max - window
    if final > starts[-1]:
        starts.append(final)
    return sorted(set(starts))


def _floor_to_section(value: int) -> int:
    return (value // SECTION_SIZE) * SECTION_SIZE


def _ceil_to_section(value: int) -> int:
    return ((value + SECTION_SIZE - 1) // SECTION_SIZE) * SECTION_SIZE
