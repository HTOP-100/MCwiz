from __future__ import annotations

import json
import struct
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np
import nbtlib
import torch

from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.detection.model import TerrainAutoencoder
from mcwiz_data.detection.terrain_sampler import SECTION_SIZE, CHUNKS_PER_REGION


def merge_detections(detections: list[dict], gap_tolerance: int = 3) -> list[dict]:
    """Merge overlapping/adjacent detection fragments into structure-level bounding boxes.

    Uses union-find with spatial bucketing for performance on large detection sets.
    """
    if not detections:
        return []

    n = len(detections)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    # Spatial bucketing: group fragments by coarse grid cell (64-block cells)
    bucket_size = 64
    buckets: dict[tuple, list[int]] = {}
    for i, d in enumerate(detections):
        # A detection can span multiple bucket cells
        min_bx = d["min"][0] // bucket_size - 1
        max_bx = d["max"][0] // bucket_size + 1
        min_bz = d["min"][2] // bucket_size - 1
        max_bz = d["max"][2] // bucket_size + 1
        for bx in range(min_bx, max_bx + 1):
            for bz in range(min_bz, max_bz + 1):
                key = (bx, bz)
                if key not in buckets:
                    buckets[key] = []
                buckets[key].append(i)

    # Only compare fragments within the same or adjacent buckets
    for cell_indices in buckets.values():
        for ii in range(len(cell_indices)):
            for jj in range(ii + 1, len(cell_indices)):
                i, j = cell_indices[ii], cell_indices[jj]
                if find(i) == find(j):
                    continue
                if _boxes_overlap_raw(detections[i], detections[j], gap_tolerance):
                    union(i, j)

    # Group by root and merge
    groups: dict[int, list[int]] = {}
    for i in range(n):
        root = find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(i)

    results = []
    for indices in groups.values():
        min_pos = [min(detections[i]["min"][d] for i in indices) for d in range(3)]
        max_pos = [max(detections[i]["max"][d] for i in indices) for d in range(3)]
        total_volume = sum(detections[i]["volume"] for i in indices)
        score_sum = sum(detections[i]["mean_score"] * detections[i]["volume"] for i in indices)
        max_score = max(detections[i]["max_score"] for i in indices)

        results.append({
            "min": min_pos,
            "max": max_pos,
            "volume": total_volume,
            "mean_score": round(score_sum / max(total_volume, 1), 3),
            "max_score": round(max_score, 3),
        })

    results.sort(key=lambda x: x["volume"], reverse=True)
    return results


def _boxes_overlap_raw(a: dict, b: dict, gap: int) -> bool:
    for dim in range(3):
        if a["max"][dim] + gap < b["min"][dim]:
            return False
        if b["max"][dim] + gap < a["min"][dim]:
            return False
    return True


class WorldScanner:
    """Scans a Minecraft world and detects player-built structures.

    Combines two detection layers:
    - Local neural model (per-voxel anomaly, Y+biome conditioned)
    - Statistical biome baselines (per-chunk frequency divergence)
    """

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path,
        palette_path: str | Path,
        baselines_path: str | Path | None = None,
        device: str = "auto",
        threshold: float = 2.0,
        stat_threshold: float = 0.1,
        min_volume: int = 30,
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.threshold = threshold
        self.stat_threshold = stat_threshold
        self.min_volume = min_volume

        config = json.loads(Path(config_path).read_text())
        self.model = TerrainAutoencoder(
            vocab_size=config["vocab_size"],
            embed_dim=config["embed_dim"],
            latent_dim=config["latent_dim"],
            num_biomes=config.get("num_biomes", 64),
        )
        self.model.load_state_dict(_load_state_dict(model_path, device))
        self.model.to(device)
        self.model.eval()

        self.palette = BlockPalette.load(palette_path)
        self.vocab_size = config["vocab_size"]

        # Load biome map for consistent indexing
        palette_dir = Path(palette_path).parent
        biome_map_path = palette_dir / "biome_map.json"
        self.biome_map: dict[str, int] = {}
        if biome_map_path.exists():
            self.biome_map = json.loads(biome_map_path.read_text())

        # Statistical layer (optional)
        self.stat_model = None
        if baselines_path and Path(baselines_path).exists():
            from mcwiz_data.detection.statistical import BiomeBaselineModel
            self.stat_model = BiomeBaselineModel.load(baselines_path)
            print(f"Loaded statistical baselines ({len(self.stat_model.baselines)} biomes)")

    def scan_world(self, world_dir: str | Path, output_path: str | Path, gap_tolerance: int = 5) -> list[dict]:
        world_dir = Path(world_dir)
        region_dir = world_dir / "region"
        region_files = sorted(region_dir.glob("*.mca"))

        print(f"Scanning {len(region_files)} regions... (Ctrl+C to stop and save partial results)")
        all_detections = []
        scanned_regions = 0

        try:
            for i, region_file in enumerate(region_files):
                parts = region_file.stem.split(".")
                region_x, region_z = int(parts[1]), int(parts[2])

                print(f"  [{i+1}/{len(region_files)}] {region_file.name}... ", end="", flush=True)

                detections = self._scan_region(region_file, region_x, region_z)
                all_detections.extend(detections)
                scanned_regions += 1
                print(f"{len(detections)} detections")
        except KeyboardInterrupt:
            print(f"\n\nStopped early. Scanned {scanned_regions}/{len(region_files)} regions.")

        if not all_detections:
            print("No detections found.")
            return []

        print(f"\nRaw fragments: {len(all_detections)}")
        print("Merging adjacent detections into structures...", end=" ", flush=True)

        structures = merge_detections(all_detections, gap_tolerance=gap_tolerance)
        print(f"{len(structures)} structures found")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps({
            "version": 2,
            "threshold": self.threshold,
            "min_volume": self.min_volume,
            "regions_scanned": scanned_regions,
            "regions_total": len(region_files),
            "raw_fragments": len(all_detections),
            "detections": structures,
        }, indent=2))

        print(f"Saved to {output_path}")
        return structures

    def _scan_region(self, region_path: Path, region_x: int, region_z: int) -> list[dict]:
        """Scan all chunks in a region, return detections with world coords."""
        from scipy import ndimage

        data = region_path.read_bytes()
        detections = []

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
                    chunk_detections = self._scan_chunk(nbt, region_x, region_z, cx, cz)
                    detections.extend(chunk_detections)
                except Exception:
                    continue

        return detections

    def _scan_chunk(self, nbt: nbtlib.File, region_x: int, region_z: int, cx: int, cz: int) -> list[dict]:
        """Scan a single chunk, return detections with world coordinates."""
        from mcwiz_data.io.unified import BlockState
        from scipy import ndimage

        root = nbt
        if "" in root:
            root = root[""]

        sections_nbt = root.get("sections", [])
        if not sections_nbt:
            return []

        # Extract biome
        biome_id = self._extract_biome_id(root)

        # Parse sections into a vertical column
        section_blocks: dict[int, np.ndarray] = {}
        for section in sections_nbt:
            y = int(section.get("Y", 0))
            block_states = section.get("block_states", {})
            palette_nbt = block_states.get("palette", [])
            if not palette_nbt:
                continue

            local_palette = []
            for entry in palette_nbt:
                name = str(entry.get("Name", "minecraft:air"))
                props = {}
                if "Properties" in entry:
                    for k, v in entry["Properties"].items():
                        props[k] = str(v)
                bs = BlockState(name=name, properties=props)
                local_palette.append(self.palette.get_or_add(bs))

            if len(local_palette) == 1:
                blocks = np.full((16, 16, 16), local_palette[0], dtype=np.int32)
            else:
                packed = block_states.get("data", [])
                blocks = self._unpack_section(packed, local_palette)

            section_blocks[y] = blocks

        if not section_blocks:
            return []

        detections = []
        sorted_ys = sorted(section_blocks.keys())

        for i in range(len(sorted_ys) - 1):
            y0, y1 = sorted_ys[i], sorted_ys[i + 1]
            if y1 != y0 + 1:
                continue

            cube = np.zeros((16, 32, 16), dtype=np.int32)
            cube[:, :16, :] = section_blocks[y0]
            cube[:, 16:, :] = section_blocks[y1]

            abs_y = y0 * 16  # absolute Y in blocks

            # Neural model scoring (V2: Y + biome conditioned)
            cube_clamped = np.clip(cube, 0, self.vocab_size - 1)
            tensor = torch.from_numpy(cube_clamped).long().unsqueeze(0).to(self.device)
            y_tensor = torch.tensor([abs_y], dtype=torch.long, device=self.device)
            biome_tensor = torch.tensor([biome_id], dtype=torch.long, device=self.device)

            scores = self.model.anomaly_score(tensor, y_tensor, biome_tensor).squeeze(0).cpu().numpy()

            # Statistical layer boost: if chunk diverges from biome baseline,
            # lower the effective threshold (makes detection more sensitive)
            effective_threshold = self.threshold
            if self.stat_model is not None:
                stat_score = self.stat_model.score_chunk(cube, abs_y, biome_id)
                if stat_score > self.stat_threshold:
                    # Boost sensitivity proportional to statistical anomaly
                    effective_threshold *= max(0.5, 1.0 - stat_score)

            mask = scores > effective_threshold
            if not mask.any():
                continue

            labeled, num_features = ndimage.label(mask)

            world_x = (region_x * 32 + cx) * 16
            world_z = (region_z * 32 + cz) * 16
            world_y = abs_y

            for label_id in range(1, num_features + 1):
                component = labeled == label_id
                volume = int(component.sum())
                if volume < self.min_volume:
                    continue

                coords = np.argwhere(component)
                local_min = coords.min(axis=0)
                local_max = coords.max(axis=0)
                component_scores = scores[component]

                detections.append({
                    "min": [world_x + int(local_min[0]), world_y + int(local_min[1]), world_z + int(local_min[2])],
                    "max": [world_x + int(local_max[0]), world_y + int(local_max[1]), world_z + int(local_max[2])],
                    "volume": volume,
                    "mean_score": round(float(component_scores.mean()), 3),
                    "max_score": round(float(component_scores.max()), 3),
                })

        return detections

    def _extract_biome_id(self, root) -> int:
        """Get biome index from chunk NBT, consistent with training biome map."""
        sections_nbt = root.get("sections", [])
        for section in sections_nbt:
            biomes = section.get("biomes", {})
            palette = biomes.get("palette", [])
            if palette:
                biome_name = str(palette[0])
                if biome_name in self.biome_map:
                    return self.biome_map[biome_name]
                # Unknown biome — assign new index (won't match training, scores higher)
                new_id = len(self.biome_map)
                self.biome_map[biome_name] = new_id
                return new_id
        return 0

    def _unpack_section(self, packed_data: list, local_palette: list[int]) -> np.ndarray:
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

        # Minecraft stores block states as (y * 16 + z) * 16 + x.
        # This scanner expects section arrays in (X, Y, Z) order.
        return blocks.reshape((SECTION_SIZE, SECTION_SIZE, SECTION_SIZE)).transpose(2, 0, 1).copy()


def _load_state_dict(model_path: str | Path, device: str):
    try:
        return torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(model_path, map_location=device)
