from __future__ import annotations

import json
import struct
import zlib
from io import BytesIO
from pathlib import Path
from typing import Optional

import nbtlib
import numpy as np

from mcwiz_data.convert.palette import BlockPalette


SECTION_SIZE = 16
CHUNKS_PER_REGION = 32


class TerrainSampler:
    """Extracts cubic samples from vanilla Minecraft world region files.

    Produces training data for the anomaly detection model by sampling
    natural terrain — the "full entropy" baseline.
    """

    def __init__(self, palette: Optional[BlockPalette] = None, cube_size: int = 32):
        self.palette = palette or BlockPalette(group_variants=True)
        self.cube_size = cube_size

    def sample_from_world(
        self,
        world_dir: str | Path,
        num_samples: int = 200,
        output_dir: Optional[str | Path] = None,
        seed: int = 42,
    ) -> list[np.ndarray]:
        world_dir = Path(world_dir)
        region_dir = world_dir / "region"

        if not region_dir.exists():
            raise FileNotFoundError(f"No region directory at {region_dir}")

        region_files = list(region_dir.glob("*.mca"))
        if not region_files:
            raise FileNotFoundError(f"No .mca files in {region_dir}")

        # Track processed regions to avoid rerun bias
        processed_log = Path(output_dir) / "processed_regions.json" if output_dir else None
        already_processed: set[str] = set()
        if processed_log and processed_log.exists():
            already_processed = set(json.loads(processed_log.read_text()))

        available_regions = [r for r in region_files if r.name not in already_processed]
        print(f"Found {len(region_files)} region files ({len(available_regions)} unprocessed)")

        if not available_regions:
            print("All regions already processed. Delete processed_regions.json to reset.")
            return []

        # Diagnostic: test parse on first available region
        print(f"Testing parse on: {available_regions[0].name}...")
        test_chunks = self._load_region_sections(available_regions[0], verbose=True)
        print(f"  Parsed {len(test_chunks)} chunks from test region")

        rng = np.random.default_rng(seed)
        samples = []
        newly_processed: list[str] = []

        # Shuffle available regions
        region_order = list(range(len(available_regions)))
        rng.shuffle(region_order)

        for region_idx in region_order:
            if len(samples) >= num_samples:
                break

            region_file = available_regions[region_idx]
            print(f"  Parsing {region_file.name}... ", end="", flush=True)
            chunks = self._load_region_sections(region_file)

            if not chunks:
                print("empty")
                newly_processed.append(region_file.name)
                continue

            # Extract multiple samples from this region
            samples_from_region = 0
            chunk_keys = list(chunks.keys())
            rng.shuffle(chunk_keys)

            for chunk_key in chunk_keys:
                if len(samples) >= num_samples:
                    break

                chunk_data = chunks[chunk_key]
                sample = self._extract_sample_from_chunk(
                    chunk_data["sections"], rng, biome_id=chunk_data["biome_id"]
                )
                if sample is not None:
                    samples.append(sample)
                    samples_from_region += 1

            print(f"{samples_from_region} samples (total: {len(samples)}/{num_samples})")
            newly_processed.append(region_file.name)

        print(f"Done: {len(samples)} samples from {len(newly_processed)} regions")

        # Save processed regions log
        if processed_log and output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            all_processed = sorted(already_processed | set(newly_processed))
            processed_log.write_text(json.dumps(all_processed, indent=2))

        if output_dir:
            self._save_samples(samples, Path(output_dir))

        return samples

    def _sample_cube_from_region(
        self, region_path: Path, rng: np.random.Generator
    ) -> Optional[dict]:
        """Extract one random cube from a region file."""
        chunks = self._load_region_sections(region_path)
        if not chunks:
            return None
        chunk_keys = list(chunks.keys())
        chunk_key = chunk_keys[rng.integers(len(chunk_keys))]
        chunk_data = chunks[chunk_key]
        return self._extract_sample_from_chunk(
            chunk_data["sections"], rng, biome_id=chunk_data["biome_id"]
        )

    def _extract_sample_from_chunk(self, sections: dict[int, np.ndarray], rng: np.random.Generator, biome_id: int = 0) -> Optional[dict]:
        """Extract one cube sample from pre-parsed chunk sections.

        Returns dict with 'blocks', 'y_offset', 'biome_id' or None.
        """
        if not sections:
            return None

        sections_needed = max(1, self.cube_size // SECTION_SIZE)
        available_ys = sorted(sections.keys())

        valid_starts = []
        for i in range(len(available_ys) - sections_needed + 1):
            consecutive = True
            for j in range(1, sections_needed):
                if available_ys[i + j] != available_ys[i] + j:
                    consecutive = False
                    break
            if consecutive:
                valid_starts.append(available_ys[i])

        if not valid_starts:
            return None

        start_section_y = valid_starts[rng.integers(len(valid_starts))]

        cube = np.zeros((SECTION_SIZE, self.cube_size, SECTION_SIZE), dtype=np.int32)
        for dy in range(sections_needed):
            section_y = start_section_y + dy
            if section_y in sections:
                section_blocks = sections[section_y]
                y_start = dy * SECTION_SIZE
                y_end = y_start + SECTION_SIZE
                cube[:, y_start:y_end, :] = section_blocks

        # Absolute Y in blocks (section_y * 16)
        abs_y = start_section_y * SECTION_SIZE

        return {
            "blocks": cube,
            "y_offset": abs_y,
            "biome_id": biome_id,
        }

        return cube

    def _load_region_sections(self, region_path: Path, verbose: bool = False) -> dict[tuple[int, int], dict]:
        """Load all chunk sections from a region file.

        Returns {(cx,cz): {"sections": {y: blocks}, "biome_id": int}}.
        """
        data = region_path.read_bytes()
        chunks = {}
        parse_errors = 0
        compression_skips = 0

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
                    compression_skips += 1
                    continue

                try:
                    decompressed = zlib.decompress(chunk_data)
                    nbt = nbtlib.File.parse(BytesIO(decompressed))
                    sections = self._parse_chunk_sections(nbt)
                    biome_id = self._extract_biome_id(nbt)
                    if sections:
                        chunks[(cx, cz)] = {"sections": sections, "biome_id": biome_id}
                except Exception as e:
                    parse_errors += 1
                    if verbose and parse_errors <= 3:
                        print(f"    Parse error at chunk ({cx},{cz}): {type(e).__name__}: {e}")
                    continue

        if verbose:
            print(f"    Region stats: {len(chunks)} ok, {parse_errors} errors, {compression_skips} non-zlib skipped")

        return chunks

    def _extract_biome_id(self, nbt: nbtlib.File) -> int:
        """Extract dominant biome ID from chunk. Returns index into biome palette."""
        root = nbt
        if "" in root:
            root = root[""]

        sections_nbt = root.get("sections", [])
        for section in sections_nbt:
            biomes = section.get("biomes", {})
            palette = biomes.get("palette", [])
            if palette:
                biome_name = str(palette[0])
                return self._get_biome_index(biome_name)
        return 0

    def _get_biome_index(self, biome_name: str) -> int:
        """Map biome name to a stable integer index."""
        if not hasattr(self, '_biome_map'):
            self._biome_map = {}
        if biome_name not in self._biome_map:
            self._biome_map[biome_name] = len(self._biome_map)
        return self._biome_map[biome_name]

    def _parse_chunk_sections(self, nbt: nbtlib.File) -> dict[int, np.ndarray]:
        """Parse chunk NBT into {section_y: 16x16x16 block array}."""
        sections = {}
        root = nbt

        if "" in root:
            root = root[""]

        sections_nbt = root.get("sections", [])

        for section in sections_nbt:
            y = int(section.get("Y", 0))
            block_states = section.get("block_states", {})

            palette_nbt = block_states.get("palette", [])
            if not palette_nbt:
                continue

            local_palette = []
            for entry in palette_nbt:
                name = str(entry.get("Name", "minecraft:air"))
                from mcwiz_data.io.unified import BlockState
                props = {}
                if "Properties" in entry:
                    for k, v in entry["Properties"].items():
                        props[k] = str(v)
                bs = BlockState(name=name, properties=props)
                local_palette.append(self.palette.get_or_add(bs))

            if len(local_palette) == 1:
                # Single-block section (all same block)
                blocks = np.full((SECTION_SIZE, SECTION_SIZE, SECTION_SIZE),
                                 local_palette[0], dtype=np.int32)
            else:
                packed = block_states.get("data", [])
                blocks = self._unpack_section(packed, local_palette)

            sections[y] = blocks

        return sections

    def _unpack_section(self, packed_data: list, local_palette: list[int]) -> np.ndarray:
        """Unpack a section's packed block data into a 16x16x16 array."""
        total = SECTION_SIZE ** 3
        bits_per_block = max(4, (len(local_palette) - 1).bit_length())
        mask = (1 << bits_per_block) - 1

        longs = [int(v) for v in packed_data]
        unsigned = [(v + (1 << 64) if v < 0 else v) for v in longs]

        blocks = np.zeros(total, dtype=np.int32)

        # 1.16+ uses non-spanning format: entries don't cross long boundaries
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

        # Section layout is YZX
        # Minecraft stores block states as (y * 16 + z) * 16 + x.
        # MCwiz tensors use (X, Y, Z), matching converted schematic tensors.
        return blocks.reshape((SECTION_SIZE, SECTION_SIZE, SECTION_SIZE)).transpose(2, 0, 1).copy()

    def _save_samples(self, samples: list[dict], output_dir: Path) -> None:
        """Save terrain samples as .npz files with metadata."""
        output_dir.mkdir(parents=True, exist_ok=True)

        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            existing = json.loads(manifest_path.read_text())
        else:
            existing = []

        start_idx = len(existing)

        for i, sample in enumerate(samples):
            fname = f"terrain_{start_idx + i:04d}.npz"
            np.savez_compressed(
                output_dir / fname,
                blocks=sample["blocks"],
                y_offset=np.array(sample["y_offset"], dtype=np.int32),
                biome_id=np.array(sample["biome_id"], dtype=np.int32),
            )
            existing.append({
                "file": fname,
                "label": "natural",
                "shape": list(sample["blocks"].shape),
                "y_offset": int(sample["y_offset"]),
                "biome_id": int(sample["biome_id"]),
            })

        manifest_path.write_text(json.dumps(existing, indent=2))
        self.palette.save(output_dir / "palette.json")

        # Save biome map
        if hasattr(self, '_biome_map'):
            (output_dir / "biome_map.json").write_text(json.dumps(self._biome_map, indent=2))

        print(f"  Saved {len(samples)} new samples (total on disk: {len(existing)})")
