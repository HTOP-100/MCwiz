from __future__ import annotations

import csv
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from mcwiz_data.io.anvil import overworld_region_dir


CHUNKS_PER_REGION = 32
SECTION_SIZE = 16
REGION_SIZE_BLOCKS = CHUNKS_PER_REGION * SECTION_SIZE


@dataclass(frozen=True, order=True)
class ChunkCoord:
    x: int
    z: int


@dataclass(frozen=True, order=True)
class RegionCoord:
    x: int
    z: int


@dataclass(frozen=True, order=True)
class ChunkRectangle:
    min_chunk_x: int
    max_chunk_x: int
    min_chunk_z: int
    max_chunk_z: int

    @property
    def chunk_count(self) -> int:
        return (self.max_chunk_x - self.min_chunk_x + 1) * (self.max_chunk_z - self.min_chunk_z + 1)

    @property
    def min_block_x(self) -> int:
        return self.min_chunk_x * SECTION_SIZE

    @property
    def max_block_x(self) -> int:
        return (self.max_chunk_x + 1) * SECTION_SIZE - 1

    @property
    def min_block_z(self) -> int:
        return self.min_chunk_z * SECTION_SIZE

    @property
    def max_block_z(self) -> int:
        return (self.max_chunk_z + 1) * SECTION_SIZE - 1


CHUNKY_BUNDLE_BY_MINECRAFT_VERSION = {
    "1.21.3": {
        "project_id": "fALzjamp",
        "version_id": "P3y2MXnd",
        "version_number": "1.4.40",
        "name": "Chunky 1.4.40",
        "filename": "Chunky-Bukkit-1.4.40.jar",
        "url": "https://cdn.modrinth.com/data/fALzjamp/versions/P3y2MXnd/Chunky-Bukkit-1.4.40.jar",
        "sha1": "7c196c5bebd6017880f3c2a38fc297b3b99f5f93",
        "loaders": ["bukkit", "folia", "paper", "spigot"],
    },
}

CHUNKY_RECTANGLE_FIELDS = [
    "task_index",
    "min_chunk_x",
    "max_chunk_x",
    "min_chunk_z",
    "max_chunk_z",
    "min_block_x",
    "max_block_x",
    "min_block_z",
    "max_block_z",
    "chunk_count",
    "chunky_corners",
]


def build_clean_pregen_plan(
    target_world_dir: str | Path,
    output_dir: str | Path,
    clean_world_dir: str | Path | None = None,
    region_subdir: str = "region",
    chunky_world: str = "world",
    chunky_version: str = "1.21.3",
    chunky_loader: str = "paper",
    chunky_mode: str = "exact-rectangles",
    max_commands_per_file: int = 500,
    write_chunky_download: bool = True,
) -> dict:
    """Write a target-world chunk coverage plan and optional clean coverage report."""
    target_world_dir = Path(target_world_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if chunky_mode not in ("exact-rectangles", "region-rectangles"):
        raise ValueError(f"Unsupported chunky_mode: {chunky_mode!r}")
    if max_commands_per_file <= 0:
        raise ValueError("max_commands_per_file must be positive")

    target_chunks = scan_world_chunk_coords(target_world_dir, region_subdir=region_subdir)
    clean_chunks = (
        scan_world_chunk_coords(clean_world_dir, region_subdir=region_subdir)
        if clean_world_dir is not None
        else set()
    )

    missing_clean_chunks = sorted(target_chunks - clean_chunks) if clean_world_dir is not None else []
    target_regions = chunks_to_regions(target_chunks)
    missing_clean_regions = chunks_to_regions(missing_clean_chunks)
    bounds = chunk_bounds(target_chunks)

    region_rows = region_summary_rows(target_chunks, missing_clean_chunks)
    target_chunk_rows = chunk_rows(target_chunks)
    missing_chunk_rows = chunk_rows(missing_clean_chunks)

    write_csv(output_dir / "target_chunks.csv", target_chunk_rows)
    write_csv(output_dir / "target_regions.csv", region_rows)
    if clean_world_dir is not None:
        write_csv(output_dir / "missing_clean_chunks.csv", missing_chunk_rows)
    chunky_artifacts = write_chunky_artifacts(
        output_dir=output_dir,
        target_chunks=target_chunks,
        chunky_world=chunky_world,
        chunky_version=chunky_version,
        chunky_loader=chunky_loader,
        chunky_mode=chunky_mode,
        max_commands_per_file=max_commands_per_file,
        write_chunky_download=write_chunky_download,
    )

    plan = {
        "target_world_dir": str(target_world_dir),
        "clean_world_dir": str(clean_world_dir) if clean_world_dir is not None else None,
        "region_subdir": region_subdir,
        "target_chunks": len(target_chunks),
        "target_regions": len(target_regions),
        "missing_clean_chunks": len(missing_clean_chunks),
        "missing_clean_regions": len(missing_clean_regions),
        "bounds": bounds,
        "files": {
            "target_chunks_csv": "target_chunks.csv",
            "target_regions_csv": "target_regions.csv",
            "missing_clean_chunks_csv": "missing_clean_chunks.csv" if clean_world_dir is not None else None,
            "chunky_commands": chunky_artifacts["files"]["commands"],
            "chunky_rectangles_csv": chunky_artifacts["files"]["rectangles_csv"],
            "chunky_manifest": chunky_artifacts["files"]["manifest"],
            "download_chunky_ps1": chunky_artifacts["files"]["download_script"],
        },
        "regions": region_rows,
        "chunky": chunky_artifacts["manifest"],
    }
    (output_dir / "pregen_plan.json").write_text(json.dumps(plan, indent=2))
    return plan


def write_chunky_artifacts(
    output_dir: Path,
    target_chunks: set[ChunkCoord],
    chunky_world: str,
    chunky_version: str,
    chunky_loader: str,
    chunky_mode: str,
    max_commands_per_file: int,
    write_chunky_download: bool,
) -> dict:
    if chunky_mode == "region-rectangles":
        rectangles = region_rectangles(target_chunks)
    else:
        rectangles = exact_chunk_rectangles(target_chunks)
    rectangle_rows = chunky_rectangle_rows(rectangles)
    write_csv(output_dir / "chunky_rectangles.csv", rectangle_rows, fieldnames=CHUNKY_RECTANGLE_FIELDS)

    command_lines = chunky_command_lines(rectangles, chunky_world=chunky_world)
    write_lines(output_dir / "chunky_commands.txt", command_lines)
    part_files = write_chunky_command_parts(
        output_dir=output_dir,
        rectangles=rectangles,
        chunky_world=chunky_world,
        max_commands_per_file=max_commands_per_file,
    )

    coverage = chunky_coverage(target_chunks, rectangles)
    version_info = chunky_version_info(chunky_version, chunky_loader)
    download_script = None
    if write_chunky_download:
        download_script = "download_chunky.ps1"
        (output_dir / download_script).write_text(download_chunky_script(version_info))

    manifest = {
        "world": chunky_world,
        "minecraft_version": chunky_version,
        "loader": chunky_loader,
        "mode": chunky_mode,
        "shape": "rectangle",
        "pattern": "region",
        "quiet_interval_seconds": 30,
        "chunky_version": version_info,
        "generation_tasks": len(rectangles),
        "command_lines": len(command_lines),
        "max_commands_per_file": max_commands_per_file,
        "part_files": part_files,
        "coverage": coverage,
    }
    (output_dir / "chunky_manifest.json").write_text(json.dumps(manifest, indent=2))
    return {
        "files": {
            "commands": "chunky_commands.txt",
            "command_parts": part_files,
            "rectangles_csv": "chunky_rectangles.csv",
            "manifest": "chunky_manifest.json",
            "download_script": download_script,
        },
        "manifest": manifest,
    }


def region_rectangles(chunks: Iterable[ChunkCoord]) -> list[ChunkRectangle]:
    """One rectangle per region that contains at least one target chunk."""
    regions: set[RegionCoord] = set()
    for chunk in chunks:
        regions.add(RegionCoord(chunk.x // CHUNKS_PER_REGION, chunk.z // CHUNKS_PER_REGION))
    rectangles = []
    for region in sorted(regions):
        min_cx = region.x * CHUNKS_PER_REGION
        min_cz = region.z * CHUNKS_PER_REGION
        max_cx = min_cx + CHUNKS_PER_REGION - 1
        max_cz = min_cz + CHUNKS_PER_REGION - 1
        rectangles.append(ChunkRectangle(min_cx, max_cx, min_cz, max_cz))
    return rectangles


def exact_chunk_rectangles(chunks: Iterable[ChunkCoord]) -> list[ChunkRectangle]:
    rows: dict[int, list[int]] = {}
    for chunk in chunks:
        rows.setdefault(chunk.z, []).append(chunk.x)

    active: dict[tuple[int, int], ChunkRectangle] = {}
    rectangles: list[ChunkRectangle] = []
    for z in sorted(rows):
        runs = set(contiguous_runs(rows[z]))
        for key, rect in list(active.items()):
            if key not in runs or rect.max_chunk_z != z - 1:
                rectangles.append(rect)
                del active[key]

        for min_x, max_x in sorted(runs):
            key = (min_x, max_x)
            rect = active.get(key)
            if rect is not None and rect.max_chunk_z == z - 1:
                active[key] = ChunkRectangle(min_x, max_x, rect.min_chunk_z, z)
            else:
                active[key] = ChunkRectangle(min_x, max_x, z, z)

    rectangles.extend(active.values())
    return sorted(rectangles)


def contiguous_runs(values: Iterable[int]) -> list[tuple[int, int]]:
    unique = sorted(set(values))
    if not unique:
        return []
    runs: list[tuple[int, int]] = []
    start = unique[0]
    prev = unique[0]
    for value in unique[1:]:
        if value == prev + 1:
            prev = value
            continue
        runs.append((start, prev))
        start = value
        prev = value
    runs.append((start, prev))
    return runs


def chunky_rectangle_rows(rectangles: list[ChunkRectangle]) -> list[dict]:
    rows = []
    for idx, rect in enumerate(rectangles):
        rows.append({
            "task_index": idx,
            "min_chunk_x": rect.min_chunk_x,
            "max_chunk_x": rect.max_chunk_x,
            "min_chunk_z": rect.min_chunk_z,
            "max_chunk_z": rect.max_chunk_z,
            "min_block_x": rect.min_block_x,
            "max_block_x": rect.max_block_x,
            "min_block_z": rect.min_block_z,
            "max_block_z": rect.max_block_z,
            "chunk_count": rect.chunk_count,
            "chunky_corners": f"chunky corners {rect.min_block_x} {rect.min_block_z} {rect.max_block_x} {rect.max_block_z}",
        })
    return rows


def chunky_command_lines(rectangles: list[ChunkRectangle], chunky_world: str) -> list[str]:
    lines = chunky_header_lines()
    for rect in rectangles:
        lines.extend(chunky_task_lines(rect, chunky_world=chunky_world))
    lines.extend(chunky_footer_lines())
    return lines


def chunky_header_lines() -> list[str]:
    return ["chunky quiet 30", "chunky pattern region"]


def chunky_task_lines(rect: ChunkRectangle, chunky_world: str) -> list[str]:
    return [
        f"chunky world {chunky_world}",
        "chunky shape rectangle",
        f"chunky corners {rect.min_block_x} {rect.min_block_z} {rect.max_block_x} {rect.max_block_z}",
        "chunky start",
    ]


def chunky_footer_lines() -> list[str]:
    return ["chunky progress"]


def write_chunky_command_parts(
    output_dir: Path,
    rectangles: list[ChunkRectangle],
    chunky_world: str,
    max_commands_per_file: int,
) -> list[str]:
    full_line_count = len(chunky_command_lines(rectangles, chunky_world=chunky_world))
    if not rectangles or full_line_count <= max_commands_per_file:
        return []

    fixed_lines = len(chunky_header_lines()) + len(chunky_footer_lines())
    task_lines = len(chunky_task_lines(rectangles[0], chunky_world=chunky_world))
    tasks_per_file = max(1, (max_commands_per_file - fixed_lines) // task_lines)
    part_files = []
    for part_idx, start in enumerate(range(0, len(rectangles), tasks_per_file)):
        batch = rectangles[start:start + tasks_per_file]
        fname = f"chunky_commands_part_{part_idx:03d}.txt"
        write_lines(output_dir / fname, chunky_command_lines(batch, chunky_world=chunky_world))
        part_files.append(fname)
    return part_files


def chunky_coverage(target_chunks: set[ChunkCoord], rectangles: list[ChunkRectangle]) -> dict:
    covered = chunks_from_rectangles(rectangles)
    missing = target_chunks - covered
    extra = covered - target_chunks
    return {
        "target_chunks": len(target_chunks),
        "covered_chunks": len(covered & target_chunks),
        "extra_chunks": len(extra),
        "missing_chunks": len(missing),
        "rectangle_chunks": sum(rect.chunk_count for rect in rectangles),
        "exact": not missing and not extra,
    }


def chunks_from_rectangles(rectangles: Iterable[ChunkRectangle]) -> set[ChunkCoord]:
    chunks = set()
    for rect in rectangles:
        for x in range(rect.min_chunk_x, rect.max_chunk_x + 1):
            for z in range(rect.min_chunk_z, rect.max_chunk_z + 1):
                chunks.add(ChunkCoord(x, z))
    return chunks


def chunky_version_info(chunky_version: str, chunky_loader: str) -> dict:
    info = dict(CHUNKY_BUNDLE_BY_MINECRAFT_VERSION.get(chunky_version, CHUNKY_BUNDLE_BY_MINECRAFT_VERSION["1.21.3"]))
    info["minecraft_version"] = chunky_version
    info["requested_loader"] = chunky_loader
    info["source"] = "modrinth"
    return info


def download_chunky_script(version_info: dict) -> str:
    url = version_info["url"]
    filename = version_info["filename"]
    sha1 = version_info.get("sha1", "")
    return "\n".join([
        "$ErrorActionPreference = 'Stop'",
        "$pluginsDir = Join-Path (Get-Location) 'plugins'",
        "New-Item -ItemType Directory -Force -Path $pluginsDir | Out-Null",
        f"$url = '{url}'",
        f"$output = Join-Path $pluginsDir '{filename}'",
        "Invoke-WebRequest -Uri $url -OutFile $output",
        f"Write-Host 'Downloaded {filename} to' $output",
        f"Write-Host 'Expected SHA1: {sha1}'",
        "",
    ])


def write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def scan_world_chunk_coords(world_dir: str | Path, region_subdir: str = "region") -> set[ChunkCoord]:
    world_dir = Path(world_dir)
    # The default follows the layout of the world: `region` until 26.1, `dimensions/minecraft/overworld/region` after.
    region_dir = overworld_region_dir(world_dir) if region_subdir == "region" else world_dir / region_subdir
    if not region_dir.exists():
        raise FileNotFoundError(f"No region directory at {region_dir}")

    chunks: set[ChunkCoord] = set()
    for region_path in sorted(region_dir.glob("r.*.*.mca")):
        region = region_coords(region_path)
        for local_x, local_z in read_present_local_chunks(region_path):
            chunks.add(ChunkCoord(region.x * CHUNKS_PER_REGION + local_x, region.z * CHUNKS_PER_REGION + local_z))
    return chunks


def read_present_local_chunks(region_path: str | Path) -> set[tuple[int, int]]:
    """Return local chunk coordinates present in one Anvil region header."""
    data = Path(region_path).read_bytes()
    if len(data) < 4096:
        return set()

    chunks: set[tuple[int, int]] = set()
    for local_z in range(CHUNKS_PER_REGION):
        for local_x in range(CHUNKS_PER_REGION):
            header_offset = 4 * (local_x + local_z * CHUNKS_PER_REGION)
            raw = struct.unpack_from(">I", data, header_offset)[0]
            sector_offset = raw >> 8
            sector_count = raw & 0xFF
            if sector_offset > 0 and sector_count > 0:
                chunks.add((local_x, local_z))
    return chunks


def tile_has_missing_clean_coverage(
    target_local_chunks: set[tuple[int, int]],
    clean_local_chunks: set[tuple[int, int]],
    local_x: int,
    local_z: int,
    tile_shape: tuple[int, int, int],
) -> bool:
    """Return true if a tile touches target chunks absent from clean coverage."""
    tile_x, _, tile_z = tile_shape
    chunk_x0 = local_x // SECTION_SIZE
    chunk_x1 = (local_x + tile_x - 1) // SECTION_SIZE
    chunk_z0 = local_z // SECTION_SIZE
    chunk_z1 = (local_z + tile_z - 1) // SECTION_SIZE
    for cx in range(chunk_x0, chunk_x1 + 1):
        for cz in range(chunk_z0, chunk_z1 + 1):
            coord = (cx, cz)
            if coord in target_local_chunks and coord not in clean_local_chunks:
                return True
    return False


def chunks_to_regions(chunks: Iterable[ChunkCoord]) -> set[RegionCoord]:
    return {RegionCoord(chunk.x // CHUNKS_PER_REGION, chunk.z // CHUNKS_PER_REGION) for chunk in chunks}


def region_coords(region_path: str | Path) -> RegionCoord:
    parts = Path(region_path).stem.split(".")
    if len(parts) != 3 or parts[0] != "r":
        raise ValueError(f"Not an Anvil region filename: {region_path}")
    return RegionCoord(int(parts[1]), int(parts[2]))


def local_chunk_coord(chunk: ChunkCoord) -> tuple[int, int]:
    return chunk.x % CHUNKS_PER_REGION, chunk.z % CHUNKS_PER_REGION


def chunk_bounds(chunks: Iterable[ChunkCoord]) -> dict | None:
    chunks = list(chunks)
    if not chunks:
        return None
    min_chunk_x = min(chunk.x for chunk in chunks)
    max_chunk_x = max(chunk.x for chunk in chunks)
    min_chunk_z = min(chunk.z for chunk in chunks)
    max_chunk_z = max(chunk.z for chunk in chunks)
    return {
        "min_chunk_x": min_chunk_x,
        "max_chunk_x": max_chunk_x,
        "min_chunk_z": min_chunk_z,
        "max_chunk_z": max_chunk_z,
        "min_block_x": min_chunk_x * SECTION_SIZE,
        "max_block_x": (max_chunk_x + 1) * SECTION_SIZE - 1,
        "min_block_z": min_chunk_z * SECTION_SIZE,
        "max_block_z": (max_chunk_z + 1) * SECTION_SIZE - 1,
    }


def region_summary_rows(
    target_chunks: Iterable[ChunkCoord],
    missing_clean_chunks: Iterable[ChunkCoord],
) -> list[dict]:
    required_counts: dict[RegionCoord, int] = {}
    missing_counts: dict[RegionCoord, int] = {}
    for chunk in target_chunks:
        region = RegionCoord(chunk.x // CHUNKS_PER_REGION, chunk.z // CHUNKS_PER_REGION)
        required_counts[region] = required_counts.get(region, 0) + 1
    for chunk in missing_clean_chunks:
        region = RegionCoord(chunk.x // CHUNKS_PER_REGION, chunk.z // CHUNKS_PER_REGION)
        missing_counts[region] = missing_counts.get(region, 0) + 1

    rows = []
    for region in sorted(required_counts):
        min_chunk_x = region.x * CHUNKS_PER_REGION
        max_chunk_x = min_chunk_x + CHUNKS_PER_REGION - 1
        min_chunk_z = region.z * CHUNKS_PER_REGION
        max_chunk_z = min_chunk_z + CHUNKS_PER_REGION - 1
        rows.append({
            "region_x": region.x,
            "region_z": region.z,
            "region_file": f"r.{region.x}.{region.z}.mca",
            "required_chunks": required_counts[region],
            "missing_clean_chunks": missing_counts.get(region, 0),
            "min_chunk_x": min_chunk_x,
            "max_chunk_x": max_chunk_x,
            "min_chunk_z": min_chunk_z,
            "max_chunk_z": max_chunk_z,
            "min_block_x": min_chunk_x * SECTION_SIZE,
            "max_block_x": (max_chunk_x + 1) * SECTION_SIZE - 1,
            "min_block_z": min_chunk_z * SECTION_SIZE,
            "max_block_z": (max_chunk_z + 1) * SECTION_SIZE - 1,
        })
    return rows


def chunk_rows(chunks: Iterable[ChunkCoord]) -> list[dict]:
    rows = []
    for chunk in sorted(chunks):
        region = RegionCoord(chunk.x // CHUNKS_PER_REGION, chunk.z // CHUNKS_PER_REGION)
        local_x, local_z = local_chunk_coord(chunk)
        rows.append({
            "chunk_x": chunk.x,
            "chunk_z": chunk.z,
            "region_x": region.x,
            "region_z": region.z,
            "local_x": local_x,
            "local_z": local_z,
            "min_block_x": chunk.x * SECTION_SIZE,
            "max_block_x": (chunk.x + 1) * SECTION_SIZE - 1,
            "min_block_z": chunk.z * SECTION_SIZE,
            "max_block_z": (chunk.z + 1) * SECTION_SIZE - 1,
        })
    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        if fieldnames is None:
            path.write_text("")
            return
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
