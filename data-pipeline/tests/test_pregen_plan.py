from __future__ import annotations

import csv
import json
import struct

from click.testing import CliRunner

from mcwiz_data.cli import main
from mcwiz_data.detection.pregen_plan import (
    ChunkCoord,
    build_clean_pregen_plan,
    chunky_command_lines,
    chunks_from_rectangles,
    exact_chunk_rectangles,
    read_present_local_chunks,
    scan_world_chunk_coords,
    tile_has_missing_clean_coverage,
)


def write_region(path, chunks):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = bytearray(8192)
    sector = 2
    for local_x, local_z in chunks:
        offset = 4 * (local_x + local_z * 32)
        raw = (sector << 8) | 1
        struct.pack_into(">I", data, offset, raw)
        sector += 1
    path.write_bytes(data)


def test_reads_present_chunks_from_region_header(tmp_path):
    region_path = tmp_path / "r.0.0.mca"
    write_region(region_path, {(0, 0), (3, 4), (31, 31)})

    chunks = read_present_local_chunks(region_path)

    assert chunks == {(0, 0), (3, 4), (31, 31)}


def test_clean_pregen_plan_reports_missing_target_chunks(tmp_path):
    target = tmp_path / "target"
    clean = tmp_path / "clean"
    out = tmp_path / "plan"
    write_region(target / "region" / "r.0.0.mca", {(0, 0), (3, 4)})
    write_region(target / "region" / "r.1.-1.mca", {(31, 2)})
    write_region(clean / "region" / "r.0.0.mca", {(0, 0)})

    plan = build_clean_pregen_plan(target, out, clean_world_dir=clean)

    assert plan["target_chunks"] == 3
    assert plan["target_regions"] == 2
    assert plan["missing_clean_chunks"] == 2
    assert plan["missing_clean_regions"] == 2
    assert (out / "pregen_plan.json").exists()
    saved = json.loads((out / "pregen_plan.json").read_text())
    assert saved["missing_clean_chunks"] == 2

    with (out / "missing_clean_chunks.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert {row["region_file"] for row in plan["regions"]} == {"r.0.0.mca", "r.1.-1.mca"}
    assert len(rows) == 2
    assert (out / "chunky_commands.txt").exists()
    assert (out / "chunky_rectangles.csv").exists()
    assert (out / "chunky_manifest.json").exists()
    assert (out / "download_chunky.ps1").exists()
    assert plan["chunky"]["coverage"]["exact"]


def test_scan_world_chunk_coords_uses_world_chunk_coordinates(tmp_path):
    world = tmp_path / "world"
    write_region(world / "region" / "r.-1.2.mca", {(31, 0), (0, 31)})

    chunks = scan_world_chunk_coords(world)

    assert {(chunk.x, chunk.z) for chunk in chunks} == {(-1, 64), (-32, 95)}


def test_tile_missing_clean_coverage_only_checks_touched_target_chunks():
    target_chunks = {(0, 0), (3, 4)}
    clean_chunks = {(0, 0)}

    assert not tile_has_missing_clean_coverage(target_chunks, clean_chunks, 0, 0, (64, 64, 64))
    assert tile_has_missing_clean_coverage(target_chunks, clean_chunks, 0, 0, (80, 64, 80))


def test_exact_rectangles_cover_single_chunk():
    chunks = {ChunkCoord(4, 7)}

    rects = exact_chunk_rectangles(chunks)

    assert len(rects) == 1
    assert rects[0].min_chunk_x == 4
    assert rects[0].max_chunk_x == 4
    assert rects[0].min_chunk_z == 7
    assert rects[0].max_chunk_z == 7
    assert chunks_from_rectangles(rects) == chunks


def test_exact_rectangles_merge_contiguous_row():
    chunks = {ChunkCoord(0, 5), ChunkCoord(1, 5), ChunkCoord(2, 5)}

    rects = exact_chunk_rectangles(chunks)

    assert len(rects) == 1
    assert rects[0].min_chunk_x == 0
    assert rects[0].max_chunk_x == 2
    assert rects[0].min_chunk_z == 5
    assert rects[0].max_chunk_z == 5
    assert chunks_from_rectangles(rects) == chunks


def test_exact_rectangles_merge_identical_adjacent_rows():
    chunks = {
        ChunkCoord(10, -2),
        ChunkCoord(11, -2),
        ChunkCoord(10, -1),
        ChunkCoord(11, -1),
    }

    rects = exact_chunk_rectangles(chunks)

    assert len(rects) == 1
    assert rects[0].min_chunk_x == 10
    assert rects[0].max_chunk_x == 11
    assert rects[0].min_chunk_z == -2
    assert rects[0].max_chunk_z == -1
    assert chunks_from_rectangles(rects) == chunks


def test_exact_rectangles_l_shape_has_no_extra_chunks():
    chunks = {ChunkCoord(0, 0), ChunkCoord(1, 0), ChunkCoord(0, 1)}

    rects = exact_chunk_rectangles(chunks)

    assert len(rects) == 2
    assert sum(rect.chunk_count for rect in rects) == 3
    assert chunks_from_rectangles(rects) == chunks


def test_exact_rectangles_negative_chunk_block_corners():
    chunks = {ChunkCoord(-2, -1)}

    rect = exact_chunk_rectangles(chunks)[0]

    assert rect.min_block_x == -32
    assert rect.max_block_x == -17
    assert rect.min_block_z == -16
    assert rect.max_block_z == -1
    assert "chunky corners -32 -16 -17 -1" in chunky_command_lines([rect], chunky_world="world")


def test_plan_clean_pregen_cli_writes_chunky_artifacts_and_parts(tmp_path):
    target = tmp_path / "target"
    out = tmp_path / "plan"
    write_region(target / "region" / "r.0.0.mca", {(0, 0), (2, 0)})
    runner = CliRunner()

    result = runner.invoke(main, [
        "plan-clean-pregen",
        str(target),
        str(out),
        "--chunky-world",
        "pepeland_clean",
        "--max-commands-per-file",
        "6",
    ])

    assert result.exit_code == 0, result.output
    commands = (out / "chunky_commands.txt").read_text()
    assert "chunky world pepeland_clean" in commands
    assert "chunky shape rectangle" in commands
    assert "chunky corners 0 0 15 15" in commands
    assert "chunky corners 32 0 47 15" in commands
    assert (out / "chunky_rectangles.csv").exists()
    assert (out / "chunky_manifest.json").exists()
    manifest = json.loads((out / "chunky_manifest.json").read_text())
    assert manifest["generation_tasks"] == 2
    assert manifest["coverage"]["exact"]
    assert manifest["part_files"] == ["chunky_commands_part_000.txt", "chunky_commands_part_001.txt"]
    assert (out / "chunky_commands_part_000.txt").exists()
    assert (out / "chunky_commands_part_001.txt").exists()


def test_plan_clean_pregen_cli_handles_empty_target_world(tmp_path):
    target = tmp_path / "target"
    out = tmp_path / "plan"
    write_region(target / "region" / "r.0.0.mca", set())
    runner = CliRunner()

    result = runner.invoke(main, [
        "plan-clean-pregen",
        str(target),
        str(out),
        "--no-write-chunky-download",
    ])

    assert result.exit_code == 0, result.output
    assert "Chunky generation tasks: 0" in result.output
    assert (out / "chunky_commands.txt").read_text() == "chunky quiet 30\nchunky pattern region\nchunky progress\n"
    assert (out / "chunky_rectangles.csv").read_text().startswith("task_index,")
    assert not (out / "download_chunky.ps1").exists()
