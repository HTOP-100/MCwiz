"""Mask bit order across the Python/Java boundary.

Python proposal masks are `(width, height, length)` arrays flattened in C
order. The Paper plugin's `MaskState` stores voxel `(x, y, z)` at bit
`(y * length + z) * width + x`. Review records come back from the plugin in
the Java order, so the loader has to convert them.
"""

from __future__ import annotations

import base64
import json

import numpy as np

from mcwiz_data.detection.diff_proposals import (
    REVIEW_ACCEPTED,
    decode_java_mask_bits,
    decode_mask_bits,
    encode_mask_bits,
    load_review_records,
    rasterize_review_records,
)


def asymmetric_mask() -> np.ndarray:
    # Non-cubic, with isolated voxels at asymmetric coordinates.
    mask = np.zeros((3, 5, 7), dtype=bool)
    for coord in [(0, 0, 0), (2, 4, 6), (1, 3, 2), (0, 4, 1), (2, 0, 5)]:
        mask[coord] = True
    return mask


def java_mask_bits(mask: np.ndarray) -> str:
    """Mirror of `MaskState.index` plus `BitSet.toByteArray` in the Paper plugin."""
    width, _, length = mask.shape
    data = bytearray((mask.size + 7) // 8)
    for x, y, z in np.argwhere(mask):
        index = (int(y) * length + int(z)) * width + int(x)
        data[index // 8] |= 1 << (index % 8)
    return base64.b64encode(bytes(data)).decode("ascii")


def test_decode_java_mask_bits_restores_xyz_array():
    mask = asymmetric_mask()

    assert np.array_equal(decode_java_mask_bits(java_mask_bits(mask), mask.shape), mask)


def test_java_and_python_bit_orders_really_differ():
    mask = asymmetric_mask()

    assert java_mask_bits(mask) != encode_mask_bits(mask)
    assert not np.array_equal(decode_mask_bits(java_mask_bits(mask), mask.shape), mask)


def test_review_export_from_paper_plugin_is_decoded_in_java_order(tmp_path):
    mask = asymmetric_mask()
    path = tmp_path / "world.jsonl"
    path.write_text(json.dumps({
        "format": "mcwiz_reviewed_diff_v1",
        "id": "diff-r0.0-c0000",
        "source_type": "diff_proposal",
        "review_status": REVIEW_ACCEPTED,
        "category": "residential",
        "origin": {"x": 100, "y": 64, "z": 200},
        "dimensions": {"width": 3, "height": 5, "length": 7},
        "mask_bit_order": "(y * length + z) * width + x",
        "mask_bits_base64": java_mask_bits(mask),
    }) + "\n")

    records = load_review_records(path)

    assert len(records) == 1
    assert np.array_equal(records[0].mask, mask)

    # Columns land where the voxels are: (x, z) offsets from the mask origin.
    result = rasterize_review_records(records, 100, 64, 200, (16, 16, 16))
    expected_columns = sorted({(x, z) for x, _, z in map(tuple, np.argwhere(mask))})
    assert sorted(map(tuple, np.argwhere(result["accepted_mask"]))) == expected_columns


def test_python_written_review_record_keeps_python_order(tmp_path):
    mask = asymmetric_mask()
    path = tmp_path / "reviews.json"
    path.write_text(json.dumps([{
        "id": "accepted-1",
        "review_status": REVIEW_ACCEPTED,
        "category": "landscape",
        "origin": {"x": 0, "y": 0, "z": 0},
        "dimensions": {"width": 3, "height": 5, "length": 7},
        "mask_bits_base64": encode_mask_bits(mask),
    }]))

    records = load_review_records(path)

    assert np.array_equal(records[0].mask, mask)
