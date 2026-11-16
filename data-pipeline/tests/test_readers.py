from __future__ import annotations

import numpy as np
import pytest

from mcwiz_data.io.unified import BlockState, Structure
from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.convert.tensorize import tensorize
from mcwiz_data.features.extractor import extract_features
from mcwiz_data.features.description import generate_description


def make_test_structure(
    width=8, height=6, length=8, fill_block="minecraft:stone_bricks"
) -> Structure:
    palette = [
        BlockState(name="minecraft:air"),
        BlockState(name=fill_block),
        BlockState(name="minecraft:chest"),
    ]
    blocks = np.zeros((width, height, length), dtype=np.int32)
    # Build walls
    blocks[0, :, :] = 1
    blocks[-1, :, :] = 1
    blocks[:, :, 0] = 1
    blocks[:, :, -1] = 1
    blocks[:, 0, :] = 1  # floor
    blocks[:, -1, :] = 1  # roof
    # Add some chests inside
    if width > 4 and length > 4:
        blocks[3, 1, 3] = 2
        blocks[4, 1, 3] = 2
    elif width > 2 and length > 2:
        blocks[1, 1, 1] = 2
    return Structure(
        width=width, height=height, length=length,
        palette=palette, blocks=blocks,
    )


class TestStructure:
    def test_block_count(self):
        s = make_test_structure()
        assert s.block_count > 0
        assert s.block_count < s.blocks.size

    def test_density(self):
        s = make_test_structure()
        assert 0 < s.density < 1

    def test_material_counts(self):
        s = make_test_structure()
        counts = s.material_counts()
        assert "stone_bricks" in counts
        assert "chest" in counts
        assert counts["chest"] == 2
