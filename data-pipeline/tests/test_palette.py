from __future__ import annotations

import numpy as np
import pytest

from mcwiz_data.io.unified import BlockState, Structure
from mcwiz_data.convert.palette import BlockPalette
from mcwiz_data.convert.tensorize import tensorize
from tests.test_readers import make_test_structure


class TestPalette:
    def test_get_or_add(self):
        palette = BlockPalette()
        idx1 = palette.get_or_add(BlockState(name="minecraft:stone"))
        idx2 = palette.get_or_add(BlockState(name="minecraft:dirt"))
        idx3 = palette.get_or_add(BlockState(name="minecraft:stone"))
        assert idx1 != idx2
        assert idx1 == idx3

    def test_variant_grouping(self):
        palette = BlockPalette(group_variants=True)
        idx1 = palette.get_or_add(BlockState(name="minecraft:oak_planks"))
        idx2 = palette.get_or_add(BlockState(name="minecraft:spruce_planks"))
        assert idx1 == idx2  # grouped into wood_planks

    def test_no_grouping(self):
        palette = BlockPalette(group_variants=False)
        idx1 = palette.get_or_add(BlockState(name="minecraft:oak_planks"))
        idx2 = palette.get_or_add(BlockState(name="minecraft:spruce_planks"))
        assert idx1 != idx2

    def test_ignored_properties(self):
        palette = BlockPalette()
        bs1 = BlockState(name="minecraft:chest", properties={"facing": "north", "waterlogged": "true"})
        bs2 = BlockState(name="minecraft:chest", properties={"facing": "north", "waterlogged": "false"})
        assert palette.get_or_add(bs1) == palette.get_or_add(bs2)

    def test_save_load(self, tmp_path):
        palette = BlockPalette()
        palette.get_or_add(BlockState(name="minecraft:stone"))
        palette.get_or_add(BlockState(name="minecraft:dirt"))

        path = tmp_path / "palette.json"
        palette.save(path)

        loaded = BlockPalette.load(path)
        assert len(loaded) == len(palette)


class TestTensorize:
    def test_basic(self):
        structure = make_test_structure()
        palette = BlockPalette()
        tensor = tensorize(structure, palette)
        assert tensor.shape == (8, 6, 8)
        assert tensor.dtype == np.int32
        assert len(palette) > 0

    def test_consistent_ids(self):
        s1 = make_test_structure(fill_block="minecraft:stone_bricks")
        s2 = make_test_structure(fill_block="minecraft:cobblestone")
        palette = BlockPalette()
        t1 = tensorize(s1, palette)
        t2 = tensorize(s2, palette)
        # Same palette used, different block IDs for different materials
        assert not np.array_equal(t1, t2)
