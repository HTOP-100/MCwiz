from __future__ import annotations

import json
import numpy as np
import pytest

from mcwiz_data.dataset.augmentation import rotate_90, flip_x, pad_to_size, random_symmetry
from mcwiz_data.dataset.voxel_dataset import VoxelDataset, CATEGORIES


class TestAugmentation:
    def test_rotate_preserves_shape(self):
        t = np.random.randint(0, 10, (8, 6, 8), dtype=np.int32)
        r = rotate_90(t)
        assert r.shape == (8, 6, 8)

    def test_flip_x_inverts(self):
        t = np.arange(24).reshape(2, 3, 4).astype(np.int32)
        f = flip_x(t)
        assert np.array_equal(f[0], t[1])
        assert np.array_equal(f[1], t[0])

    def test_pad_to_size_larger(self):
        t = np.ones((4, 4, 4), dtype=np.int32)
        p = pad_to_size(t, (8, 8, 8), air_id=0)
        assert p.shape == (8, 8, 8)
        assert p[0, 0, 0] == 1
        assert p[7, 7, 7] == 0

    def test_pad_to_size_smaller(self):
        t = np.ones((10, 10, 10), dtype=np.int32)
        p = pad_to_size(t, (6, 6, 6))
        assert p.shape == (6, 6, 6)

    def test_random_symmetry_preserves_nonzero_count(self):
        t = np.random.randint(0, 5, (8, 8, 8), dtype=np.int32)
        original_nonzero = np.count_nonzero(t)
        r = random_symmetry(t)
        assert np.count_nonzero(r) == original_nonzero


class TestVoxelDataset:
    @pytest.fixture
    def dataset_dir(self, tmp_path):
        manifest = []
        for i in range(10):
            label = CATEGORIES[i % len(CATEGORIES)]
            tensor = np.random.randint(0, 20, (16, 16, 16), dtype=np.int32)
            fname = f"sample_{i}.npy"
            np.save(tmp_path / fname, tensor)
            manifest.append({"file": fname, "label": label, "shape": [16, 16, 16]})

        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        return tmp_path

    def test_len(self, dataset_dir):
        ds = VoxelDataset(dataset_dir, max_size=(16, 16, 16))
        assert len(ds) == 10

    def test_getitem(self, dataset_dir):
        ds = VoxelDataset(dataset_dir, max_size=(16, 16, 16), augment=False)
        item = ds[0]
        assert "blocks" in item
        assert "label" in item
        assert item["blocks"].shape == (16, 16, 16)

    def test_split_indices(self, dataset_dir):
        ds = VoxelDataset(dataset_dir, max_size=(16, 16, 16), split_indices=[0, 1, 2])
        assert len(ds) == 3
