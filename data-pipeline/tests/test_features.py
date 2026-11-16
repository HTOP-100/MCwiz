from __future__ import annotations

import numpy as np
import pytest

from mcwiz_data.features.extractor import extract_features
from mcwiz_data.features.description import generate_description
from tests.test_readers import make_test_structure


class TestFeatureExtractor:
    def test_basic_features(self):
        s = make_test_structure()
        features = extract_features(s)
        assert features.dimensions == (8, 6, 8)
        assert features.block_count > 0
        assert 0 < features.density < 1
        assert len(features.primary_materials) > 0

    def test_functional_profile(self):
        s = make_test_structure()
        features = extract_features(s)
        assert "storage" in features.functional_profile
        assert features.functional_profile["storage"] == 2

    def test_has_interior(self):
        s = make_test_structure()
        features = extract_features(s)
        assert features.has_interior == True

    def test_size_category(self):
        s = make_test_structure(width=4, height=4, length=4)
        features = extract_features(s)
        assert features.size_category == "tiny"


class TestDescription:
    def test_generates_string(self):
        s = make_test_structure()
        features = extract_features(s)
        desc = generate_description(features)
        assert isinstance(desc, str)
        assert len(desc) > 10
        assert "8x6x8" in desc

    def test_mentions_material(self):
        s = make_test_structure(fill_block="minecraft:cobblestone")
        features = extract_features(s)
        desc = generate_description(features)
        assert "cobblestone" in desc.lower()
