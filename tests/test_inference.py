"""
Tests for src/evaluation/inference.py.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from conftest import base_config  # noqa: E402

from src.evaluation import inference  # noqa: E402


# --------------------------------------------------------------------------- #
# cond_feature_range
# --------------------------------------------------------------------------- #
class TestCondFeatureRange:
    def test_energy_then_direction(self):
        config = base_config("unused")

        assert inference.cond_feature_range(config, "incident_energy") == (0, 1)
        assert inference.cond_feature_range(config, "incident_direction") == (1, 4)

    def test_the_pdg_is_as_wide_as_the_simulated_pdgs(self):
        config = base_config("unused", fmt="showerdata")

        assert inference.cond_feature_range(config, "incident_pdg") == (4, 7)

    def test_the_pdg_width_does_not_come_from_what_the_data_contains(self):
        """The one-hot runs over ``simulate_pdgs``; the dataset may well hold
        particles that are never simulated."""
        config = base_config("unused", fmt="showerdata")
        config["simulate_pdgs"] = [11, 22]
        assert len(config["data"]["contains_pdgs"]) == 4

        assert inference.cond_feature_range(config, "incident_pdg") == (4, 6)

    def test_features_after_the_pdg_start_past_its_onehot(self):
        config = base_config("unused", fmt="showerdata")
        config["model"]["cond_features"] = [
            "incident_pdg",
            "incident_direction",
            "incident_energy",
        ]

        assert inference.cond_feature_range(config, "incident_pdg") == (0, 3)
        assert inference.cond_feature_range(config, "incident_direction") == (3, 6)
        assert inference.cond_feature_range(config, "incident_energy") == (6, 7)

    @pytest.mark.parametrize("fmt, cond_dim", [("padded", 4), ("showerdata", 7)])
    def test_the_ranges_tile_the_conditioning(self, fmt, cond_dim):
        config = base_config("unused", fmt=fmt)

        ranges = [
            inference.cond_feature_range(config, name)
            for name in config["model"]["cond_features"]
        ]

        assert ranges[0][0] == 0
        for (_, end), (start, _) in zip(ranges[:-1], ranges[1:]):
            assert end == start
        assert ranges[-1][1] == cond_dim == config["model"]["cond_dim"]

    def test_a_feature_that_is_not_conditioned_on_has_no_range(self):
        config = base_config("unused")

        assert inference.cond_feature_range(config, "incident_pdg") is None

    def test_an_unknown_feature_in_the_config_is_an_error(self):
        """Its width is unknown, so every range after it would be a guess."""
        config = base_config("unused")
        config["model"]["cond_features"] = ["incident_energy", "incident_time"]

        with pytest.raises(NotImplementedError, match="incident_time"):
            inference.cond_feature_range(config, "incident_energy")
