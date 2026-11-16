"""
Tests for src/evaluation/inference.py.
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from conftest import add_diffusion_entries, base_config  # noqa: E402

from src.diffusion import Diffusion  # noqa: E402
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


# --------------------------------------------------------------------------- #
# the pdg column
# --------------------------------------------------------------------------- #
class TestPdgColumn:
    def test_found_from_the_config_alone(self, tmp_path):
        """The dataset used to be read just to measure the columns."""
        config = base_config(str(tmp_path / "missing_{}.h5"), fmt="showerdata")

        assert inference.get_pdg_col_number(config) == 4

    def test_none_without_a_pdg_condition(self):
        assert inference.get_pdg_col_number(base_config("unused")) is None

    def test_the_raw_pdg_column_becomes_a_onehot_in_place(self):
        config = base_config("unused", fmt="showerdata")
        config["model"]["cond_features"] = [
            "incident_energy",
            "incident_pdg",
            "incident_direction",
        ]
        raw = np.array([[50.0, 11, 0.1, 0.2, 0.3], [20.0, 22, 0.4, 0.5, 0.6]])

        cond = inference.pdg_to_onehot_in_full_cond(config, raw)

        np.testing.assert_array_equal(
            cond,
            [
                [50.0, 0, 1, 0, 0.1, 0.2, 0.3],
                [20.0, 0, 0, 1, 0.4, 0.5, 0.6],
            ],
        )


# --------------------------------------------------------------------------- #
# Sampler: consistency model or not
# --------------------------------------------------------------------------- #
class TestSamplerKnowsWhatItLoaded:
    @pytest.fixture
    def checkpoint(self, tmp_path):
        config = add_diffusion_entries(base_config("unused"))
        path = tmp_path / "model.pt"
        torch.save(Diffusion(config, distillation=False).state_dict(), path)
        return config, str(path)

    @pytest.mark.parametrize("distilled, steps", [(True, 1), (False, 4)])
    def test_a_checkpoint_path(self, checkpoint, distilled, steps):
        """Loading from a path never recorded what was loaded, so asking for
        the number of steps raised AttributeError."""
        config, path = checkpoint

        sampler = inference.Sampler(config, path, distilled=distilled)

        assert sampler.distilled is distilled
        assert sampler.num_sampling_steps == steps

    def test_update_model_follows_the_new_model(self, checkpoint):
        config, path = checkpoint
        sampler = inference.Sampler(config, path, distilled=False)

        sampler.update_model(Diffusion(config, distillation=True))

        assert sampler.distilled is True
        assert sampler.num_sampling_steps == 1


# --------------------------------------------------------------------------- #
# sample_to_physical
# --------------------------------------------------------------------------- #
def sampled_event(z, energy):
    """One event as Sampler.sample returns it, in data coordinates."""
    n = len(z)
    points = np.zeros((1, n, 4))
    points[0, :, 0] = np.linspace(-1.0, 1.0, n)
    points[0, :, 1] = np.linspace(1.0, -1.0, n)
    points[0, :, 2] = z
    points[0, :, 3] = energy
    return points


class TestSampleToPhysical:
    def test_the_deepest_points_fill_the_last_layers(self):
        config = base_config("unused")
        points = sampled_event(z=[0.5, 2.5, 1.5, 0.1], energy=[1.0, 2.0, 3.0, 4.0])

        physical, layer_ids = inference.sample_to_physical(
            points, np.array([[2, 1, 1]]), config
        )

        np.testing.assert_array_equal(layer_ids, [[0, 2, 1, 0]])
        centers = inference.get_layer_centers(config, coordinates="detector")
        np.testing.assert_array_equal(physical[0, :, 1], centers[[0, 2, 1, 0]])
        np.testing.assert_array_equal(physical[0, :, 3], [1.0, 2.0, 3.0, 4.0])

    def test_padding_is_dropped_before_any_point(self):
        """A kept point with a negative energy ranked below the zero rows the
        sampler pads with, so it was dropped and a padding row was placed in
        a layer instead."""
        config = base_config("unused")
        points = sampled_event(z=[0.5, 2.5, 1.5, 0.0], energy=[1.0, -0.001, 3.0, 0.0])
        points[0, 3] = 0.0  # a padding row

        _, layer_ids = inference.sample_to_physical(
            points, np.array([[1, 1, 1]]), config
        )

        np.testing.assert_array_equal(layer_ids, [[0, 2, 1, -1]])

    def test_lowest_energies_go_when_there_are_too_many_points(self):
        config = base_config("unused")
        points = sampled_event(z=[0.5, 2.5, 1.5, 0.1], energy=[1.0, 2.0, 3.0, 0.5])

        physical, layer_ids = inference.sample_to_physical(
            points, np.array([[1, 1, 1]]), config
        )

        np.testing.assert_array_equal(layer_ids, [[0, 2, 1, -1]])
        np.testing.assert_array_equal(physical[0, 3], 0.0)

    def test_heights_below_zero_still_sort(self):
        """Dropped points were parked at ten times the largest height, which
        is below the others when every height is negative."""
        config = base_config("unused")
        points = sampled_event(z=[-0.5, -2.5, -1.5, -0.1], energy=[1.0, 2.0, 3.0, 0.5])

        _, layer_ids = inference.sample_to_physical(
            points, np.array([[1, 1, 1]]), config
        )

        np.testing.assert_array_equal(layer_ids, [[2, 0, 1, -1]])

    def test_the_sample_is_left_as_it_was(self):
        config = base_config("unused")
        points = sampled_event(z=[0.5, 2.5, 1.5, 0.1], energy=[1.0, 2.0, 3.0, 0.5])
        before = points.copy()

        inference.sample_to_physical(points, np.array([[1, 1, 1]]), config)

        np.testing.assert_array_equal(points, before)


# --------------------------------------------------------------------------- #
# energy_corrections
# --------------------------------------------------------------------------- #
class TestEnergyCorrections:
    def test_each_layer_sums_to_its_target(self):
        physical = np.zeros((1, 4, 4))
        physical[0, :, 3] = [1.0, 3.0, 2.0, 2.0]
        layer_ids = np.array([[0, 0, 1, 2]])
        targets = np.array([[8.0, 1.0, 0.5]])

        corrected = inference.energy_corrections(physical, layer_ids, targets)

        np.testing.assert_allclose(corrected[0, :, 3], [2.0, 6.0, 1.0, 0.5])

    def test_points_without_positive_energy_do_not_count(self):
        """They are dropped later, so counting them left the layer above its
        target once they were gone."""
        physical = np.zeros((1, 3, 4))
        physical[0, :, 3] = [1.0, 1.0, -0.5]
        layer_ids = np.array([[0, 0, 0]])

        corrected = inference.energy_corrections(physical, layer_ids, np.array([[4.0]]))

        np.testing.assert_allclose(corrected[0, :, 3], [2.0, 2.0, 0.0])
        kept = corrected[0, :, 3] > 0
        assert corrected[0, kept, 3].sum() == pytest.approx(4.0)

    def test_a_layer_without_target_energy_is_emptied(self):
        physical = np.zeros((1, 2, 4))
        physical[0, :, 3] = [1.0, 1.0]
        layer_ids = np.array([[0, 1]])

        corrected = inference.energy_corrections(
            physical, layer_ids, np.array([[3.0, 0.0]])
        )

        np.testing.assert_allclose(corrected[0, :, 3], [3.0, 0.0])


# --------------------------------------------------------------------------- #
# unshift_points
# --------------------------------------------------------------------------- #
class TestUnshiftPoints:
    def physical_points(self):
        physical = np.zeros((1, 3, 4))
        physical[0, :, 3] = 1.0
        return physical, np.array([[0, 1, 2]])

    def test_the_direction_is_found_by_name(self):
        config = base_config("unused")
        reordered = base_config("unused")
        reordered["model"]["cond_features"] = ["incident_direction", "incident_energy"]
        direction = np.array([0.3, 0.2, 0.93])
        physical, layer_ids = self.physical_points()

        expected = inference.unshift_points(
            physical.copy(), layer_ids, np.array([[50.0, *direction]]), config
        )
        found = inference.unshift_points(
            physical.copy(), layer_ids, np.array([[*direction, 50.0]]), reordered
        )

        np.testing.assert_allclose(found, expected)
        assert np.any(expected[0, 1:, [0, 2]] != 0)

    def test_needs_the_direction(self):
        config = base_config("unused")
        config["model"]["cond_features"] = ["incident_energy"]
        physical, layer_ids = self.physical_points()

        with pytest.raises(ValueError, match="incident_direction"):
            inference.unshift_points(physical, layer_ids, np.array([[50.0]]), config)


# --------------------------------------------------------------------------- #
# points_per_layer_from_target
# --------------------------------------------------------------------------- #
class TestPointsPerLayerFromTarget:
    def test_the_energy_is_that_of_the_counted_points(self):
        config = base_config("unused")
        target = np.zeros((1, 4, 4))
        # data layers start at 0, 1 and 2 along z
        target[0, :, 2] = [0.5, 0.5, 1.5, 2.5]
        target[0, :, 3] = [1.0, -0.2, 2.0, 3.0]

        points, energy = inference.points_per_layer_from_target(
            target, config, return_energy=True
        )

        np.testing.assert_array_equal(points, [[1, 1, 1]])
        np.testing.assert_allclose(energy, [[1.0, 2.0, 3.0]])
