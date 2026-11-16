"""
Tests for src/evaluation/summarise.py.

Only the parts that run without a trained model: the observables that are
worked out from cells, and the bookkeeping around summaries cached on disk.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from conftest import base_config  # noqa: E402

from src.detector_map import get_layer_centers  # noqa: E402
from src.evaluation import summarise  # noqa: E402


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
class Singulars(summarise.SingularsMixin):
    """The mixin needs nothing from its host but a config."""

    def __init__(self, config):
        self.config = config


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def cells_along_axis(config, direction_in_data, energies):
    """One cell in each layer, placed where the axis of a shower crosses it.

    The shower enters at ``x = z = 0`` on the front face of the calorimeter
    and carries on along its incident direction, which arrives in the
    coordinates of the data and is ``(y, z, x)`` of that in the detector.
    """
    data_x, data_y, data_z = direction_in_data
    direction = np.array([data_y, data_z, data_x])
    front = config["detector"]["layer_bottom_pos"][0]
    centers = get_layer_centers(config, coordinates="detector")
    steps = (centers - front) / direction[1]
    cells = np.zeros((1, len(centers), 4))
    cells[0, :, :3] = steps[:, None] * direction[None, :]
    cells[0, :, 1] += front
    cells[0, :, 3] = energies
    return cells


# --------------------------------------------------------------------------- #
# shower_axis_directions
# --------------------------------------------------------------------------- #
class TestShowerAxisDirections:
    def test_data_xyz_becomes_detector_yzx(self):
        config = base_config("unused")
        cond = np.array([[50.0, 0.1, 0.2, 0.3]])

        directions = summarise.shower_axis_directions(config, cond)

        np.testing.assert_array_equal(directions, [[0.2, 0.3, 0.1]])

    def test_the_energy_is_not_mistaken_for_a_component(self):
        """The direction used to be read from columns ``[2, 0, 1]`` of the
        whole conditioning array, which put the incident energy on the depth
        axis."""
        config = base_config("unused")
        cond = np.array([[50.0, 0.1, 0.2, 0.3]])

        directions = summarise.shower_axis_directions(config, cond)

        assert 50.0 not in directions

    def test_follows_the_order_of_cond_features(self):
        config = base_config("unused")
        config["model"]["cond_features"] = ["incident_direction", "incident_energy"]
        cond = np.array([[0.1, 0.2, 0.3, 50.0]])

        directions = summarise.shower_axis_directions(config, cond)

        np.testing.assert_array_equal(directions, [[0.2, 0.3, 0.1]])

    def test_a_onehot_pdg_after_the_direction_is_left_out(self):
        config = base_config("unused", fmt="showerdata")
        cond = np.array([[50.0, 0.1, 0.2, 0.3, 0.0, 1.0, 0.0]])

        directions = summarise.shower_axis_directions(config, cond)

        np.testing.assert_array_equal(directions, [[0.2, 0.3, 0.1]])

    def test_a_onehot_pdg_before_the_direction_is_stepped_over(self):
        config = base_config("unused", fmt="showerdata")
        config["model"]["cond_features"] = [
            "incident_energy",
            "incident_pdg",
            "incident_direction",
        ]
        cond = np.array([[50.0, 0.0, 1.0, 0.0, 0.1, 0.2, 0.3]])

        directions = summarise.shower_axis_directions(config, cond)

        np.testing.assert_array_equal(directions, [[0.2, 0.3, 0.1]])

    def test_needs_the_direction_to_be_conditioned_on(self):
        config = base_config("unused")
        config["model"]["cond_features"] = ["incident_energy"]

        with pytest.raises(ValueError, match="incident_direction"):
            summarise.shower_axis_directions(config, np.array([[50.0]]))


# --------------------------------------------------------------------------- #
# SingularsMixin: the radial observables
# --------------------------------------------------------------------------- #
class TestRadialObservables:
    ENERGIES = np.array([1.0, 2.0, 4.0])

    @pytest.mark.parametrize(
        "direction",
        [
            [0.0, 0.0, 1.0],  # straight in
            [0.6, 0.3, 0.74],  # well off the perpendicular in both x and y
            [-0.5, 0.4, 0.77],
        ],
    )
    def test_cells_on_the_shower_axis_have_no_radius(self, direction):
        """Wherever the shower points, cells sitting on its axis belong in the
        innermost radial bin: the axis starts on the front face and runs along
        the incident direction."""
        config = base_config("unused")
        direction = unit(direction)
        cells = cells_along_axis(config, direction, self.ENERGIES)
        cond = np.array([[50.0, *direction]])

        singulars = Singulars(config)._calculate_singulars(cond, cells)

        radial_energy = singulars["radial_energy"][0]
        assert radial_energy[0] == pytest.approx(self.ENERGIES.sum())
        np.testing.assert_array_equal(radial_energy[1:], 0)
        radial_occupancies = singulars["radial_occupancies"][0]
        assert radial_occupancies[0] == len(self.ENERGIES)
        np.testing.assert_array_equal(radial_occupancies[1:], 0)

    def test_a_cell_off_the_axis_lands_in_the_bin_of_its_distance(self):
        config = base_config("unused")
        direction = unit([0.6, 0.3, 0.74])
        cells = cells_along_axis(config, direction, self.ENERGIES)
        # push the last cell 12 mm sideways, perpendicular to the axis: the
        # axis is (0.3, 0.74, 0.6) in the detector, so (0.6, 0, -0.3) is
        # perpendicular to it
        sideways = unit([0.6, 0.0, -0.3])
        cells[0, -1, :3] += 12.0 * sideways
        cond = np.array([[50.0, *direction]])

        singulars = Singulars(config)._calculate_singulars(cond, cells)

        edges = singulars["radial_energy_edges"]
        expected_bin = np.digitize(12.0, edges) - 1
        radial_energy = singulars["radial_energy"][0]
        assert radial_energy[0] == pytest.approx(self.ENERGIES[:-1].sum())
        assert radial_energy[expected_bin] == pytest.approx(self.ENERGIES[-1])

    def test_the_layer_observables_see_the_cells_where_they_are(self):
        """Only the radial observables are measured from the front face; the
        layers are still found from the true depth of each cell."""
        config = base_config("unused")
        direction = unit([0.6, 0.3, 0.74])
        cells = cells_along_axis(config, direction, self.ENERGIES)
        cond = np.array([[50.0, *direction]])

        singulars = Singulars(config)._calculate_singulars(cond, cells)

        np.testing.assert_allclose(singulars["layer_energies"][0], self.ENERGIES)
        np.testing.assert_array_equal(singulars["layer_occupancies"][0], [1, 1, 1])

    def test_the_cells_handed_in_are_not_moved(self):
        config = base_config("unused")
        direction = unit([0.6, 0.3, 0.74])
        cells = cells_along_axis(config, direction, self.ENERGIES)
        before = cells.copy()
        cond = np.array([[50.0, *direction]])

        Singulars(config)._calculate_singulars(cond, cells)

        np.testing.assert_array_equal(cells, before)


# --------------------------------------------------------------------------- #
# cached references
# --------------------------------------------------------------------------- #
def reference_without_init(cls, config):
    """Constructing a reference reads the dataset; the path needs none of it."""
    reference = object.__new__(cls)
    reference.config = config
    reference.data_part = "test"
    reference.pick_events = None
    reference.total_size = 1000
    return reference


class TestReferenceCachePath:
    def config(self, tmp_path):
        config = base_config(str(tmp_path / "photons_{}.h5"))
        config["output_path"] = str(tmp_path / "out")
        return config

    def test_the_summary_reference_carries_its_version(self, tmp_path):
        """A reference written before the radial observables were moved onto
        the shower axis must not be picked up again, so the name changed."""
        reference = reference_without_init(
            summarise.ReferenceSummary, self.config(tmp_path)
        )

        path = reference.get_output_path()

        assert os.path.basename(path) == "pretest_Total1000_NoPick_v2.npz"
        assert os.path.dirname(path) == str(
            tmp_path / "out" / "precalculated_reference" / "photons_"
        )

    def test_the_emd_reference_keeps_its_name(self, tmp_path):
        reference = reference_without_init(
            summarise.EMDCalculator, self.config(tmp_path)
        )

        path = reference.get_output_path()

        assert os.path.basename(path) == "emdtest_Total1000_NoPick.npz"

    def test_the_version_follows_the_picked_events(self, tmp_path):
        reference = reference_without_init(
            summarise.ReferenceSummary, self.config(tmp_path)
        )
        reference.pick_events = [3, 5]

        path = reference.get_output_path()

        assert os.path.basename(path) == "pretest_Total1000_Pick3-5_v2.npz"

    def test_different_picks_get_different_files(self, tmp_path):
        """The picked events were run together, so [3, 5] and [35] shared a
        file."""
        reference = reference_without_init(
            summarise.ReferenceSummary, self.config(tmp_path)
        )
        reference.pick_events = [3, 5]
        first = reference.get_output_path()
        reference.pick_events = [35]
        second = reference.get_output_path()

        assert first != second


# --------------------------------------------------------------------------- #
# complete_model
# --------------------------------------------------------------------------- #
class TestCompleteModel:
    @pytest.fixture
    def summaries(self, mocker):
        model_summary = mocker.patch.object(
            summarise.ModelSummary, "from_model_path", autospec=True
        )
        mocker.patch.object(summarise.ReferenceSummary, "from_model_path")
        return model_summary

    def test_a_model_without_a_summary_is_summarised(self, tmp_path, summaries):
        model_path = str(tmp_path / "2026_model.pt")

        summarise.complete_model(model_path, 10)

        summaries.assert_called_once_with(model_path, data_part="test", total_size=10)

    def test_an_existing_summary_is_left_alone(self, tmp_path, summaries):
        model_path = str(tmp_path / "2026_model.pt")
        (tmp_path / "2026_model_summary.npz").touch()

        summarise.complete_model(model_path, 10)

        summaries.assert_not_called()

    def test_force_redoes_an_existing_summary(self, tmp_path, summaries):
        model_path = str(tmp_path / "2026_model.pt")
        (tmp_path / "2026_model_summary.npz").touch()

        summarise.complete_model(model_path, 10, force=True)

        # and force itself is not passed on to the summary
        summaries.assert_called_once_with(model_path, data_part="test", total_size=10)

    def test_force_reaches_the_ema_model_too(self, tmp_path, summaries):
        model_path = str(tmp_path / "2026_model.pt")
        ema_model_path = str(tmp_path / "2026_ema_model.pt")
        (tmp_path / "2026_ema_model.pt").touch()
        (tmp_path / "2026_model_summary.npz").touch()
        (tmp_path / "2026_ema_model_summary.npz").touch()

        summarise.complete_model(model_path, 10, force=True, rescale_energy=False)

        assert [call.args[0] for call in summaries.call_args_list] == [
            model_path,
            ema_model_path,
        ]

    def test_each_kind_of_summary_has_its_own_file(self, tmp_path, summaries):
        """A plain summary on disk does not stand in for a rescaled one."""
        model_path = str(tmp_path / "2026_model.pt")
        (tmp_path / "2026_model_summary.npz").touch()

        summarise.complete_model(model_path, 10, rescale_energy=True)

        summaries.assert_called_once_with(
            model_path, data_part="test", total_size=10, rescale_energy=True
        )
