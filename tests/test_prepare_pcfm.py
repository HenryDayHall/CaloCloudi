"""
Tests for scripts/prepare_PCFMtraining.py, which writes the training file of
PointCountFM from a CaloCloudi dataset.
"""

import importlib.util
import os

import h5py
import numpy as np
import pytest
import yaml

from src.data import read_write
from src.evaluation.inference import points_per_layer_from_target

SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "scripts", "prepare_PCFMtraining.py"
)


@pytest.fixture(scope="module")
def prepare():
    spec = importlib.util.spec_from_file_location("prepare_PCFMtraining", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dataset(padded_dataset, tmp_path):
    """Three files of six events, photons and electrons, and their config."""

    def build(pdgs=(22, 11, 22, 22, 11, 22), simulate=(22, 11)):
        config, _ = padded_dataset(pdgs=list(pdgs))
        config["simulate_pdgs"] = list(simulate)
        config["data"]["contains_pdgs"] = [22, 11]
        config["data"]["incident_pdg_key"] = "pdg"
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)
        return config, config_path

    return build


def truth(config):
    """Every event of the train files, as the script should see it."""
    keys = ["energy", "p_norm_local", "pdg"]
    per_event, points = read_write.read_raw_regaxes(
        config, part="train", total_size=-1, per_event_cols=keys
    )
    num_points, energy_per_layer = points_per_layer_from_target(
        points, config, return_energy=True
    )
    return per_event, num_points, energy_per_layer


def run(prepare, config_path, tmp_path, *extra):
    output = tmp_path / "pcfm.h5"
    suggestions = prepare.main(
        [str(config_path), str(output), "--sampling-fraction", "0.5", *extra]
    )
    return output, suggestions


class TestPrepare:
    def test_writes_the_multi_geometry_layout(self, prepare, dataset, tmp_path):
        _, config_path = dataset()

        output, _ = run(prepare, config_path, tmp_path)

        with h5py.File(output, "r") as f:
            shapes = {key: f[key].shape for key in f}
            assert shapes == {
                "energy": (18, 1),
                "num_points": (18, 3),
                "energy_per_layer": (18, 3),
                "sampling_fraction": (18, 1),
                "n_layers": (18, 1),
                "directions": (18, 3),
                "labels": (18,),
            }
            np.testing.assert_array_equal(f["sampling_fraction"][:], 0.5)
            np.testing.assert_array_equal(f["n_layers"][:], 3)
            np.testing.assert_array_equal(f.attrs["pdg_codes"], [22, 11])

    def test_each_row_holds_one_event(self, prepare, dataset, tmp_path):
        """The rows are shuffled, but every column of a row is the same
        event."""
        config, config_path = dataset()
        per_event, num_points, energy_per_layer = truth(config)

        output, _ = run(prepare, config_path, tmp_path)

        with h5py.File(output, "r") as f:
            energy = f["energy"][:, 0]
            # the incident energies are all different, so they find the event
            source = np.array([np.argmin(np.abs(per_event[:, 0] - e)) for e in energy])
            assert sorted(source) == list(range(18))
            assert not np.array_equal(source, np.arange(18)), "not shuffled"
            np.testing.assert_allclose(energy, per_event[source, 0], rtol=1e-6)
            np.testing.assert_allclose(
                f["directions"][:], per_event[source, 1:4], rtol=1e-6
            )
            np.testing.assert_array_equal(f["num_points"][:], num_points[source])
            np.testing.assert_allclose(
                f["energy_per_layer"][:], energy_per_layer[source], rtol=1e-6
            )
            labels = np.where(per_event[source, 4] == 22, 0, 1)
            np.testing.assert_array_equal(f["labels"][:], labels)

    def test_reading_in_chunks_changes_nothing(self, prepare, dataset, tmp_path):
        _, config_path = dataset()
        whole, _ = run(prepare, config_path, tmp_path / "whole", "--chunk-size", "100")
        chunked, _ = run(
            prepare, config_path, tmp_path / "chunked", "--chunk-size", "4"
        )

        with h5py.File(whole, "r") as a, h5py.File(chunked, "r") as b:
            for key in a:
                np.testing.assert_array_equal(a[key][:], b[key][:])

    def test_without_shuffling_the_order_is_kept(self, prepare, dataset, tmp_path):
        config, config_path = dataset()
        per_event, _, _ = truth(config)

        output, _ = run(prepare, config_path, tmp_path, "--no-shuffle")

        with h5py.File(output, "r") as f:
            np.testing.assert_allclose(f["energy"][:, 0], per_event[:, 0], rtol=1e-6)

    def test_layers_can_be_padded(self, prepare, dataset, tmp_path):
        config, config_path = dataset()
        _, num_points, _ = truth(config)

        output, suggestions = run(
            prepare, config_path, tmp_path, "--max-layers", "5", "--no-shuffle"
        )

        with h5py.File(output, "r") as f:
            np.testing.assert_array_equal(f["num_points"][:, :3], num_points)
            np.testing.assert_array_equal(f["num_points"][:, 3:], 0)
            np.testing.assert_array_equal(f["energy_per_layer"][:, 3:], 0)
            np.testing.assert_array_equal(f["n_layers"][:], 3)
        assert suggestions["dim_input"] == 10

    def test_suggests_the_config(self, prepare, dataset, tmp_path):
        config, config_path = dataset()
        _, num_points, energy_per_layer = truth(config)

        _, suggestions = run(prepare, config_path, tmp_path)

        smallest = energy_per_layer[(num_points > 0) & (energy_per_layer > 0)].min()
        assert suggestions["energy_per_layer_log_alpha"] == pytest.approx(
            smallest / 2, rel=1e-2
        )
        assert suggestions["num_classes"] == 2
        assert suggestions["dim_condition"] == 8

    def test_only_simulated_particles_are_written(self, prepare, dataset, tmp_path):
        _, config_path = dataset(simulate=(22,))

        output, suggestions = run(prepare, config_path, tmp_path)

        with h5py.File(output, "r") as f:
            assert len(f["labels"]) == 12
            np.testing.assert_array_equal(f["labels"][:], 0)
        assert suggestions["dim_condition"] == 6

    def test_several_particles_need_the_pdg_on_disk(self, prepare, dataset, tmp_path):
        config, config_path = dataset()
        config["data"]["incident_pdg_key"] = None
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        with pytest.raises(ValueError, match="incident_pdg_key"):
            run(prepare, config_path, tmp_path)
