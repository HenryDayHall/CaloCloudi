"""
Tests for src/evaluation/unified_sampler.py.

The point count model is faked, so these run without PointCountFM; one test
at the end trains a real PointCountFM model and skips itself unless
``POINTCOUNTFM_PATH`` names a checkout with ``src/pcfm_sampler.py``.
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from conftest import add_diffusion_entries, base_config  # noqa: E402

from src.detector_map import get_layer_centers  # noqa: E402
from src.diffusion import Diffusion  # noqa: E402
from src.evaluation import inference, unified_sampler  # noqa: E402

N_LAYERS = 3  # base_config has three layers


# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #
class FakePointCounts:
    """Stands in for pcfm_sampler.PointCountSampler.

    Hands out ``points`` and ``energies`` (one row per event, repeated as
    needed), or the rows of ``draws`` on successive calls.
    """

    def __init__(
        self,
        points=((2, 1, 3),),
        energies=((0.4, 0.2, 0.6),),
        n_layers=N_LAYERS,
        uses_direction=True,
        uses_labels=False,
        draws=None,
    ):
        self.points = np.asarray(points)
        self.energies = None if energies is None else np.asarray(energies, float)
        self.n_layers = n_layers
        self.uses_direction = uses_direction
        self.uses_labels = uses_labels
        self.generates_energy_per_layer = energies is not None
        self.draws = list(draws) if draws is not None else None
        self.calls = []

    def sample(self, energies, seed=None, **kwargs):
        self.calls.append({"energies": np.asarray(energies), "seed": seed, **kwargs})
        n = len(energies)
        if self.draws is not None:
            points = np.asarray(self.draws.pop(0))
        else:
            points = np.resize(self.points, (n, self.points.shape[1]))
        out = {"num_points": points.astype(np.int32), "energy_per_layer": None}
        if self.energies is not None:
            out["energy_per_layer"] = np.resize(
                self.energies, (n, self.energies.shape[1])
            ).astype(np.float32)
        return out


class PositiveDiffusion(torch.nn.Module):
    """A diffusion model whose points all have positive energy, so every
    requested point survives and the counts can be checked exactly."""

    distillation = True

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def sample(self, cond, num_points):
        points = torch.randn(len(cond), num_points, 4)
        points[:, :, 3] = points[:, :, 3].abs() + 0.1
        return points


def config(fmt="padded"):
    return add_diffusion_entries(base_config("unused", fmt=fmt))


def make(point_counts=None, model=None, fmt="padded", **kwargs):
    cfg = config(fmt)
    if point_counts is None:
        point_counts = FakePointCounts()
    if model is None:
        model = PositiveDiffusion()
    kwargs.setdefault("printer", lambda *args: None)
    return unified_sampler.UnifiedSampler(cfg, model, point_counts, **kwargs)


def particles(n, seed=0):
    rng = np.random.default_rng(seed)
    energy = rng.uniform(10.0, 90.0, n)
    direction = np.tile([0.1, 0.2, 0.97], (n, 1))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return energy, direction


def layer_of(config, y):
    centers = get_layer_centers(config, coordinates="detector")
    return np.argmin(np.abs(y[:, None] - centers[None, :]), axis=1)


# --------------------------------------------------------------------------- #
# set up
# --------------------------------------------------------------------------- #
class TestSetUp:
    def test_the_counts_must_cover_every_layer(self):
        with pytest.raises(ValueError, match="2 layers"):
            make(FakePointCounts(points=((1, 1),), energies=((1.0, 1.0),), n_layers=2))

    def test_rescaling_needs_energies(self):
        with pytest.raises(ValueError, match="energy per layer"):
            make(FakePointCounts(energies=None))

    def test_without_rescaling_counts_alone_will_do(self):
        make(FakePointCounts(energies=None), rescale_energy=False)

    def test_a_particle_type_the_counts_cannot_see_is_warned_about(self):
        with pytest.warns(UserWarning, match="particle type"):
            make(fmt="showerdata")

    def test_the_cap_defaults_to_the_training_maximum(self):
        sampler = make()

        assert sampler.max_points_per_event == 6000


# --------------------------------------------------------------------------- #
# build_cond
# --------------------------------------------------------------------------- #
class TestBuildCond:
    def test_matches_the_layout_of_the_dataset_conditioning(self):
        sampler = make()
        energy, direction = particles(2)

        cond = sampler.build_cond(energy, direction)

        np.testing.assert_array_equal(cond[:, 0], energy)
        np.testing.assert_array_equal(cond[:, 1:], direction)

    def test_the_pdg_becomes_a_onehot(self):
        sampler = make(point_counts=FakePointCounts(uses_labels=True), fmt="showerdata")
        energy, direction = particles(2)

        cond = sampler.build_cond(energy, direction, pdg=[22, -11])

        np.testing.assert_array_equal(cond[:, 4:], [[0, 0, 1], [1, 0, 0]])

    def test_a_pdg_that_is_not_simulated_is_refused(self):
        sampler = make(point_counts=FakePointCounts(uses_labels=True), fmt="showerdata")
        energy, direction = particles(2)

        with pytest.raises(ValueError, match="211"):
            sampler.build_cond(energy, direction, pdg=[22, 211])

    def test_the_direction_needs_three_components(self):
        sampler = make()
        energy, direction = particles(2)

        with pytest.raises(ValueError, match="shape"):
            sampler.build_cond(energy, direction[:, :2])


# --------------------------------------------------------------------------- #
# per_layer
# --------------------------------------------------------------------------- #
class TestPerLayer:
    def test_extra_layers_from_the_counts_are_cut(self):
        counts = FakePointCounts(
            points=((2, 1, 3, 9),), energies=((0.4, 0.2, 0.6, 9.0),), n_layers=4
        )
        sampler = make(counts)

        points, energies = sampler.per_layer(*particles(2))

        np.testing.assert_array_equal(points, [[2, 1, 3], [2, 1, 3]])
        np.testing.assert_allclose(energies, [[0.4, 0.2, 0.6]] * 2, rtol=1e-6)

    def test_energies_are_brought_into_the_data_unit(self):
        sampler = make(energy_per_layer_scale=1e-3)

        _, energies = sampler.per_layer(*particles(1))

        np.testing.assert_allclose(energies, [[4e-4, 2e-4, 6e-4]], rtol=1e-6)

    def test_the_counts_see_what_they_are_conditioned_on(self):
        counts = FakePointCounts(uses_direction=False, uses_labels=True)
        sampler = make(counts, fmt="showerdata", point_count_kwargs={"n_steps": 7})
        energy, direction = particles(2)

        sampler.per_layer(energy, direction, pdg=[22, 11], seed=5)

        (call,) = counts.calls
        assert "directions" not in call
        np.testing.assert_array_equal(call["pdg"], [22, 11])
        assert call["seed"] == 5
        assert call["n_steps"] == 7

    def test_events_over_the_cap_are_drawn_again(self):
        counts = FakePointCounts(
            draws=[[[1, 1, 1], [9, 9, 9]], [[2, 2, 2]]], energies=((1.0, 1.0, 1.0),)
        )
        sampler = make(counts, max_points_per_event=10)

        points, _ = sampler.per_layer(*particles(2), seed=1)

        np.testing.assert_array_equal(points, [[1, 1, 1], [2, 2, 2]])
        assert len(counts.calls[1]["energies"]) == 1
        assert counts.calls[1]["seed"] != counts.calls[0]["seed"]

    def test_events_still_over_the_cap_are_scaled_down(self):
        counts = FakePointCounts(draws=[[[9, 9, 9]]] * 3, energies=((1.0, 1.0, 1.0),))
        sampler = make(counts, max_points_per_event=10, max_redraws=2)

        points, _ = sampler.per_layer(*particles(1))

        assert points.sum() <= 10
        np.testing.assert_array_equal(points, [[3, 3, 3]])


# --------------------------------------------------------------------------- #
# sample
# --------------------------------------------------------------------------- #
class TestSample:
    def test_each_layer_gets_its_points_and_its_energy(self):
        sampler = make()

        out = sampler.sample(*particles(5), seed=0, return_points=True)

        for event in range(5):
            points = out["points"][event]
            points = points[points[:, 3] > 0]
            layers = layer_of(sampler.config, points[:, 1])
            np.testing.assert_array_equal(np.bincount(layers, minlength=3), [2, 1, 3])
            sums = np.bincount(layers, weights=points[:, 3], minlength=3)
            np.testing.assert_allclose(sums, [0.4, 0.2, 0.6], rtol=1e-5)
            cells = out["cells"][event]
            assert cells[:, 3].sum() == pytest.approx(1.2, rel=1e-5)

    def test_returns_what_went_in(self):
        sampler = make()
        energy, direction = particles(4)

        out = sampler.sample(energy, direction, seed=0)

        np.testing.assert_array_equal(out["points_per_layer"], [[2, 1, 3]] * 4)
        assert out["cond"].shape == (4, 4)
        assert out["cells"].shape[0] == 4
        assert out["cells"].shape[2] == 4
        assert "points" not in out

    def test_a_seed_repeats_and_the_global_state_is_restored(self):
        sampler = make()
        torch.manual_seed(3)
        expected_next = torch.rand(1)
        torch.manual_seed(3)

        first = sampler.sample(*particles(3), seed=11)
        second = sampler.sample(*particles(3), seed=11)

        assert torch.rand(1) == expected_next
        np.testing.assert_array_equal(first["cells"], second["cells"])

    def test_the_two_stages_get_their_own_seeds(self):
        """Seeded alike, the noise of the first events' point counts would
        be the noise of their first points."""

        class RecordingDiffusion(PositiveDiffusion):
            noise = []

            def sample(self, cond, num_points):
                points = super().sample(cond, num_points)
                self.noise.append(points)
                return points

        counts = FakePointCounts()
        diffusion = RecordingDiffusion()
        sampler = make(counts, model=diffusion)

        sampler.sample(*particles(2), seed=11)

        pcfm_seed, diffusion_seed = unified_sampler.stage_seeds(11)
        assert len({11, pcfm_seed, diffusion_seed}) == 3
        assert counts.calls[0]["seed"] == pcfm_seed
        generator = torch.Generator().manual_seed(diffusion_seed)
        expected = torch.randn(diffusion.noise[0].shape, generator=generator)
        expected[:, :, 3] = expected[:, :, 3].abs() + 0.1
        assert torch.equal(diffusion.noise[0], expected)

    def test_an_event_without_points_has_no_cells(self):
        counts = FakePointCounts(
            draws=[[[0, 0, 0], [1, 0, 1]]], energies=((0.0, 0.0, 0.0),)
        )
        sampler = make(counts, rescale_energy=False)

        out = sampler.sample(*particles(2), seed=0)

        np.testing.assert_array_equal(out["cells"][0], 0)
        assert (out["cells"][1][:, 3] > 0).sum() >= 1

    def test_a_batch_without_points_skips_the_model(self):
        counts = FakePointCounts(points=((0, 0, 0),), energies=((0.0, 0.0, 0.0),))
        sampler = make(counts, batch_size=2)

        out = sampler.sample(*particles(3), seed=0)

        assert out["cells"].shape == (3, 0, 4)

    def test_runs_the_real_diffusion_model(self):
        cfg = config()
        model = Diffusion(cfg, distillation=False)
        sampler = unified_sampler.UnifiedSampler(
            cfg, model, FakePointCounts(), printer=lambda *args: None
        )

        out = sampler.sample(*particles(3), seed=0, return_points=True)

        assert out["cells"].shape[0] == 3
        assert np.isfinite(out["cells"]).all()
        assert out["points"].shape[1] <= 6

    def test_a_ready_sampler_is_used_as_it_is(self):
        cfg = config()
        ready = inference.Sampler(cfg, PositiveDiffusion())

        sampler = unified_sampler.UnifiedSampler(
            cfg, ready, FakePointCounts(), printer=lambda *args: None
        )

        assert sampler.sampler is ready


# --------------------------------------------------------------------------- #
# finding PointCountFM
# --------------------------------------------------------------------------- #
class TestLoadPointCountSampler:
    def test_needs_to_know_where_pointcountfm_is(self, monkeypatch, tmp_path):
        monkeypatch.delenv(unified_sampler.POINTCOUNTFM_PATH_VARIABLE, raising=False)

        with pytest.raises(ValueError, match="POINTCOUNTFM_PATH"):
            unified_sampler.load_point_count_sampler(tmp_path)

    def test_needs_the_sampler_module(self, tmp_path):
        (tmp_path / "src").mkdir()

        with pytest.raises(FileNotFoundError, match="pcfm_sampler.py"):
            unified_sampler.load_point_count_sampler(tmp_path, repo_path=tmp_path)


def test_pad_events():
    padded = unified_sampler.pad_events([np.ones((2, 4)), np.zeros((0, 4))])

    assert padded.shape == (2, 2, 4)
    np.testing.assert_array_equal(padded[1], 0)


# --------------------------------------------------------------------------- #
# with the real PointCountFM
# --------------------------------------------------------------------------- #
PCFM_PATH = os.environ.get(unified_sampler.POINTCOUNTFM_PATH_VARIABLE)
HAS_PCFM = PCFM_PATH is not None and os.path.exists(
    os.path.join(PCFM_PATH, "src", "pcfm_sampler.py")
)


@pytest.mark.slow
@pytest.mark.skipif(not HAS_PCFM, reason="set POINTCOUNTFM_PATH to run")
def test_with_a_trained_pointcountfm_model(tmp_path):
    import h5py
    import yaml

    sys.path.insert(0, os.path.join(PCFM_PATH, "src"))
    from trainer import Trainer  # PointCountFM's

    rng = np.random.default_rng(0)
    n = 64
    num_points = rng.poisson(4.0, (n, N_LAYERS)).astype(np.int32)
    energy, direction = particles(n)
    data_file = tmp_path / "pcfm.h5"
    with h5py.File(data_file, "w") as f:
        f["energy"] = energy[:, None].astype(np.float32)
        f["sampling_fraction"] = np.ones((n, 1), np.float32)
        f["n_layers"] = np.full((n, 1), N_LAYERS, np.int32)
        f["num_points"] = num_points
        f["energy_per_layer"] = (num_points * 0.1).astype(np.float32)
        f["directions"] = direction.astype(np.float32)
    pcfm_config = {
        "name": "unified",
        "data": {
            "data_file": str(data_file),
            "batch_size": 16,
            "batch_size_val": 16,
            "val_samples": 16,
            "use_nlayers_conditioning": True,
            "use_direction_conditioning": True,
            "use_energy_per_layer": True,
            "transform_num_points": [
                ["Log", {"alpha": 0.5}],
                ["StandardScaler", {"shape": [1, N_LAYERS]}],
            ],
            "transform_energy_per_layer": [
                ["Log", {"alpha": 0.05}],
                ["StandardScaler", {"shape": [1, N_LAYERS]}],
            ],
        },
        "model": {
            "name": "FullyConnected",
            "dim_input": 2 * N_LAYERS,
            "dim_condition": 6,
            "dim_time": 4,
            "hidden_dims": [16],
        },
        "training": {"epochs": 1, "optimizer": {"name": "Adam", "lr": 1e-3}},
    }
    result_dir = tmp_path / "pcfm_result"
    result_dir.mkdir()
    with open(result_dir / "conf.yaml", "w") as f:
        yaml.dump(pcfm_config, f)
    Trainer(
        model_config=pcfm_config["model"],
        data_config=dict(pcfm_config["data"]),
        training_config=pcfm_config["training"],
        device=torch.device("cpu"),
        result_dir=str(result_dir),
        use_comet=False,
    ).train()

    point_counts = unified_sampler.load_point_count_sampler(
        result_dir, repo_path=PCFM_PATH
    )
    sampler = unified_sampler.UnifiedSampler(
        config(),
        PositiveDiffusion(),
        point_counts,
        point_count_kwargs={"n_steps": 4},
        printer=lambda *args: None,
    )

    out = sampler.sample(energy[:8], direction[:8], seed=2, return_points=True)

    assert out["points_per_layer"].shape == (8, N_LAYERS)
    for event in range(8):
        points = out["points"][event]
        points = points[points[:, 3] > 0]
        layers = layer_of(sampler.config, points[:, 1])
        np.testing.assert_array_equal(
            np.bincount(layers, minlength=N_LAYERS), out["points_per_layer"][event]
        )
        sums = np.bincount(layers, weights=points[:, 3], minlength=N_LAYERS)
        expected = np.where(
            out["points_per_layer"][event] > 0, out["energy_per_layer"][event], 0
        )
        np.testing.assert_allclose(sums, expected, rtol=1e-5)
