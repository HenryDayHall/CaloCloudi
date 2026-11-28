"""
Tests for src/evaluation/standalone.py, scripts/export_torchscript.py and
scripts/run_exported_model.py.

The exported module has to give exactly the points ``UnifiedSampler`` does,
in its own layout: how many points of each layer have energy, and the points
as z, x, layer and energy. What is expected is the ``UnifiedSampler``'s
points taken to that layout by ``export_torchscript.local_points``, as the
export script checks a file. Without PointCountFM the shower half is
compared; with ``POINTCOUNTFM_PATH`` set the last tests train a small
PointCountFM model and compare the whole thing, including through the export
script.
"""

import importlib.util
import os
import sys

import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from conftest import add_diffusion_entries, base_config  # noqa: E402
from test_unified_sampler import FakePointCounts  # noqa: E402

from src.data import transforms  # noqa: E402
from src.detector_map import get_layer_centers  # noqa: E402
from src.diffusion import Diffusion, PointwiseNet_kDiffusion  # noqa: E402
from src.evaluation import standalone, unified_sampler  # noqa: E402

REPO = os.path.dirname(os.path.dirname(__file__))
N_LAYERS = 3


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def load_script(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(REPO, "scripts", f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXPORT = load_script("export_torchscript")


def with_partial_preprocessing(config):
    """The preprocessing of config/padded_allshowers-like configs: a Partial
    over the columns, with Log and Affine steps."""
    config["data"].update(
        Ymean=0.1,
        Ystd=1.5,
        Zmean=1.2,
        Zstd=0.9,
        log_Emean=-2.0,
        log_Estd=1.5,
        log_incidentE_mean=3.87,
        log_incidentE_std=0.934,
    )

    def affine(std, mean):
        return [
            ["Affine", {"inverse_scale": ["data", std], "neg_shift": ["data", mean]}]
        ]

    config["preprocessing"] = {
        "conditioning": [
            [
                "Partial",
                {
                    "split_indices": [1],
                    "components": [
                        [["Log", {"alpha": 0.5}]]
                        + affine("log_incidentE_std", "log_incidentE_mean"),
                        None,
                    ],
                },
            ]
        ],
        "features": [
            [
                "Partial",
                {
                    "split_indices": [1, 2, 3],
                    "components": [
                        affine("Xstd", "Xmean"),
                        affine("Ystd", "Ymean"),
                        affine("Zstd", "Zmean"),
                        [
                            ["Log", {"alpha": 0.001}],
                            [
                                "Affine",
                                {
                                    "scale": ["data", "log_Estd"],
                                    "shift": ["data", "log_Emean"],
                                },
                            ],
                        ],
                    ],
                },
            ]
        ],
    }
    return config


def diffusion_config(data=None, **model):
    config = with_partial_preprocessing(
        add_diffusion_entries(base_config("unused", fmt="showerdata"))
    )
    config["data"].update(data or {})
    config["model"].update(model)
    return config


# With this the untrained diffusion model gives about a quarter of its points
# no energy (zero or less), so those are dropped and not counted.
FEW_ENERGIES = {"log_Emean": 6.5}


def unified_with_fake_counts(
    config, distilled=False, batch_size=4, seed=0, rescale_energy=True
):
    torch.manual_seed(seed)
    model = Diffusion(config, distillation=distilled)
    return unified_sampler.UnifiedSampler(
        config,
        model,
        FakePointCounts(uses_labels=True),
        rescale_energy=rescale_energy,
        batch_size=batch_size,
        printer=lambda *args: None,
    )


def particles(n, seed=1):
    rng = np.random.default_rng(seed)
    energy = rng.uniform(10.0, 90.0, n)
    direction = rng.normal(size=(n, 3)) * [0.2, 0.2, 1.0] + [0.0, 0.0, 1.0]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    pdg = rng.choice([-11, 11, 22], n)
    return energy, direction, pdg


def numbers_per_layer(n, seed=2):
    rng = np.random.default_rng(seed)
    points = rng.integers(0, 6, (n, N_LAYERS))
    points[1] = 0  # an event without points
    points[4:8] = 0  # and a whole batch of them
    energies = rng.uniform(0.1, 1.0, (n, N_LAYERS))
    return points, energies


def assert_same_showers(found, expected):
    """``found``, the module's (points_per_layer, points) tensors, against the
    expected arrays."""
    counts, points = (tensor.numpy() for tensor in found)
    expected_counts, expected_points = expected
    np.testing.assert_array_equal(counts, expected_counts)
    assert points.shape == expected_points.shape
    # positions and layers come out identically; energies may differ in the
    # last bit of float32, from sums taken in another order
    np.testing.assert_array_equal(points[:, :, :3], expected_points[:, :, :3])
    np.testing.assert_allclose(points[:, :, 3], expected_points[:, :, 3], rtol=1e-6)


def reference_showers(unified, energy, direction, pdg, points, energies, seed):
    cond = unified.build_cond(energy, direction, pdg)
    torch.manual_seed(seed)
    _, detector_points = unified.showers_from_per_layer(cond, points, energies)
    return EXPORT.local_points(
        unified_sampler.pad_events(detector_points), unified.config
    )


def as_tensors(*arrays):
    return [torch.from_numpy(np.asarray(array)) for array in arrays]


# --------------------------------------------------------------------------- #
# transforms
# --------------------------------------------------------------------------- #
class TestColumnTransform:
    @pytest.mark.parametrize("part, n_columns", [("features", 4), ("conditioning", 7)])
    def test_a_partial_does_what_the_original_does(self, part, n_columns):
        config = diffusion_config()
        original = transforms.preprocessing(config, part)
        x = torch.rand(5, 11, n_columns) * 3 + 0.01

        copied = standalone.column_transform(original, n_columns)

        assert torch.equal(copied(x), original.forward(x))
        assert torch.equal(copied.inverse(x), original.inverse(x))

    def test_one_transform_over_every_column(self):
        config = base_config("unused")
        original = transforms.preprocessing(config, "features")
        x = torch.rand(3, 4)

        copied = standalone.column_transform(original, 4)

        assert torch.equal(copied(x), original.forward(x))
        assert torch.equal(copied.inverse(x), original.inverse(x))

    def test_a_scaler_has_a_value_per_column(self):
        original = transforms.compose(
            [["Log", {"alpha": 0.5}], ["StandardScaler", {"shape": [1, 3]}]]
        )
        original.sub_modules[1].mean = torch.tensor([[0.1, 0.2, 0.3]])
        original.sub_modules[1].std = torch.tensor([[1.0, 2.0, 3.0]])
        x = torch.rand(4, 3)

        copied = standalone.column_transform(original, 3)

        assert torch.equal(copied(x), original.forward(x))
        assert torch.equal(copied.inverse(x), original.inverse(x))

    def test_a_min_max_scaler(self):
        class MinMaxScaler(torch.nn.Module):
            """PointCountFM's, fitted on a constant."""

            data_min = torch.tensor([[0.03]])
            data_max = torch.tensor([[0.03]])
            target_min = -1.0
            target_max = 1.0

            def forward(self, x):
                range_val = self.data_max - self.data_min
                range_val = torch.where(
                    range_val == 0, torch.ones_like(range_val), range_val
                )
                x_norm = (x - self.data_min) / range_val
                return x_norm * (self.target_max - self.target_min) + self.target_min

        x = torch.tensor([[0.03], [0.05]])

        copied = standalone.column_transform(MinMaxScaler(), 1)

        assert torch.equal(copied(x), MinMaxScaler()(x))
        assert copied(x)[0, 0] == -1.0

    def test_none_changes_nothing(self):
        x = torch.rand(2, 5)

        assert torch.equal(standalone.column_transform(None, 5)(x), x)

    def test_an_unknown_step_is_refused(self):
        with pytest.raises(NotImplementedError, match="Clamp"):
            standalone.column_transform(transforms.compose([["Clamp"]]), 1)


# --------------------------------------------------------------------------- #
# the diffusion network
# --------------------------------------------------------------------------- #
def test_the_point_network_is_copied_exactly():
    config = add_diffusion_entries(base_config("unused"))
    torch.manual_seed(0)
    original = PointwiseNet_kDiffusion(config).eval()
    x = torch.randn(2, 9, 4)
    sigma = torch.tensor([0.3, 4.0])
    context = torch.randn(2, 4)

    copied = standalone.PointNet.from_network(original)

    with torch.no_grad():
        assert torch.equal(copied(x, sigma, context), original(x, sigma, context))


# --------------------------------------------------------------------------- #
# the export script's reference
# --------------------------------------------------------------------------- #
class TestLocalPoints:
    """``local_points`` takes ``UnifiedSampler`` points in detector
    coordinates to the layout of the exported model."""

    def test_layers_are_read_from_the_heights(self):
        config = diffusion_config()
        centers = get_layer_centers(config, coordinates="detector")
        # x, y, z, e; event 0 has points in layers 2, 0, 2, 1, event 1 none
        detector = np.zeros((2, 5, 4))
        detector[0, :4] = [
            [1.0, centers[2], 10.0, 0.1],
            [2.0, centers[0], 20.0, 0.2],
            [3.0, centers[2], 30.0, 0.3],
            [4.0, centers[1], 40.0, 0.4],
        ]

        counts, points = EXPORT.local_points(detector, config)

        np.testing.assert_array_equal(counts, [[1, 1, 2], [0, 0, 0]])
        assert points.shape == (2, 4, 4)
        # z, x, layer, e: in order of layer, otherwise as given
        np.testing.assert_array_equal(
            points[0],
            [
                [20.0, 2.0, 0.0, 0.2],
                [40.0, 4.0, 1.0, 0.4],
                [10.0, 1.0, 2.0, 0.1],
                [30.0, 3.0, 2.0, 0.3],
            ],
        )
        assert np.all(points[1] == 0)

    def test_a_point_between_layers_is_refused(self):
        config = diffusion_config()
        detector = np.zeros((1, 1, 4))
        detector[0, 0] = [0.0, 1812.0, 0.0, 1.0]

        with pytest.raises(ValueError, match="height"):
            EXPORT.local_points(detector, config)


# --------------------------------------------------------------------------- #
# the shower half, against UnifiedSampler
# --------------------------------------------------------------------------- #
VARIANTS = {
    "heun": ({}, {}),
    "heun with churn": ({}, {"s_churn": 2.0}),
    "euler": ({"sampler": "euler"}, {}),
    "consistency": ({"distilled": True}, {}),
    "pdg before direction": (
        {},
        {"cond_features": ["incident_energy", "incident_pdg", "incident_direction"]},
    ),
    "points without energy": ({"data": FEW_ENERGIES}, {}),
    "points without energy, not rescaled": (
        {"data": FEW_ENERGIES, "rescale_energy": False},
        {},
    ),
}


class TestShowers:
    @pytest.fixture(params=list(VARIANTS))
    def built(self, request):
        options, model = VARIANTS[request.param]
        config = diffusion_config(data=options.get("data"), **model)
        if "sampler" in options:
            config["sampler"] = options["sampler"]
        unified = unified_with_fake_counts(
            config,
            distilled=options.get("distilled", False),
            rescale_energy=options.get("rescale_energy", True),
        )
        generator = standalone.build_shower_generator(unified, with_point_counts=False)
        return unified, generator

    def test_eager(self, built):
        unified, generator = built
        energy, direction, pdg = particles(10)
        points, energies = numbers_per_layer(10)
        expected = reference_showers(
            unified, energy, direction, pdg, points, energies, seed=5
        )

        found = generator.showers_from_per_layer(
            *as_tensors(energy, direction, pdg, points, energies), seed=5
        )

        assert_same_showers(found, expected)

    def test_scripted(self, built):
        unified, generator = built
        energy, direction, pdg = particles(10)
        points, energies = numbers_per_layer(10)
        expected = reference_showers(
            unified, energy, direction, pdg, points, energies, seed=5
        )

        scripted = torch.jit.script(generator)
        found = scripted.showers_from_per_layer(
            *as_tensors(energy, direction, pdg, points, energies), seed=5
        )

        assert_same_showers(found, expected)


class TestShowerGenerator:
    @pytest.fixture(scope="class")
    def scripted(self):
        unified = unified_with_fake_counts(diffusion_config(data=FEW_ENERGIES))
        generator = standalone.build_shower_generator(unified, with_point_counts=False)
        return unified, torch.jit.script(generator)

    def test_survives_saving(self, scripted, tmp_path):
        _, generator = scripted
        path = str(tmp_path / "showers.pt")
        torch.jit.save(generator, path)
        args = as_tensors(*particles(6), *numbers_per_layer(6))

        loaded = torch.jit.load(path)

        expected = generator.showers_from_per_layer(*args, seed=3)
        found = loaded.showers_from_per_layer(*args, seed=3)
        assert len(found) == 2
        for found_tensor, expected_tensor in zip(found, expected):
            assert torch.equal(found_tensor, expected_tensor)

    def test_the_layout_of_the_points(self, scripted):
        _, generator = scripted
        energy, direction, pdg = particles(6)
        points, energies = numbers_per_layer(6)

        counts, found = generator.showers_from_per_layer(
            *as_tensors(energy, direction, pdg, points, energies), seed=3
        )

        assert counts.dtype == torch.int64
        assert found.dtype == torch.float32
        counts, found = counts.numpy(), found.numpy()
        assert found.shape == (6, counts.sum(axis=1).max(), 4)
        for event in range(6):
            n = counts[event].sum()
            # the points of each layer in turn, all with energy, then zeros
            np.testing.assert_array_equal(
                found[event, :n, 2], np.repeat(np.arange(N_LAYERS), counts[event])
            )
            assert np.all(found[event, :n, 3] > 0)
            assert np.all(found[event, n:] == 0)
        assert np.all(counts <= points)

    def test_points_without_energy_are_not_counted(self, scripted):
        _, generator = scripted
        points, energies = numbers_per_layer(10)

        counts, _ = generator.showers_from_per_layer(
            *as_tensors(*particles(10), points, energies), seed=5
        )

        assert 0 < counts.sum() < points.sum()

    def test_without_a_seed_the_global_state_is_used(self, scripted):
        _, generator = scripted
        args = as_tensors(*particles(6), *numbers_per_layer(6))

        torch.manual_seed(9)
        first = generator.showers_from_per_layer(*args)
        torch.manual_seed(9)
        second = generator.showers_from_per_layer(*args)

        for first_tensor, second_tensor in zip(first, second):
            assert torch.equal(first_tensor, second_tensor)

    def test_an_unknown_pdg_is_refused(self, scripted):
        _, generator = scripted
        energy, direction, pdg = particles(3)
        points, energies = numbers_per_layer(3)
        pdg[1] = 211

        with pytest.raises(Exception, match="211"):
            generator.showers_from_per_layer(
                *as_tensors(energy, direction, pdg, points, energies)
            )

    def test_without_point_counts_there_are_no_numbers_per_layer(self, scripted):
        _, generator = scripted

        with pytest.raises(Exception, match="without PointCountFM"):
            generator(*as_tensors(*particles(2)))

    def test_the_stage_seeds_are_the_unified_samplers(self, scripted):
        _, generator = scripted

        assert generator.stage_seeds(42) == unified_sampler.stage_seeds(42)


# --------------------------------------------------------------------------- #
# with a stand-in for PointCountFM: building and running the whole thing
# --------------------------------------------------------------------------- #
class FlowNet(torch.nn.Module):
    """Takes the place of PointCountFM's network: (x, t, condition) -> v."""

    def __init__(self, dim_input, dim_condition):
        super().__init__()
        self.linear = torch.nn.Linear(dim_input + 1 + dim_condition, dim_input)

    def forward(self, x, t, condition):
        return self.linear(torch.cat([x, t, condition], dim=-1))


class FakeFlowCounts(FakePointCounts):
    """Has everything build_shower_generator takes from a PointCountSampler."""

    def __init__(self):
        super().__init__(uses_labels=True)
        self.dim_input = 2 * N_LAYERS
        self.uses_nlayers = True
        self.pdg_codes = [-11, 11, 22]
        self.default_sampling_fraction = 0.5
        self.default_n_layers = N_LAYERS
        torch.manual_seed(1)
        self.model = FlowNet(self.dim_input, 1 + 1 + 1 + 3 + 3)
        self.transform_energy = transforms.compose([["Log", {"alpha": 1e-8}]])
        self.transform_fsamp = transforms.compose([["Identity"]])
        self.transform_nlayers = transforms.compose([["Identity"]])
        counts = [["Log", {"alpha": 0.5}], ["StandardScaler", {"shape": [1, 3]}]]
        self.transform_num_points = transforms.compose(counts)
        self.transform_num_points.sub_modules[1].mean.fill_(1.5)
        self.transform_energy_per_layer = transforms.compose([["Log", {"alpha": 1e-3}]])
        self.active_mask = None


@pytest.fixture
def exported(tmp_path):
    config = diffusion_config(data=FEW_ENERGIES)
    unified = unified_sampler.UnifiedSampler(
        config,
        Diffusion(config),
        FakeFlowCounts(),
        point_count_kwargs={"n_steps": 3},
        printer=lambda *args: None,
    )
    generator = torch.jit.script(standalone.build_shower_generator(unified))
    path = str(tmp_path / "showers.pt")
    torch.jit.save(generator, path)
    return path


class TestWholeGenerator:
    def test_one_shower_per_particle(self, exported):
        generator = torch.jit.load(exported)
        energy, direction, pdg = as_tensors(*particles(5))

        out = generator(energy, direction, pdg, seed=1)

        assert isinstance(out, tuple) and len(out) == 2
        counts, points = (tensor.numpy() for tensor in out)
        assert counts.shape == (5, N_LAYERS)
        assert points.shape == (5, counts.sum(axis=1).max(), 4)
        # what PointCountFM asked for, drawn as forward draws it
        asked, energy_per_layer = generator.per_layer(
            energy, direction, pdg, generator.stage_seeds(1)[0]
        )
        assert np.all(counts <= asked.numpy())
        # each layer gets the energy asked for, where it has points
        deposited = np.zeros((5, N_LAYERS))
        for event in range(5):
            real = points[event, :, 3] > 0
            assert real.sum() == counts[event].sum()
            layers = points[event, real, 2].astype(int)
            np.add.at(deposited[event], layers, points[event, real, 3])
        expected = energy_per_layer.numpy() * (counts > 0)
        np.testing.assert_allclose(deposited, expected, rtol=1e-5)

    def test_a_seed_repeats(self, exported):
        generator = torch.jit.load(exported)
        args = as_tensors(*particles(4))

        first = generator(*args, seed=7)
        second = generator(*args, seed=7)

        for first_tensor, second_tensor in zip(first, second):
            assert torch.equal(first_tensor, second_tensor)

    def test_the_runner(self, exported, tmp_path):
        runner = load_script("run_exported_model")
        output = tmp_path / "showers.npz"

        runner.main(
            [
                exported,
                "--n-events",
                "5",
                "--energy",
                "10",
                "90",
                "--pdg",
                "22",
                "11",
                "--seed",
                "3",
                "--chunk",
                "2",
                "--output",
                str(output),
            ]
        )

        with np.load(output) as f:
            assert set(f.files) == {
                "energy",
                "direction",
                "pdg",
                "points_per_layer",
                "points",
            }
            assert f["points_per_layer"].shape == (5, N_LAYERS)
            assert f["points"].shape[0] == 5
            np.testing.assert_array_equal(f["pdg"], [22, 11, 22, 11, 22])
            # the chunks are padded to one width
            np.testing.assert_array_equal(
                f["points_per_layer"].sum(axis=1),
                (f["points"][:, :, 3] > 0).sum(axis=1),
            )

    def test_the_runner_reads_particles(self, exported, tmp_path):
        runner = load_script("run_exported_model")
        energy, direction, pdg = particles(3)
        np.savez(tmp_path / "in.npz", energy=energy, direction=direction, pdg=pdg)
        output = tmp_path / "showers.npz"

        runner.main(
            [exported, "--particles", str(tmp_path / "in.npz"), "--output", str(output)]
        )

        with np.load(output) as f:
            np.testing.assert_array_equal(f["energy"], energy)


# --------------------------------------------------------------------------- #
# with the real PointCountFM
# --------------------------------------------------------------------------- #
PCFM_PATH = os.environ.get(unified_sampler.POINTCOUNTFM_PATH_VARIABLE)
HAS_PCFM = PCFM_PATH is not None and os.path.exists(
    os.path.join(PCFM_PATH, "src", "pcfm_sampler.py")
)


@pytest.fixture(scope="module")
def trained_point_counts(tmp_path_factory):
    """A PointCountFM run with labels, directions and energies per layer."""
    import h5py

    sys.path.insert(0, os.path.join(PCFM_PATH, "src"))
    from trainer import Trainer  # PointCountFM's

    tmp_path = tmp_path_factory.mktemp("pcfm")
    rng = np.random.default_rng(0)
    n = 96
    num_points = rng.poisson(4.0, (n, N_LAYERS)).astype(np.int32)
    energy, direction, pdg = particles(n)
    data_file = tmp_path / "pcfm.h5"
    with h5py.File(data_file, "w") as f:
        f["energy"] = energy[:, None].astype(np.float32)
        f["sampling_fraction"] = np.full((n, 1), 0.03, np.float32)
        f["n_layers"] = np.full((n, 1), N_LAYERS, np.int32)
        f["num_points"] = num_points
        f["energy_per_layer"] = (num_points * 0.1).astype(np.float32)
        f["directions"] = direction.astype(np.float32)
        f["labels"] = np.searchsorted([-11, 11, 22], pdg)
    config = {
        "name": "standalone",
        "data": {
            "data_file": str(data_file),
            "batch_size": 32,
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
            "transform_fsamp": [
                [
                    "MinMaxScaler",
                    {"shape": [1, 1], "target_min": -1.0, "target_max": 1.0},
                ]
            ],
            "use_label_conditioning": True,
            "num_classes": 3,
            "pdg_codes": [-11, 11, 22],
        },
        "model": {
            "name": "FullyConnected",
            "dim_input": 2 * N_LAYERS,
            "dim_condition": 9,
            "dim_time": 4,
            "hidden_dims": [16],
            "dropout": 0.1,
        },
        "training": {"epochs": 1, "optimizer": {"name": "Adam", "lr": 1e-3}},
    }
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    with open(result_dir / "conf.yaml", "w") as f:
        yaml.dump(config, f)
    Trainer(
        model_config=config["model"],
        data_config=dict(config["data"]),
        training_config=config["training"],
        device=torch.device("cpu"),
        result_dir=str(result_dir),
        use_comet=False,
    ).train()
    return result_dir


@pytest.mark.slow
@pytest.mark.skipif(not HAS_PCFM, reason="set POINTCOUNTFM_PATH to run")
def test_the_whole_generator_is_the_unified_sampler(trained_point_counts):
    config = diffusion_config(data=FEW_ENERGIES)
    torch.manual_seed(0)
    unified = unified_sampler.UnifiedSampler(
        config,
        Diffusion(config),
        unified_sampler.load_point_count_sampler(
            trained_point_counts, repo_path=PCFM_PATH
        ),
        batch_size=4,
        point_count_kwargs={"n_steps": 5},
        printer=lambda *args: None,
    )
    energy, direction, pdg = particles(12)
    out = unified.sample(energy, direction, pdg, seed=11, return_points=True)
    expected = EXPORT.local_points(out["points"], config)

    generator = torch.jit.script(standalone.build_shower_generator(unified))
    found = generator(*as_tensors(energy, direction, pdg), seed=11)

    assert_same_showers(found, expected)
    # some points PointCountFM asked for were given no energy
    assert found[0].sum() < out["points_per_layer"].sum()


@pytest.mark.slow
@pytest.mark.skipif(not HAS_PCFM, reason="set POINTCOUNTFM_PATH to run")
def test_the_export_script(trained_point_counts, tmp_path):
    config = diffusion_config(data=FEW_ENERGIES)
    config["output_path"] = str(tmp_path)
    log_dir = tmp_path / "logs" / "run"
    (log_dir / "checkpoints").mkdir(parents=True)
    with open(log_dir / "config.yaml", "w") as f:
        yaml.dump(config, f)
    model_path = log_dir / "checkpoints" / "model.pt"
    torch.save(Diffusion(config).state_dict(), model_path)
    output = tmp_path / "showers.pt"

    status = load_script("export_torchscript").main(
        [
            str(model_path),
            str(trained_point_counts),
            str(output),
            "--pcfm-repo",
            PCFM_PATH,
            "--distilled",
            "no",
            "--pcfm-steps",
            "5",
            "--check-events",
            "6",
        ]
    )

    assert status == 0
    assert output.exists()
