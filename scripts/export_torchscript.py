"""
Export PointCountFM + CaloCloudi as one TorchScript file that gives the
points of each shower, in shower local coordinates, and nothing else.

    points_per_layer, points = torch.jit.load("showers.pt")(energy, direction, pdg)

- ``points_per_layer``, int64 [n, n_layers]: how many points of each layer
  have energy. PointCountFM asks for a number of points per layer, but the
  diffusion model gives some of them no energy, and those are not points.
- ``points``, float32 [n, n_points, 4]: those points, each event's first and
  in order of layer, then zero rows:

      points[:, :, 0]  z in detector coordinates, mm
      points[:, :, 1]  x in detector coordinates, mm
      points[:, :, 2]  layer, from 0 for the first, held as a float
      points[:, :, 3]  energy

The positions are those the diffusion model generates, put on the detector
axes and moved along the incident direction with the depth of their layer, as
inference.unshift_points moves them. They are never placed at the heights of
the layers or binned into cells. The file runs without either repository: from
Python with only torch (``torch.jit.load``, or scripts/run_exported_model.py),
or from C++ with libtorch. See src/evaluation/standalone.py for what it holds.

python scripts/export_torchscript.py <calocloudi model.pt> <pointcountfm result dir> \\
    showers.pt --pcfm-repo <PointCountFM checkout>

Both repositories are needed here, once. The options mirror
generate_unified.py and are frozen into the file. Afterwards the file is
loaded back and run against the UnifiedSampler it came from, with the same
seed, on --check-events incident particles from the test set (or made up, if
the dataset cannot be read); the export fails if they differ.
"""

import argparse
import os
import sys

import numpy as np
import torch

from src.detector_map import get_layer_centers
from src.evaluation import inference, standalone, unified_sampler


def parse_arguments(args=None):
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("model_path", help="CaloCloudi checkpoint")
    parser.add_argument("pcfm_dir", help="PointCountFM result directory")
    parser.add_argument("output", help="TorchScript file to write")
    parser.add_argument(
        "--pcfm-repo",
        default=None,
        help="PointCountFM repository (default: $POINTCOUNTFM_PATH)",
    )
    parser.add_argument("--pcfm-checkpoint", default=None)
    parser.add_argument(
        "--distilled",
        choices=["auto", "yes", "no"],
        default="auto",
        help="Whether the CaloCloudi checkpoint is a consistency model "
        "(default: from its run)",
    )
    parser.add_argument("--pcfm-steps", type=int, default=100)
    parser.add_argument("--bias-correction", action="store_true")
    parser.add_argument("--energy-per-layer-scale", type=float, default=1.0)
    parser.add_argument("--no-rescale-energy", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--check-events",
        type=int,
        default=64,
        help="Incident particles to compare on; 0 skips the check",
    )
    parser.add_argument("--check-seed", type=int, default=1)
    return parser.parse_args(args)


def build_unified(parsed):
    """The UnifiedSampler to export, on the cpu."""
    config = inference.Sampler.get_config_from_model_path(parsed.model_path)
    config["device"] = "cpu"
    distilled = {"auto": None, "yes": True, "no": False}[parsed.distilled]
    sampler = inference.Sampler(config, parsed.model_path, distilled=distilled)
    extra = {}
    if parsed.pcfm_checkpoint is not None:
        extra["checkpoint"] = parsed.pcfm_checkpoint
    point_counts = unified_sampler.load_point_count_sampler(
        parsed.pcfm_dir, parsed.pcfm_repo, device="cpu", **extra
    )
    return unified_sampler.UnifiedSampler(
        config,
        sampler,
        point_counts,
        energy_per_layer_scale=parsed.energy_per_layer_scale,
        rescale_energy=not parsed.no_rescale_energy,
        batch_size=parsed.batch_size,
        point_count_kwargs={
            "n_steps": parsed.pcfm_steps,
            "bias_correction": parsed.bias_correction,
        },
    )


# --------------------------------------------------------------------------- #
# the check
# --------------------------------------------------------------------------- #
def check_particles(config, n_events):
    """Incident particles for the check: the test set if it can be read."""
    try:
        energy, direction, pdg = unified_sampler.incident_particles(
            config, "test", total_size=n_events
        )
        if len(energy):
            source = "the test set"
            if pdg is None:
                pdg = np.full(len(energy), config["simulate_pdgs"][0])
            return energy, direction, pdg, source
    except (OSError, KeyError, ValueError) as error:
        print(f"Cannot read the test set ({error}); making particles up")
    rng = np.random.default_rng(0)
    energy = rng.uniform(10.0, 100.0, n_events)
    # mostly along the depth of the calorimeter, which is z in data
    direction = rng.normal(0.0, 0.2, (n_events, 3)) + [0.0, 0.0, 1.0]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    pdg = np.resize(config.get("simulate_pdgs", [22]), n_events)
    return energy, direction, pdg, "made-up particles"


def local_points(points, config):
    """Points of the ``UnifiedSampler`` in the layout of the exported model.

    Only the check goes this way round: the ``UnifiedSampler`` places its
    points at the heights of the layers, so here the layer of each point is
    read back from its height.

    Parameters
    ----------
    points : np.ndarray, shape [n, width, 4]
        x, y, z, e in detector coordinates, each event's points with energy
        first, as ``UnifiedSampler.sample(..., return_points=True)`` gives.
    config : dict

    Returns
    -------
    points_per_layer : np.ndarray, int, shape [n, n_layers]
        Points with energy in each layer.
    points : np.ndarray, shape [n, n_points, 4]
        z, x, layer, e; each event's points first, in order of layer and
        otherwise in the order given, then zero rows.
    """
    points = np.asarray(points, dtype=float)
    centers = get_layer_centers(config, coordinates="detector")
    real = points[:, :, 3] > 0
    distance = np.abs(points[:, :, 1, None] - centers)
    layers = np.argmin(distance, axis=2)
    if np.any(np.min(distance, axis=2)[real] > 1e-3):
        raise ValueError("A point is not at the height of any layer")
    points_per_layer = np.zeros((len(points), len(centers)), dtype=int)
    events = []
    for i, event in enumerate(points):
        event_layers = layers[i, real[i]]
        order = np.argsort(event_layers, kind="stable")
        event = event[real[i]][order]
        points_per_layer[i] = np.bincount(event_layers, minlength=len(centers))
        events.append(
            np.stack(
                [event[:, 2], event[:, 0], event_layers[order], event[:, 3]], axis=1
            )
        )
    return points_per_layer, unified_sampler.pad_events(events)


def compare(expected, found, name, exact):
    """Largest difference between two arrays, or None if their shapes differ."""
    expected = np.asarray(expected)
    found = np.asarray(found)
    if expected.shape != found.shape:
        print(f"  {name}: shape {found.shape}, expected {expected.shape}")
        return None
    if expected.size == 0:
        print(f"  {name}: empty in both")
        return 0.0
    difference = float(np.max(np.abs(expected.astype(float) - found.astype(float))))
    scale = float(np.max(np.abs(expected))) or 1.0
    print(f"  {name}: max |difference| {difference:.3g} (largest value {scale:.3g})")
    if exact and difference != 0:
        return None
    return difference / scale


def check(unified, loaded, n_events, seed):
    energy, direction, pdg, source = check_particles(unified.config, n_events)
    print(f"Checking on {len(energy)} incident particles from {source}")
    out = unified.sample(energy, direction, pdg, seed=seed, return_points=True)
    expected_counts, expected_points = local_points(out["points"], unified.config)
    with torch.no_grad():
        counts, points = loaded(
            torch.from_numpy(np.asarray(energy, dtype=np.float64)),
            torch.from_numpy(np.asarray(direction, dtype=np.float64)),
            torch.from_numpy(np.asarray(pdg, dtype=np.int64)),
            seed=seed,
        )
    counts = counts.numpy()
    points = points.numpy()
    print(
        f"  PointCountFM asked for {int(out['points_per_layer'].sum())} points, "
        f"{int(counts.sum())} of them have energy"
    )
    results = [compare(expected_counts, counts, "points per layer", exact=True)]
    if points.shape != expected_points.shape:
        print(f"  points: shape {points.shape}, expected {expected_points.shape}")
        return False
    results += [
        compare(expected_points[:, :, 2], points[:, :, 2], "layers", exact=True),
        compare(expected_points[:, :, :2], points[:, :, :2], "z and x", exact=False),
        compare(expected_points[:, :, 3], points[:, :, 3], "energies", exact=False),
    ]
    # float32 rounding of sums taken in another order is all that may differ
    return all(result is not None and result < 1e-5 for result in results)


def main(args=None):
    parsed = parse_arguments(args)
    unified = build_unified(parsed)
    print(f"PointCountFM: {unified.point_counts.describe()}")
    generator = standalone.build_shower_generator(unified)
    scripted = torch.jit.script(generator)
    torch.jit.save(scripted, parsed.output)
    size = os.path.getsize(parsed.output) / 1e6
    print(f"Saved {parsed.output} ({size:.1f} MB)")
    if parsed.check_events <= 0:
        return 0
    loaded = torch.jit.load(parsed.output)
    if check(unified, loaded, parsed.check_events, parsed.check_seed):
        print("The exported model reproduces the UnifiedSampler")
        return 0
    print("The exported model does NOT reproduce the UnifiedSampler")
    return 1


if __name__ == "__main__":
    sys.exit(main())
