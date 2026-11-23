"""
Export PointCountFM + CaloCloudi as one TorchScript file.

The file runs without either repository: from Python with only torch
(``torch.jit.load``, or scripts/run_exported_model.py), or from C++ with
libtorch. See src/evaluation/standalone.py for what it holds.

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

from src.evaluation import inference, standalone, unified_sampler


def parse_arguments(args=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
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
    expected = unified.sample(energy, direction, pdg, seed=seed, return_points=True)
    with torch.no_grad():
        found = loaded(
            torch.from_numpy(np.asarray(energy, dtype=np.float64)),
            torch.from_numpy(np.asarray(direction, dtype=np.float64)),
            torch.from_numpy(np.asarray(pdg, dtype=np.int64)),
            seed=seed,
        )
    results = [
        compare(
            expected["points_per_layer"],
            found["points_per_layer"].numpy(),
            "points per layer",
            exact=True,
        ),
        compare(expected["cells"], found["cells"].numpy(), "cells", exact=False),
        compare(expected["points"], found["points"].numpy(), "points", exact=False),
    ]
    if expected["energy_per_layer"] is not None:
        results.append(
            compare(
                expected["energy_per_layer"],
                found["energy_per_layer"].numpy(),
                "energy per layer",
                exact=False,
            )
        )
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
