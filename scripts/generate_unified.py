"""
Generate showers with PointCountFM and CaloCloudi together.

The incident particles are taken from a part of the CaloCloudi dataset; only
their energy, direction and pdg are used. PointCountFM decides the points
and energy per layer, CaloCloudi the deposits. See
src/evaluation/unified_sampler.py.

python scripts/generate_unified.py <calocloudi model.pt> <pointcountfm result dir> \\
    --pcfm-repo <PointCountFM checkout> --n-events 1000 --seed 1

Writes ``<model>_unified.h5`` beside the CaloCloudi checkpoint unless
``--output`` is given, holding the incident particles, the per-layer
numbers and the cells (``[n, n_cells, 4]``, x, y, z, e in detector
coordinates, padded with zeros).
"""

import argparse
import os

import h5py
import numpy as np

from src.evaluation import unified_sampler


def parse_arguments(args=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("model_path", help="CaloCloudi checkpoint")
    parser.add_argument("pcfm_dir", help="PointCountFM result directory")
    parser.add_argument(
        "--pcfm-repo",
        default=None,
        help="PointCountFM repository (default: $POINTCOUNTFM_PATH)",
    )
    parser.add_argument("--pcfm-checkpoint", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--n-events", type=int, default=1000)
    parser.add_argument("--data-part", default="test", choices=["train", "val", "test"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--pcfm-steps", type=int, default=100)
    parser.add_argument(
        "--bias-correction",
        action="store_true",
        help="Apply bias_correction.npz of the PointCountFM run to the counts",
    )
    parser.add_argument(
        "--energy-per-layer-scale",
        type=float,
        default=1.0,
        help="Multiplies the PointCountFM energies to reach the unit of the data",
    )
    parser.add_argument(
        "--no-rescale-energy",
        action="store_true",
        help="Keep the energies of the diffusion model instead of rescaling each "
        "layer to the PointCountFM energy",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-points", action="store_true")
    return parser.parse_args(args)


def main(args=None):
    parsed = parse_arguments(args)
    sampler = unified_sampler.UnifiedSampler.from_paths(
        parsed.model_path,
        parsed.pcfm_dir,
        point_count_repo=parsed.pcfm_repo,
        point_count_checkpoint=parsed.pcfm_checkpoint,
        energy_per_layer_scale=parsed.energy_per_layer_scale,
        rescale_energy=not parsed.no_rescale_energy,
        batch_size=parsed.batch_size,
        point_count_kwargs={
            "n_steps": parsed.pcfm_steps,
            "bias_correction": parsed.bias_correction,
        },
    )
    if hasattr(sampler.point_counts, "describe"):
        print(f"PointCountFM: {sampler.point_counts.describe()}")
    energy, direction, pdg = unified_sampler.incident_particles(
        sampler.config, parsed.data_part, total_size=parsed.n_events
    )
    print(f"Generating {len(energy)} showers")
    out = sampler.sample(
        energy, direction, pdg, seed=parsed.seed, return_points=parsed.save_points
    )

    output = parsed.output
    if output is None:
        output = os.path.splitext(parsed.model_path)[0] + "_unified.h5"
    with h5py.File(output, "w") as f:
        f["energy"] = energy
        f["direction"] = direction
        if pdg is not None:
            f["pdg"] = pdg
        f["cond"] = out["cond"]
        f["points_per_layer"] = out["points_per_layer"]
        if out["energy_per_layer"] is not None:
            f["energy_per_layer"] = out["energy_per_layer"]
        f["cells"] = out["cells"]
        if parsed.save_points:
            f["points"] = out["points"]
        f.attrs["model_path"] = os.path.abspath(parsed.model_path)
        f.attrs["pcfm_dir"] = os.path.abspath(parsed.pcfm_dir)
        f.attrs["seed"] = -1 if parsed.seed is None else parsed.seed
    total = out["cells"][:, :, 3].sum(axis=1)
    print(f"Mean visible energy per shower: {np.mean(total):.4g}")
    print(f"Saved to {output}")
    return output


if __name__ == "__main__":
    main()
