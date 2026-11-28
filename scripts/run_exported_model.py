"""
Generate showers from an exported PointCountFM + CaloCloudi model.

Standalone: needs torch and numpy (h5py only to write .h5), not the
CaloCloudi or PointCountFM repositories, so it can be copied anywhere along
with the .pt file written by scripts/export_torchscript.py.

    # 1000 photons of 10 to 100 GeV along the depth of the calorimeter
    python run_exported_model.py showers.pt --n-events 1000 --energy 10 100 \\
        --direction 0 0 1 --pdg 22 --seed 1 --output showers.npz

    # given incident particles: arrays energy [n], direction [n, 3], pdg [n]
    python run_exported_model.py showers.pt --particles particles.npz \\
        --output showers.h5

Energies are in the unit of the CaloCloudi data, directions in its
coordinates. The output holds the incident particles and what the model
gives: ``points_per_layer`` ([n, n_layers], the points with energy in each
layer) and ``points`` ([n, n_points, 4]: z and x in detector coordinates in
mm, layer, energy; each event's points in order of layer, zero padded).

From Python directly:

    generator = torch.jit.load("showers.pt")
    points_per_layer, points = generator(energy, direction, pdg, seed=1)
"""

import argparse
import time

import numpy as np
import torch


def parse_arguments(args=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("model", help="TorchScript file from export_torchscript.py")
    parser.add_argument("--output", required=True, help=".npz, or .h5 with h5py")
    parser.add_argument(
        "--particles",
        default=None,
        help="File (.npz or .h5) with energy [n], direction [n, 3] and pdg [n]",
    )
    parser.add_argument("--n-events", type=int, default=100)
    parser.add_argument(
        "--energy",
        type=float,
        nargs="+",
        default=[50.0],
        help="One energy, or a range to draw uniformly from",
    )
    parser.add_argument("--direction", type=float, nargs=3, default=[0.0, 0.0, 1.0])
    parser.add_argument(
        "--pdg", type=int, nargs="+", default=[22], help="Cycled through the events"
    )
    parser.add_argument("--seed", type=int, default=-1, help="< 0: not repeatable")
    parser.add_argument("--chunk", type=int, default=1000, help="Events per call")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(args)


def read_particles(path):
    if path.endswith((".h5", ".hdf5")):
        import h5py

        with h5py.File(path, "r") as f:
            return f["energy"][:], f["direction"][:], f["pdg"][:]
    with np.load(path) as f:
        return f["energy"], f["direction"], f["pdg"]


def make_particles(parsed):
    rng = np.random.default_rng(parsed.seed if parsed.seed >= 0 else None)
    n = parsed.n_events
    if len(parsed.energy) == 1:
        energy = np.full(n, parsed.energy[0])
    elif len(parsed.energy) == 2:
        energy = rng.uniform(parsed.energy[0], parsed.energy[1], n)
    else:
        raise ValueError("--energy takes one value or a range of two")
    direction = np.asarray(parsed.direction, dtype=float)
    direction = np.tile(direction / np.linalg.norm(direction), (n, 1))
    pdg = np.resize(np.asarray(parsed.pdg, dtype=np.int64), n)
    return energy, direction, pdg


def pad_to(arrays, axis_width):
    """Concatenate [n_i, w_i, ...] arrays along the first axis, zero padding
    the second to ``axis_width``."""
    padded = []
    for array in arrays:
        shape = list(array.shape)
        shape[1] = axis_width
        out = np.zeros(shape, dtype=array.dtype)
        out[:, : array.shape[1]] = array
        padded.append(out)
    return np.concatenate(padded)


def save(path, arrays):
    if path.endswith((".h5", ".hdf5")):
        import h5py

        with h5py.File(path, "w") as f:
            for key, value in arrays.items():
                f.create_dataset(key, data=value, compression="gzip")
    else:
        np.savez_compressed(path, **arrays)


def main(args=None):
    parsed = parse_arguments(args)
    generator = torch.jit.load(parsed.model, map_location=parsed.device).eval()
    if parsed.particles is not None:
        energy, direction, pdg = read_particles(parsed.particles)
    else:
        energy, direction, pdg = make_particles(parsed)
    energy = np.asarray(energy, dtype=np.float64).reshape(-1)
    direction = np.asarray(direction, dtype=np.float64).reshape(-1, 3)
    pdg = np.asarray(pdg, dtype=np.int64).reshape(-1)
    n = len(energy)

    counts, points = [], []
    start_time = time.time()
    for chunk, start in enumerate(range(0, n, parsed.chunk)):
        stop = min(start + parsed.chunk, n)
        seed = parsed.seed + chunk if parsed.seed >= 0 else -1
        with torch.no_grad():
            chunk_counts, chunk_points = generator(
                torch.from_numpy(energy[start:stop]),
                torch.from_numpy(direction[start:stop]),
                torch.from_numpy(pdg[start:stop]),
                seed=seed,
            )
        counts.append(chunk_counts.cpu().numpy())
        points.append(chunk_points.cpu().numpy())
        print(f"{stop}/{n} showers, {time.time() - start_time:.1f} s")

    width = max([chunk.shape[1] for chunk in points], default=0)
    save(
        parsed.output,
        {
            "energy": energy,
            "direction": direction,
            "pdg": pdg,
            "points_per_layer": np.concatenate(counts),
            "points": pad_to(points, width),
        },
    )
    print(f"Saved {n} showers to {parsed.output}")


if __name__ == "__main__":
    main()
