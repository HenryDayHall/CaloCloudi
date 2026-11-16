"""
Write a PointCountFM training file from a CaloCloudi dataset.

PointCountFM learns, per incident particle, the number of points and the
energy in each layer; CaloCloudi's unified sampler
(src/evaluation/unified_sampler.py) then asks it for those numbers. This
script counts them in the showers of a CaloCloudi dataset and writes them in
the layout of the PointCountFM ``multi-geometry`` branch:

- ``energy`` (n, 1): incident energy, as in the CaloCloudi data
- ``num_points`` (n, L): points with positive energy in each layer
- ``energy_per_layer`` (n, L): their summed energy, same unit as the data
- ``sampling_fraction`` (n, 1): the value given on the command line
- ``n_layers`` (n, 1): the number of layers of the detector
- ``directions`` (n, 3): incident direction, in CaloCloudi data coordinates
- ``labels`` (n,): index of the incident pdg in ``simulate_pdgs``; the codes
  are in the ``pdg_codes`` attribute

Layers are those of ``config["data"]["layer_bottom_pos"]``, found the same
way ``inference.points_per_layer_from_target`` finds them. The events are
shuffled, since PointCountFM takes its validation split from the end of the
file. At the end the script prints the numbers a PointCountFM config needs;
config/calocloudi/scratch.yaml in PointCountFM is a template.

python scripts/prepare_PCFMtraining.py config/showerdata.yaml data/pcfm.h5 \\
    --sampling-fraction 1.0
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import yaml

from src.data import read_write
from src.evaluation.inference import points_per_layer_from_target


def parse_arguments(args: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a PointCountFM training file from a CaloCloudi dataset"
    )
    parser.add_argument(
        "config", type=Path, help="CaloCloudi config describing the dataset"
    )
    parser.add_argument("output_file", type=Path, help="HDF5 file to write")
    parser.add_argument(
        "--sampling-fraction",
        type=float,
        required=True,
        help="Sampling fraction of the calorimeter, a condition of PointCountFM. "
        "It only matters when fine-tuning a model pre-trained on several "
        "detectors; then use the value its pre-training would have used.",
    )
    parser.add_argument(
        "--data-part",
        default="train",
        choices=["train", "val", "test"],
        help="Files of the dataset to read (default: train)",
    )
    parser.add_argument(
        "--max-layers",
        type=int,
        default=None,
        help="Pad the per-layer columns with empty layers up to this many, "
        "e.g. to match a pre-trained PointCountFM model",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2000,
        help="Events read at once (default: 2000)",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed of the shuffle (default: 0)"
    )
    parser.add_argument(
        "--no-shuffle", action="store_true", help="Keep the order of the dataset"
    )
    return parser.parse_args(args)


def per_event_columns(config):
    """On-disk keys to read for each event, and whether the pdg is among them."""
    keys = [
        config["data"]["incident_energy_key"],
        config["data"]["incident_direction_key"],
    ]
    pdg_key = config["data"].get("incident_pdg_key")
    if pdg_key is not None:
        keys.append(pdg_key)
    return keys, pdg_key is not None


def pdg_labels(pdgs, pdg_codes):
    """Index of each pdg in ``pdg_codes``."""
    pdgs = np.asarray(pdgs).reshape(-1).astype(int)
    lookup = {int(code): i for i, code in enumerate(pdg_codes)}
    unknown = sorted(set(pdgs.tolist()) - set(lookup))
    if unknown:
        raise ValueError(f"pdgs {unknown} are not among simulate_pdgs {pdg_codes}")
    return np.array([lookup[p] for p in pdgs], dtype=np.int64)


def read_chunk(config, part, picks, keys, has_pdg, pdg_codes):
    per_event, points = read_write.read_raw_regaxes(
        config, part=part, pick_events=picks, per_event_cols=keys
    )
    energy = per_event[:, 0]
    directions = per_event[:, 1:4]
    if has_pdg:
        labels = pdg_labels(per_event[:, 4], pdg_codes)
    else:
        labels = np.zeros(len(energy), dtype=np.int64)
    num_points, energy_per_layer = points_per_layer_from_target(
        points, config, return_energy=True
    )
    return energy, directions, labels, num_points, energy_per_layer


def main(args: list[str] | None = None) -> dict:
    parsed = parse_arguments(args)
    with open(parsed.config, "r") as f:
        config = yaml.safe_load(f)

    pdg_codes = [int(code) for code in config["simulate_pdgs"]]
    keys, has_pdg = per_event_columns(config)
    if not has_pdg and len(pdg_codes) > 1:
        raise ValueError(
            f"simulate_pdgs is {pdg_codes} but the data has no incident_pdg_key, "
            "so the particle of each event is unknown"
        )
    n_layers = len(config["data"]["layer_bottom_pos"])
    width = n_layers if parsed.max_layers is None else parsed.max_layers
    if width < n_layers:
        raise ValueError(f"--max-layers {width} is less than the {n_layers} layers")

    n_per_file, _ = read_write.event_idxs_in_part(config, parsed.data_part)
    n_events = int(np.sum(n_per_file))
    if n_events == 0:
        raise ValueError(f"No events in the {parsed.data_part} files")
    print(f"Reading {n_events} events, {n_layers} layers")

    if parsed.no_shuffle:
        destination = np.arange(n_events)
    else:
        destination = np.random.default_rng(parsed.seed).permutation(n_events)

    smallest_energy = np.inf
    totals = np.zeros(2)
    parsed.output_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(parsed.output_file, "w") as out:
        datasets = {
            "energy": out.create_dataset("energy", (n_events, 1), dtype="f4"),
            "num_points": out.create_dataset(
                "num_points", (n_events, width), dtype="i4"
            ),
            "energy_per_layer": out.create_dataset(
                "energy_per_layer", (n_events, width), dtype="f4"
            ),
            "directions": out.create_dataset("directions", (n_events, 3), dtype="f4"),
            "labels": out.create_dataset("labels", (n_events,), dtype="i8"),
        }
        out["sampling_fraction"] = np.full(
            (n_events, 1), parsed.sampling_fraction, dtype="f4"
        )
        out["n_layers"] = np.full((n_events, 1), n_layers, dtype="i4")
        out.attrs["pdg_codes"] = np.array(pdg_codes)
        out.attrs["calocloudi_config"] = str(parsed.config)
        out.attrs["data_part"] = parsed.data_part

        for start in range(0, n_events, parsed.chunk_size):
            stop = min(start + parsed.chunk_size, n_events)
            print(f"Events {start} to {stop}")
            energy, directions, labels, num_points, energy_per_layer = read_chunk(
                config,
                parsed.data_part,
                np.arange(start, stop),
                keys,
                has_pdg,
                pdg_codes,
            )
            occupied = energy_per_layer[num_points > 0]
            if np.any(occupied > 0):
                smallest_energy = min(smallest_energy, occupied[occupied > 0].min())
            totals += [num_points.sum(), len(num_points)]

            padded_points = np.zeros((stop - start, width), dtype=np.int32)
            padded_points[:, :n_layers] = num_points
            padded_energy = np.zeros((stop - start, width), dtype=np.float32)
            padded_energy[:, :n_layers] = energy_per_layer
            # h5py writes rows in increasing order only
            rows = destination[start:stop]
            order = np.argsort(rows)
            rows = rows[order]
            datasets["energy"][rows] = energy[order, None]
            datasets["num_points"][rows] = padded_points[order]
            datasets["energy_per_layer"][rows] = padded_energy[order]
            datasets["directions"][rows] = directions[order]
            datasets["labels"][rows] = labels[order]

    suggestions = {
        "n_events": n_events,
        "n_layers": width,
        "dim_input": 2 * width,
        "num_classes": len(pdg_codes),
        "pdg_codes": pdg_codes,
        "energy_per_layer_log_alpha": float(f"{smallest_energy / 2:.3g}"),
        "mean_points_per_event": totals[0] / totals[1],
    }
    use_labels = len(pdg_codes) > 1
    # energy, sampling fraction, n_layers, direction and the pdg one-hot
    suggestions["dim_condition"] = 6 + (len(pdg_codes) if use_labels else 0)
    print(f"Saved to {parsed.output_file}")
    print("For the PointCountFM config:")
    print(f"  data.data_file: {parsed.output_file}")
    print("  data.use_energy_per_layer: true")
    print(f"  data.transform_num_points StandardScaler shape: [1, {width}]")
    print(
        "  data.transform_energy_per_layer: "
        f"[[Log, {{alpha: {suggestions['energy_per_layer_log_alpha']}}}], "
        f"[StandardScaler, {{shape: [1, {width}]}}]]"
    )
    if use_labels:
        print("  data.use_label_conditioning: true")
        print(f"  data.num_classes: {len(pdg_codes)}")
        print(f"  data.pdg_codes: {pdg_codes}")
    print(f"  model.dim_input: {2 * width}")
    print(
        f"  model.dim_condition: {suggestions['dim_condition']} "
        "(with use_nlayers_conditioning and use_direction_conditioning)"
    )
    print(
        f"  {n_events} events, {suggestions['mean_points_per_event']:.1f} points each"
    )
    return suggestions


if __name__ == "__main__":
    main()
