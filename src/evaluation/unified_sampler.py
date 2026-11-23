"""
Generate showers from incident particles alone.

CaloCloudi turns a number of points and an energy per layer into a shower;
it does not decide those numbers itself. PointCountFM generates them. The
``UnifiedSampler`` here chains the two: from the energy, direction and
particle type of each incident particle it asks PointCountFM for the points
and energy per layer, then runs the diffusion model and places the result in
the detector, the same way ``summarise.ModelSummary.add_model`` does with
numbers taken from Geant4.

PointCountFM is a separate repository. It needs the ``src/pcfm_sampler.py``
module (``PointCountSampler``), and a model trained with
``data.use_energy_per_layer`` to supply energies; see
``scripts/prepare_PCFMtraining.py`` for its training file. Point to the
repository with ``repo_path`` or the ``POINTCOUNTFM_PATH`` environment
variable.
"""

import importlib
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

from . import inference

POINTCOUNTFM_PATH_VARIABLE = "POINTCOUNTFM_PATH"
SEED_BOUND = 2**62


def stage_seeds(seed):
    """Seeds for the point count and the diffusion stage, drawn from ``seed``.

    The two stages need different streams of random numbers: seeded alike,
    the noise of the first events' point counts would be the noise of their
    first points.
    """
    generator = torch.Generator().manual_seed(int(seed))
    seeds = torch.randint(0, SEED_BOUND, (2,), generator=generator)
    return int(seeds[0]), int(seeds[1])


def load_point_count_sampler(model_dir, repo_path=None, device="cpu", **kwargs):
    """Load a trained PointCountFM model through its ``PointCountSampler``.

    Parameters
    ----------
    model_dir : str or Path
        Result directory of the PointCountFM training run.
    repo_path : str or Path, optional
        PointCountFM repository; defaults to ``$POINTCOUNTFM_PATH``.
    device : str
    **kwargs
        Passed on to ``PointCountSampler``, e.g. ``checkpoint``.

    Returns
    -------
    pcfm_sampler.PointCountSampler
    """
    if repo_path is None:
        repo_path = os.environ.get(POINTCOUNTFM_PATH_VARIABLE)
    if repo_path is None:
        raise ValueError(
            "Where is PointCountFM? Pass repo_path or set "
            f"${POINTCOUNTFM_PATH_VARIABLE} to the repository"
        )
    source = Path(repo_path).expanduser().resolve() / "src"
    if not (source / "pcfm_sampler.py").exists():
        raise FileNotFoundError(
            f"No {source / 'pcfm_sampler.py'}; this needs a PointCountFM "
            "checkout that has PointCountSampler"
        )
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    pcfm_sampler = importlib.import_module("pcfm_sampler")
    return pcfm_sampler.PointCountSampler(model_dir, device=device, **kwargs)


def incident_particles(config, data_part="test", total_size=None, pick_events=None):
    """Energy, direction and pdg of events of a dataset.

    The events are chosen as ``Sampler.get_cond`` chooses them, so with the
    same arguments they are the events a ``ReferenceSummary`` describes.

    Returns
    -------
    energy : np.ndarray, shape [n]
    direction : np.ndarray, shape [n, 3]
    pdg : np.ndarray, shape [n], or None if the data has no pdg
    """
    keys = [
        config["data"]["incident_energy_key"],
        config["data"]["incident_direction_key"],
    ]
    pdg_key = config["data"].get("incident_pdg_key")
    if pdg_key is not None:
        keys.append(pdg_key)
    if total_size is None and pick_events is None:
        total_size = -1
    per_event, _ = inference.read_write.read_raw_regaxes(
        config,
        part=data_part,
        pick_events=pick_events,
        total_size=total_size,
        per_event_cols=keys,
    )
    pdg = per_event[:, 4].astype(int) if pdg_key is not None else None
    return per_event[:, 0], per_event[:, 1:4], pdg


def pad_events(events, width=None):
    """Stack per-event ``[n_i, 4]`` arrays into ``[n_events, width, 4]``,
    padded with zeros at the back."""
    if width is None:
        width = max([len(event) for event in events], default=0)
    padded = np.zeros((len(events), width, 4))
    for i, event in enumerate(events):
        padded[i, : len(event)] = event
    return padded


class UnifiedSampler:
    """PointCountFM for the numbers per layer, then CaloCloudi for the shower.

    Parameters
    ----------
    config : dict
        CaloCloudi configuration of the diffusion model.
    model : str, Diffusion or inference.Sampler
        The diffusion model, as a checkpoint path, a built model, or a
        ready ``inference.Sampler``.
    point_counts : object
        Supplies the numbers per layer; normally a ``PointCountSampler`` from
        ``load_point_count_sampler``. Anything with its ``sample`` method and
        its ``n_layers``, ``uses_direction``, ``uses_labels`` and
        ``generates_energy_per_layer`` attributes will do.
    energy_per_layer_scale : float
        Multiplies the energies from ``point_counts`` to bring them into the
        unit of the CaloCloudi data (e.g. 1e-3 if the counts model was trained
        in MeV on GeV showers). Files written by ``prepare_PCFMtraining.py``
        share the unit already.
    rescale_energy : bool
        Rescale the energies of the points so each layer sums to the energy
        from ``point_counts``. Needs a model that generates energies.
    max_points_per_event : int, optional
        Events asking for more points in total are drawn again, up to
        ``max_redraws`` times, then scaled down to this. Defaults to
        ``config["training"]["max_points_per_event"]``; the diffusion model
        never saw more and the batch is generated at the largest count.
    max_redraws : int
    batch_size : int
        Events run through the diffusion model at once. Its sample is culled
        to each event's count from the largest count in the batch, so the
        batch size is part of the result; 32 matches ``ModelSummary``.
    point_count_kwargs : dict, optional
        Extra arguments for ``point_counts.sample``, e.g. ``n_steps`` or
        ``bias_correction``.
    printer : callable
    """

    def __init__(
        self,
        config,
        model,
        point_counts,
        energy_per_layer_scale=1.0,
        rescale_energy=True,
        max_points_per_event=None,
        max_redraws=10,
        batch_size=32,
        point_count_kwargs=None,
        printer=print,
    ):
        self.config = config
        if isinstance(model, inference.Sampler):
            self.sampler = model
        else:
            self.sampler = inference.Sampler(config, model)
        self.point_counts = point_counts
        self.energy_per_layer_scale = energy_per_layer_scale
        self.rescale_energy = rescale_energy
        if rescale_energy and not point_counts.generates_energy_per_layer:
            raise ValueError(
                "rescale_energy needs a point count model that generates the "
                "energy per layer (PointCountFM data.use_energy_per_layer); "
                "pass rescale_energy=False to keep the diffusion energies"
            )
        if max_points_per_event is None:
            max_points_per_event = config["training"]["max_points_per_event"]
        self.max_points_per_event = int(max_points_per_event)
        self.max_redraws = max_redraws
        self.batch_size = batch_size
        self.point_count_kwargs = dict(point_count_kwargs or {})
        self.printer = printer

        self.n_layers = len(config["data"]["layer_bottom_pos"])
        n_detector_layers = len(config["detector"]["layer_bottom_pos"])
        if n_detector_layers != self.n_layers:
            raise ValueError(
                f"The config has {self.n_layers} layers in data and "
                f"{n_detector_layers} in detector"
            )
        if point_counts.n_layers < self.n_layers:
            raise ValueError(
                f"The point count model gives {point_counts.n_layers} layers, "
                f"CaloCloudi needs {self.n_layers}"
            )
        self.cond_features = list(config["model"]["cond_features"])
        if "incident_direction" not in self.cond_features:
            raise ValueError(
                "Placing the showers needs incident_direction among "
                "config['model']['cond_features']"
            )
        simulated = config.get("simulate_pdgs", [])
        if len(simulated) > 1 and not point_counts.uses_labels:
            warnings.warn(
                f"CaloCloudi simulates the pdgs {simulated}, but the point "
                "count model does not know the particle type; every particle "
                "gets the same distribution of points per layer"
            )

    @classmethod
    def from_paths(
        cls,
        model_path,
        point_count_dir,
        point_count_repo=None,
        distilled=None,
        point_count_checkpoint=None,
        **kwargs,
    ):
        """Load both models from disk.

        Parameters
        ----------
        model_path : str
            CaloCloudi checkpoint inside its log directory.
        point_count_dir : str
            PointCountFM result directory.
        point_count_repo : str, optional
            PointCountFM repository, else ``$POINTCOUNTFM_PATH``.
        distilled : bool, optional
            See ``inference.Sampler``.
        point_count_checkpoint : str, optional
            Checkpoint file name in ``point_count_dir``.
        **kwargs
            Passed on to the constructor.
        """
        config = inference.Sampler.get_config_from_model_path(model_path)
        sampler = inference.Sampler(config, model_path, distilled=distilled)
        extra = {}
        if point_count_checkpoint is not None:
            extra["checkpoint"] = point_count_checkpoint
        point_counts = load_point_count_sampler(
            point_count_dir, point_count_repo, device=config["device"], **extra
        )
        return cls(config, sampler, point_counts, **kwargs)

    # ------------------------------------------------------------------ #
    # conditions
    # ------------------------------------------------------------------ #
    def build_cond(self, energy, direction, pdg=None):
        """The conditioning array of the diffusion model, in data coordinates.

        The same array ``Sampler.get_cond`` reads from a dataset: features in
        the order of ``cond_features``, the pdg one-hot over
        ``simulate_pdgs``.

        Parameters
        ----------
        energy : array-like, shape [n]
            Incident energy, as in the data.
        direction : array-like, shape [n, 3]
            Incident direction, in the coordinates of the data.
        pdg : array-like, shape [n], optional
            Needed if ``incident_pdg`` is conditioned on.
        """
        energy = np.asarray(energy, dtype=float).reshape(-1)
        n = len(energy)
        direction = np.asarray(direction, dtype=float)
        if direction.shape != (n, 3):
            raise ValueError(
                f"direction must have shape ({n}, 3), not {direction.shape}"
            )
        columns = []
        for feature in self.cond_features:
            if feature == "incident_energy":
                columns.append(energy[:, None])
            elif feature == "incident_direction":
                columns.append(direction)
            elif feature == "incident_pdg":
                if pdg is None:
                    raise ValueError("The model is conditioned on the pdg; pass it")
                pdg = np.asarray(pdg).reshape(-1)
                unknown = sorted(set(pdg.tolist()) - set(self.config["simulate_pdgs"]))
                if unknown:
                    raise ValueError(
                        f"pdgs {unknown} are not among simulate_pdgs "
                        f"{self.config['simulate_pdgs']}"
                    )
                columns.append(pdg[:, None].astype(float))
            else:
                raise NotImplementedError(f"Unknown conditioning feature {feature}")
        cond = np.concatenate(columns, axis=1)
        return inference.pdg_to_onehot_in_full_cond(self.config, cond)

    # ------------------------------------------------------------------ #
    # numbers per layer
    # ------------------------------------------------------------------ #
    def _ask_point_counts(self, energy, direction, pdg, seed):
        kwargs = dict(self.point_count_kwargs)
        if self.point_counts.uses_direction:
            kwargs["directions"] = direction
        if self.point_counts.uses_labels:
            if pdg is None:
                raise ValueError("The point count model needs the pdg; pass it")
            kwargs["pdg"] = pdg
        out = self.point_counts.sample(energy, seed=seed, **kwargs)
        points = np.asarray(out["num_points"])[:, : self.n_layers]
        energies = out.get("energy_per_layer")
        if energies is not None:
            energies = (
                np.asarray(energies, dtype=float)[:, : self.n_layers]
                * self.energy_per_layer_scale
            )
        return points.astype(int), energies

    def per_layer(self, energy, direction, pdg=None, seed=None):
        """Points and energy per layer for each incident particle.

        Events over ``max_points_per_event`` in total are drawn again with
        fresh seeds; any still over after ``max_redraws`` are scaled down.

        Returns
        -------
        points_per_layer : np.ndarray, int, shape [n, n_layers]
        energy_per_layer : np.ndarray, shape [n, n_layers], or None
        """
        energy = np.asarray(energy, dtype=float).reshape(-1)
        direction = np.asarray(direction, dtype=float)
        if pdg is not None:
            pdg = np.asarray(pdg).reshape(-1)
        points, energies = self._ask_point_counts(energy, direction, pdg, seed)
        cap = self.max_points_per_event
        over = points.sum(axis=1) > cap
        n_over_first = int(over.sum())
        for attempt in range(1, self.max_redraws + 1):
            if not over.any():
                break
            redo = np.where(over)[0]
            redo_seed = None if seed is None else seed + attempt * 7919
            new_points, new_energies = self._ask_point_counts(
                energy[redo],
                direction[redo],
                None if pdg is None else pdg[redo],
                redo_seed,
            )
            points[redo] = new_points
            if energies is not None:
                energies[redo] = new_energies
            over = points.sum(axis=1) > cap
        if n_over_first:
            self.printer(
                f"{n_over_first} events asked for more than {cap} points and "
                f"were drawn again; {int(over.sum())} still were"
            )
        if over.any():
            totals = points[over].sum(axis=1, keepdims=True)
            points[over] = np.floor(points[over] * cap / totals).astype(int)
            self.printer(f"Scaled {int(over.sum())} events down to {cap} points")
        return points, energies

    # ------------------------------------------------------------------ #
    # showers
    # ------------------------------------------------------------------ #
    def showers_from_per_layer(self, cond, points_per_layer, energy_per_layer=None):
        """Run the diffusion model for given numbers per layer.

        Mirrors ``ModelSummary.add_model``: the events go through in order,
        ``batch_size`` at a time.

        Returns
        -------
        cells : list of np.ndarray
            Per event, the occupied cells as ``[n_cells, 4]`` (x, y, z, e) in
            detector coordinates.
        points : list of np.ndarray
            Per event, the points with positive energy, ``[n_points, 4]``, in
            detector coordinates.
        """
        if self.rescale_energy and energy_per_layer is None:
            raise ValueError("rescale_energy needs energy_per_layer")
        points_per_layer = np.asarray(points_per_layer, dtype=int)
        num_points = points_per_layer.sum(axis=1)
        n_events = len(cond)
        all_cells, all_points = [], []
        for start in range(0, n_events, self.batch_size):
            stop = min(start + self.batch_size, n_events)
            if num_points[start:stop].max(initial=0) == 0:
                for _ in range(start, stop):
                    all_cells.append(np.zeros((0, 4)))
                    all_points.append(np.zeros((0, 4)))
                continue
            sample = self.sampler.sample(cond[start:stop], num_points[start:stop])
            physical, layer_ids = inference.sample_to_physical(
                sample, points_per_layer[start:stop], self.config
            )
            del sample
            if self.rescale_energy:
                physical = inference.energy_corrections(
                    physical, layer_ids, energy_per_layer[start:stop]
                )
            physical = inference.unshift_points(
                physical, layer_ids, cond[start:stop], self.config
            )
            cells = inference.physical_to_cells(physical, layer_ids, self.config)
            for event_cells, event_points in zip(cells, physical):
                all_cells.append(event_cells[event_cells[:, 3] > 0])
                all_points.append(event_points[event_points[:, 3] > 0])
        return all_cells, all_points

    def sample(self, energy, direction, pdg=None, seed=None, return_points=False):
        """Generate one shower per incident particle.

        Parameters
        ----------
        energy : array-like, shape [n]
            Incident energy, in the unit of the CaloCloudi data.
        direction : array-like, shape [n, 3]
            Incident direction, in the coordinates of the data.
        pdg : array-like, shape [n], optional
            Particle type; needed when either model is conditioned on it.
        seed : int, optional
            Makes the whole draw repeatable; the global torch random state is
            restored afterwards. The two stages get their own seeds, drawn
            from this one (``stage_seeds``).
        return_points : bool
            Also return the points before they are binned into cells.

        Returns
        -------
        dict
            ``cond``: the diffusion conditioning; ``points_per_layer`` and
            ``energy_per_layer``: what the point count model gave (energies
            scaled, None for a count-only model); ``cells``: ``[n, n_cells,
            4]`` occupied cells padded with zeros; and with ``return_points``,
            ``points``: ``[n, n_points, 4]`` likewise.
        """
        cond = self.build_cond(energy, direction, pdg)
        pcfm_seed, diffusion_seed = (None, None) if seed is None else stage_seeds(seed)
        points_per_layer, energy_per_layer = self.per_layer(
            energy, direction, pdg, pcfm_seed
        )
        devices = []
        if torch.device(self.config["device"]).type == "cuda":
            devices = [torch.device(self.config["device"])]
        with torch.random.fork_rng(devices=devices, enabled=seed is not None):
            if seed is not None:
                torch.manual_seed(diffusion_seed)
            cells, points = self.showers_from_per_layer(
                cond, points_per_layer, energy_per_layer
            )
        out = {
            "cond": cond,
            "points_per_layer": points_per_layer,
            "energy_per_layer": energy_per_layer,
            "cells": pad_events(cells),
        }
        if return_points:
            out["points"] = pad_events(points)
        return out
