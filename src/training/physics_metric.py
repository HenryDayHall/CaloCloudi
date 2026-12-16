"""Early-stopping metric for the diffusion teacher: the (radius, energy) joint.

The shipped checkpoints fail on one observable -- the generated point energies
are not correlated with the point positions, so the shower core is empty.  The
validation loss does not see this (it is a marginal fit and it kept falling
while the physics got worse), so training needs a directed measurement:

    top-50 radius   mean distance of an event's 50 most energetic points from
                    their layer's energy-weighted centroid, in mm;
    top-50 fraction share of the event energy those 50 points carry.

Both are computed here for the model and for the held-out target events.  The
returned score is the ratio of the two radii (1.0 = the model places its
energetic points as tightly as the data, 4.0 = as loosely as the broken model).
Lower is better.
"""

import numpy as np
import torch

from ..data.dataset import from_config as dataset_from_config
from ..evaluation.inference import Sampler, evaluating


def _lateral_radius(points, real, n_layers):
    """Distance of each point from its layer's energy-weighted centroid (mm)."""
    x, y = points[..., 0], points[..., 1]
    e = np.where(real, points[..., 3], 0.0)
    layer = np.clip(np.floor(points[..., 2]).astype(np.int16), 0, n_layers - 1)
    n_ev = points.shape[0]
    key = np.arange(n_ev)[:, None] * n_layers + layer
    flat = key[real]
    w = e[real]
    wx = np.bincount(flat, weights=w * x[real], minlength=n_ev * n_layers)
    wy = np.bincount(flat, weights=w * y[real], minlength=n_ev * n_layers)
    wsum = np.bincount(flat, weights=w, minlength=n_ev * n_layers)
    cx = (wx / np.maximum(wsum, 1e-12))[key]
    cy = (wy / np.maximum(wsum, 1e-12))[key]
    return np.hypot(x - cx, y - cy)


def point_energy_geometry(points, n_top=50, n_layers=None):
    """Top-n energy fraction and radius, and the energy-weighted mean radius."""
    if n_layers is None:
        n_layers = int(np.floor(np.max(points[..., 2]))) + 1
    real = points[..., 3] > 0
    r = _lateral_radius(points, real, n_layers)
    e = np.where(real, points[..., 3], 0.0)
    etot = np.maximum(e.sum(1), 1e-12)
    order = np.argsort(-e, axis=1)[:, :n_top]
    top = np.take_along_axis(e, order, 1)
    return {
        "top_frac": float(np.mean(top.sum(1) / etot)),
        "top_radius": float(np.mean(np.take_along_axis(r, order, 1).mean(1))),
        "mean_radius": float(np.mean((e * r).sum(1) / etot)),
        "etot": float(np.mean(etot)),
    }


class PhysicsMetric:
    """Validation callable that samples the model and measures the shower core.

    Parameters
    ----------
    config : dict
        Full configuration.  Uses ``data.val_range_*`` for the held-out events.
    n_events : int
        Events to sample per measurement (8 is enough for the core radius,
        whose broken-vs-correct gap is a factor of four).
    max_points : int
        Points per sampled event, as the downstream sampler asks for.
    every : int
        Only measure on every ``every``-th call, so the metric can be attached
        to the frequent loss validation without paying for it each time.
    """

    def __init__(self, config, n_events=8, max_points=4000, every=1, n_top=50):
        self.config = config
        self.device = config["device"]
        self.dtype = getattr(torch, config["training"]["dtype"])
        self.n_events = int(n_events)
        self.max_points = int(max_points)
        self.every = int(every)
        self.n_top = int(n_top)
        self.n_layers = len(config["data"]["layer_bottom_pos"])
        self.calls = 0
        self.last = {}

        dataset = dataset_from_config(config, dataset_part="val")
        # the index list is sorted by point count, so the first events are the
        # smallest ones; pick positions at random instead.  bs=2 because
        # choose_idxs() takes a window of +-bs/2, which is empty for bs=1.
        rng = np.random.default_rng(0)
        dataset.bs = 2
        positions = rng.choice(
            np.arange(1, len(dataset) - 1),
            size=min(self.n_events, max(len(dataset) - 2, 1)),
            replace=False,
        )
        batches = [dataset[int(i)] for i in positions]
        self.cond = np.concatenate(
            [
                np.concatenate([np.asarray(b[name])[1:2] for b in batches], axis=0)
                for name in config["model"]["cond_features"]
            ],
            axis=1,
        )
        raw_targets = [np.asarray(b["points"])[1:2] for b in batches]
        # events are trimmed to their own real length, so pad back to a common one
        width = max(t.shape[1] for t in raw_targets)
        width = min(width, config["training"]["max_points_per_event"])
        self.target = np.zeros((len(raw_targets), width, 4), dtype=np.float32)
        for i, t in enumerate(raw_targets):
            here = min(width, t.shape[1])
            self.target[i, :here] = t[0, :here]
        self.target_metrics = point_energy_geometry(
            self.target, n_top=self.n_top, n_layers=self.n_layers
        )

    def __call__(self, model):
        self.calls += 1
        if (self.calls - 1) % self.every != 0:
            return np.nan
        sampler = Sampler(self.config, model=model)
        with evaluating(sampler.model):
            with torch.no_grad():
                sample = sampler.sample(
                    self.cond, np.full(len(self.cond), self.max_points)
                )
        metrics = point_energy_geometry(
            sample, n_top=self.n_top, n_layers=self.n_layers
        )
        ratio = metrics["top_radius"] / max(self.target_metrics["top_radius"], 1e-6)
        self.last = {
            "top_radius": metrics["top_radius"],
            "top_frac": metrics["top_frac"],
            "mean_radius": metrics["mean_radius"],
            "target_top_radius": self.target_metrics["top_radius"],
            "target_top_frac": self.target_metrics["top_frac"],
            "ratio": ratio,
        }
        return ratio

    def get_info(self):
        return {
            "n_events": self.n_events,
            "max_points": self.max_points,
            "every": self.every,
            "target_top_radius": self.target_metrics["top_radius"],
            "target_top_frac": self.target_metrics["top_frac"],
        }
