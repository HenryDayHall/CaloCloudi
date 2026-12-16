"""
PointCountFM and CaloCloudi as one TorchScript module.

``build_shower_generator`` takes a ``UnifiedSampler`` (both models and every
setting it was given) and returns a ``ShowerGenerator``. Scripted with
``torch.jit.script`` and saved with ``torch.jit.save``, that is a single
``.pt`` file which runs without either repository, from Python with only
torch installed::

    import torch
    generator = torch.jit.load("showers.pt")
    points_per_layer, points = generator(energy, direction, pdg, seed=1)

or from C++ through ``torch::jit::load``. ``scripts/export_torchscript.py``
writes such a file and checks it against the ``UnifiedSampler`` it came from.

It returns nothing else:

``points_per_layer``, int64 ``[n, n_layers]``
    How many points of each layer have energy. PointCountFM decides how many
    points a layer gets, but the diffusion model gives some of them no energy
    (zero or less), and those are not points; so this is at most what
    PointCountFM asked for.
``points``, float32 ``[n, n_points, 4]``
    Those points, in shower local coordinates:

    - ``points[:, :, 0]``: z in detector coordinates, mm
    - ``points[:, :, 1]``: x in detector coordinates, mm
    - ``points[:, :, 2]``: layer, from 0 for the first, held as a float
    - ``points[:, :, 3]``: energy, in the unit of the data

    Each event's points come first, in order of layer, so in event ``i`` the
    points of layer ``l`` start at row ``points_per_layer[i, :l].sum()``.
    Zero rows pad every event to ``n_points``, the most points any event has.

The module repeats ``UnifiedSampler.sample`` step for step as far as its
points: the same conditions, solvers, culling, assignment to layers and
energy rescaling, and with a seed the same random numbers. The positions are
the data's x and y, mapped onto the detector z and x axes as
``inference.sample_to_physical`` maps them, then moved along the incident
direction by the depth of their layer below the first, as
``inference.unshift_points`` does. Nothing is placed at the height of its
layer or binned into cells. Built into it are the network weights, the fitted
transforms of both models, the noise schedule and the depths of the layers.

Inputs are as for ``UnifiedSampler``: the incident energy in the unit of the
CaloCloudi data, the direction in the coordinates of the data, and the pdg.
"""

import copy
import math
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from ..detector_map import get_layer_centers

# TorchScript cannot read module globals, so the scripted code below spells
# these numbers out, with the name in a comment.
# kinds of elementwise transform step
LOG = 0
AFFINE = 1
STANDARD = 2
MINMAX = 3
CLAMP = 4
# kinds of diffusion solver
HEUN = 0
EULER = 1
# kinds of conditioning feature of the diffusion model
COND_ENERGY = 0
COND_DIRECTION = 1
COND_PDG = 2

SEED_BOUND = 4611686018427387904  # 2**62; the seeds of the two stages lie below
INT32_MAX = 2147483647
REDRAW_SEED_STEP = 7919


# --------------------------------------------------------------------------- #
# transforms
# --------------------------------------------------------------------------- #
def _step_forward(kind: int, p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if kind == 0:  # LOG
        return torch.log(x + p[0]) / p[1]
    if kind == 1:  # AFFINE
        return p[0] * (x + p[1])
    if kind == 2:  # STANDARD
        return (x - p[0]) / p[1]
    if kind == 3:  # MINMAX
        return (x - p[0]) / p[1] * p[2] + p[3]
    if kind == 4:  # CLAMP
        return torch.clamp(x, min=p[0].min(), max=p[1].max())
    raise ValueError("Unknown transform step")


def _step_inverse(kind: int, p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if kind == 0:  # LOG
        return torch.exp(p[1] * x) - p[0]
    if kind == 1:  # AFFINE
        return x / p[0] - p[1]
    if kind == 2:  # STANDARD
        return x * p[1] + p[0]
    if kind == 3:  # MINMAX
        return (x - p[3]) / p[2] * p[1] + p[0]
    if kind == 4:  # CLAMP -- the same values, the clamp is not invertible
        return x
    raise ValueError("Unknown transform step")


class ElementwiseChain(nn.Module):
    """Elementwise steps applied in turn, each with parameters per column.

    ``params`` is ``[n_steps, 4, n_columns]``; what the four rows mean
    depends on the kind of step (see ``_step_forward``).
    """

    kinds: List[int]

    def __init__(self, kinds: List[int], params: torch.Tensor):
        super().__init__()
        self.kinds = kinds
        self.register_buffer("params", params)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(len(self.kinds)):
            x = _step_forward(self.kinds[i], self.params[i], x)
        return x

    @torch.jit.export
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        n = len(self.kinds)
        for j in range(n):
            x = _step_inverse(self.kinds[n - 1 - j], self.params[n - 1 - j], x)
        return x


class ColumnTransform(nn.Module):
    """A chain of elementwise steps for each run of columns of the last axis."""

    starts: List[int]
    stops: List[int]

    def __init__(self, starts: List[int], stops: List[int], chains: List[nn.Module]):
        super().__init__()
        self.starts = starts
        self.stops = stops
        self.chains = nn.ModuleList(chains)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        for i, chain in enumerate(self.chains):
            parts.append(chain(x[..., self.starts[i] : self.stops[i]]))
        return torch.cat(parts, dim=-1)

    @torch.jit.export
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        for i, chain in enumerate(self.chains):
            parts.append(chain.inverse(x[..., self.starts[i] : self.stops[i]]))
        return torch.cat(parts, dim=-1)


def _steps(transform):
    """The elementary steps of a transform of either repository, in order."""
    name = type(transform).__name__
    if name == "Sequence":
        steps = []
        for module in transform.sub_modules:
            steps.extend(_steps(module))
        return steps
    return [transform]


def _per_column(values, n_columns, name):
    values = np.asarray(
        values.detach().cpu() if torch.is_tensor(values) else values, dtype=np.float32
    ).reshape(-1)
    if values.size == 1:
        return np.full(n_columns, values[0], dtype=np.float32)
    if values.size != n_columns:
        raise ValueError(f"{name} has {values.size} values for {n_columns} columns")
    return values


def elementwise_chain(steps, n_columns):
    """An ``ElementwiseChain`` doing what ``steps`` do to ``n_columns`` columns."""
    kinds, params = [], []
    for step in steps:
        name = type(step).__name__
        p = np.zeros((4, n_columns), dtype=np.float32)
        if name == "Identity":
            continue
        elif name == "Log":
            kinds.append(LOG)
            p[0] = step.alpha
            p[1] = step.log_base
        elif name == "Affine":
            kinds.append(AFFINE)
            p[0] = step.a
            p[1] = step.b
        elif name == "StandardScaler":
            kinds.append(STANDARD)
            p[0] = _per_column(step.mean, n_columns, "mean")
            p[1] = _per_column(step.std, n_columns, "std")
        elif name == "Clamp":
            kinds.append(CLAMP)
            p[0] = float(step.min)
            p[1] = float(step.max)
        elif name == "MinMaxScaler":
            kinds.append(MINMAX)
            data_min = step.data_min.detach().cpu().float()
            data_range = step.data_max.detach().cpu().float() - data_min
            data_range = torch.where(
                data_range == 0, torch.ones_like(data_range), data_range
            )
            p[0] = _per_column(data_min, n_columns, "data_min")
            p[1] = _per_column(data_range, n_columns, "data range")
            p[2] = step.target_max - step.target_min
            p[3] = step.target_min
        else:
            raise NotImplementedError(f"No standalone version of the {name} transform")
        params.append(p)
    if params:
        stacked = torch.from_numpy(np.stack(params))
    else:
        stacked = torch.zeros(0, 4, n_columns)
    return ElementwiseChain(kinds, stacked)


def column_transform(transform, n_columns):
    """A ``ColumnTransform`` doing what ``transform`` does.

    ``transform`` is a ``Sequence`` from either repository, made of ``Log``,
    ``Affine``, ``StandardScaler``, ``MinMaxScaler`` and ``Identity`` steps,
    or of a single ``Partial`` over the last axis whose components are.
    ``None`` leaves the columns as they are.
    """
    steps = [] if transform is None else _steps(transform)
    partials = [step for step in steps if type(step).__name__ == "Partial"]
    if not partials:
        return ColumnTransform([0], [n_columns], [elementwise_chain(steps, n_columns)])
    if len(steps) != 1:
        raise NotImplementedError("A Partial can only stand alone in a transform")
    partial = partials[0]
    if partial.axis not in (-1, 1):
        raise NotImplementedError("Only a Partial over the last axis is supported")
    bounds = [0] + list(partial.split_indices) + [n_columns]
    chains = [
        elementwise_chain(_steps(component), bounds[i + 1] - bounds[i])
        for i, component in enumerate(partial.components)
    ]
    return ColumnTransform(bounds[:-1], bounds[1:], chains)


# --------------------------------------------------------------------------- #
# the diffusion network
# --------------------------------------------------------------------------- #
class FourierFeatures(nn.Module):
    """As ``k_diffusion.layers.FourierFeatures``."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.register_buffer("weight", torch.zeros(out_features // 2, in_features))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        f = 2 * math.pi * input @ self.weight.T
        return torch.cat([f.cos(), f.sin()], dim=-1)


class ConcatSquashLinear(nn.Module):
    """As ``src.diffusion.ConcatSquashLinear``."""

    def __init__(self, dim_in: int, dim_out: int, dim_ctx: int):
        super().__init__()
        self._layer = nn.Linear(dim_in, dim_out)
        self._hyper_bias = nn.Linear(dim_ctx, dim_out, bias=False)
        self._hyper_gate = nn.Linear(dim_ctx, dim_out)

    def forward(self, ctx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self._hyper_gate(ctx))
        bias = self._hyper_bias(ctx)
        return self._layer(x) * gate + bias


class PointNet(nn.Module):
    """As ``src.diffusion.PointwiseNet_kDiffusion``, sized from its weights."""

    def __init__(self, layer_shapes: List[Tuple[int, int, int]], time_dim: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [ConcatSquashLinear(i, o, c) for i, o, c in layer_shapes]
        )
        self.timestep_embed = nn.Sequential(
            FourierFeatures(1, time_dim), nn.Linear(time_dim, time_dim)
        )

    @classmethod
    def from_network(cls, network):
        shapes = [
            (
                layer._layer.in_features,
                layer._layer.out_features,
                layer._hyper_gate.in_features,
            )
            for layer in network.layers
        ]
        time_dim = network.timestep_embed[1].in_features
        copied = cls(shapes, time_dim)
        copied.load_state_dict(network.state_dict())
        return copied

    def forward(
        self, x: torch.Tensor, sigma: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        batch_size = x.size(0)
        sigma = sigma.view(batch_size, 1, 1)
        context = context.view(batch_size, 1, -1)
        c_noise = sigma.log() / 4
        time_emb = nn.functional.leaky_relu(self.timestep_embed(c_noise))
        ctx_emb = torch.cat([time_emb, context], dim=-1)
        out = x
        n_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            out = layer(ctx=ctx_emb, x=out)
            if i < n_layers - 1:
                out = nn.functional.leaky_relu(out)
        return out


class _Missing(nn.Module):
    """Stands in for the point count network of a module built without one."""

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        raise RuntimeError("This ShowerGenerator was built without PointCountFM")


# --------------------------------------------------------------------------- #
# the generator
# --------------------------------------------------------------------------- #
class ShowerGenerator(nn.Module):
    """Incident particles in, points of their showers out; see the module
    docstring.

    Built by ``build_shower_generator``; every attribute is filled there.
    """

    # point counts (PointCountFM)
    has_point_counts: bool
    pcfm_dim_input: int
    pcfm_n_layers: int
    pcfm_generates_energy: bool
    pcfm_uses_nlayers: bool
    pcfm_uses_direction: bool
    pcfm_uses_labels: bool
    pcfm_pdg_codes: List[int]
    pcfm_sampling_fraction: float
    pcfm_n_layers_condition: float
    pcfm_layer_cut: int
    pcfm_has_mask: bool
    pcfm_batch_size: int
    pcfm_temperature: float
    pcfm_default_steps: int
    pcfm_distilled: bool
    has_bias_correction: bool
    bias_n_layers: int
    # between the two
    n_layers: int
    energy_per_layer_scale: float
    rescale_energy: bool
    max_points_per_event: int
    max_redraws: int
    default_batch_size: int
    # diffusion (CaloCloudi)
    cond_layout: List[int]
    simulate_pdgs: List[int]
    distilled: bool
    solver: int
    s_churn: float
    s_tmin: float
    s_tmax: float
    s_noise: float
    sigma_max: float
    sigma_min: float
    feature_dim: int
    # data x and y onto detector z and x
    data_low_x: float
    data_low_y: float
    scale_0: float
    scale_1: float
    detector_low_x: float
    detector_low_z: float

    def __init__(self):
        super().__init__()

    # ------------------------------------------------------------------ #
    # random numbers
    # ------------------------------------------------------------------ #
    def _device(self) -> torch.device:
        return self.sigma_data.device

    def _generator(self, seed: int) -> Optional[torch.Generator]:
        if seed < 0:
            return None
        generator = torch.Generator(device=self._device())
        generator.manual_seed(seed)
        return generator

    def stage_seeds(self, seed: int) -> Tuple[int, int]:
        """The seeds of the point count and the diffusion stage for ``seed``.

        As ``unified_sampler.stage_seeds``.
        """
        generator = torch.Generator()
        generator.manual_seed(seed)
        seeds = torch.randint(0, 4611686018427387904, [2], generator=generator)
        return int(seeds[0].item()), int(seeds[1].item())

    # ------------------------------------------------------------------ #
    # particle types
    # ------------------------------------------------------------------ #
    def _index_in(self, pdg: torch.Tensor, codes: List[int]) -> torch.Tensor:
        pdg = pdg.to(torch.int64).cpu()
        index = torch.full_like(pdg, -1)
        for i, code in enumerate(codes):
            index = torch.where(pdg == code, torch.full_like(pdg, i), index)
        if bool((index < 0).any()):
            unknown = int(pdg[index < 0][0].item())
            raise ValueError("pdg " + str(unknown) + " is not one of " + str(codes))
        return index

    # ------------------------------------------------------------------ #
    # point counts
    # ------------------------------------------------------------------ #
    def _pcfm_condition(
        self, energy: torch.Tensor, direction: torch.Tensor, pdg: torch.Tensor
    ) -> torch.Tensor:
        """As ``PointCountSampler.build_conditions``."""
        n = energy.shape[0]
        device = self._device()
        parts = [
            self.pcfm_energy(energy.to(device, torch.float32).reshape(n, 1)),
            self.pcfm_fsamp(
                torch.full(
                    [n, 1],
                    self.pcfm_sampling_fraction,
                    dtype=torch.float32,
                    device=device,
                )
            ),
        ]
        if self.pcfm_uses_nlayers:
            parts.append(
                self.pcfm_nlayers(
                    torch.full(
                        [n, 1],
                        self.pcfm_n_layers_condition,
                        dtype=torch.float32,
                        device=device,
                    )
                )
            )
        if self.pcfm_uses_direction:
            parts.append(direction.to(device, torch.float32))
        if self.pcfm_uses_labels:
            labels = self._index_in(pdg, self.pcfm_pdg_codes)
            onehot = nn.functional.one_hot(labels, len(self.pcfm_pdg_codes))
            parts.append(onehot.to(device, torch.float32))
        return torch.cat(parts, dim=1)

    def _flow(
        self, x0: torch.Tensor, condition: torch.Tensor, n_steps: int
    ) -> torch.Tensor:
        """As PointCountFM's ``heun_sampler``, or one step for a distilled student."""
        x = x0 * self.pcfm_temperature
        if self.pcfm_distilled:
            # consistency student: x_hat = t*x + (1-t)*net with t=0
            t0 = torch.zeros([x.shape[0], 1], device=x.device)
            return self.pcfm_net(x, t0, condition)
        dt = 1.0 / n_steps
        for step in range(n_steps):
            t = step * dt
            t_next = min((step + 1) * dt, 1.0)
            t_tensor = torch.full([x.shape[0], 1], t, device=x.device)
            t_next_tensor = torch.full([x.shape[0], 1], t_next, device=x.device)
            v1 = self.pcfm_net(x, t_tensor, condition)
            v2 = self.pcfm_net(x + v1 * dt, t_next_tensor, condition)
            x = x + 0.5 * dt * (v1 + v2)
        return x

    def _point_counts(
        self,
        energy: torch.Tensor,
        direction: torch.Tensor,
        pdg: torch.Tensor,
        seed: int,
        n_steps: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """As ``PointCountSampler.sample`` followed by the slicing and scaling
        of ``UnifiedSampler._ask_point_counts``."""
        condition = self._pcfm_condition(energy, direction, pdg)
        generator = self._generator(seed)
        device = self._device()
        n = energy.shape[0]
        n_layers = self.pcfm_n_layers
        count_parts: List[torch.Tensor] = []
        energy_parts: List[torch.Tensor] = []
        for start in range(0, n, self.pcfm_batch_size):
            stop = min(start + self.pcfm_batch_size, n)
            x0 = torch.randn(
                [stop - start, self.pcfm_dim_input], generator=generator, device=device
            )
            if self.pcfm_has_mask:
                x0 = x0 * self.pcfm_active_mask
            x = self._flow(x0, condition[start:stop], n_steps)
            counts = self.pcfm_counts.inverse(x[:, :n_layers].float()).cpu()
            counts = torch.nan_to_num(counts, nan=0.0, posinf=0.0, neginf=0.0)
            counts = torch.clamp(torch.round(counts), 0.0, 2147483647.0)
            count_parts.append(counts.to(torch.int64))
            if self.pcfm_generates_energy:
                energies = self.pcfm_energies.inverse(x[:, n_layers:].float()).cpu()
                energies = torch.nan_to_num(energies, nan=0.0, posinf=0.0, neginf=0.0)
                energy_parts.append(torch.clamp(energies, min=0.0))
        if count_parts:
            counts = torch.cat(count_parts)
        else:
            counts = torch.zeros([0, n_layers], dtype=torch.int64)
        if self.has_bias_correction:
            nl = self.bias_n_layers
            factors = self.bias_factor.cpu()
            corrected = torch.round(counts[:, :nl].to(torch.float64) * factors)
            corrected = torch.clamp(corrected, 0.0, 2147483647.0).to(torch.int64)
            counts = torch.cat([corrected, counts[:, nl:]], dim=1)

        # layers that cannot hold anything
        empty = torch.zeros(counts.shape, dtype=torch.bool)
        if self.pcfm_has_mask:
            dead = self.pcfm_active_mask[0, :n_layers].cpu() == 0
            empty = empty | dead[None, :]
        if self.pcfm_layer_cut >= 0:
            layer = torch.arange(n_layers)[None, :]
            empty = empty | (layer >= self.pcfm_layer_cut)
        counts = torch.where(empty, torch.zeros_like(counts), counts)

        if self.pcfm_generates_energy:
            if energy_parts:
                energies = torch.cat(energy_parts)
            else:
                energies = torch.zeros([0, n_layers], dtype=torch.float32)
            energies = torch.where(empty, torch.zeros_like(energies), energies)
            # a layer is empty in both or in neither
            inconsistent = (counts <= 0) | (energies <= 0)
            counts = torch.where(inconsistent, torch.zeros_like(counts), counts)
            energies = torch.where(inconsistent, torch.zeros_like(energies), energies)
            energies = (
                energies[:, : self.n_layers].to(torch.float64)
                * self.energy_per_layer_scale
            )
        else:
            energies = torch.zeros([n, 0], dtype=torch.float64)
        return counts[:, : self.n_layers], energies

    def per_layer(
        self,
        energy: torch.Tensor,
        direction: torch.Tensor,
        pdg: torch.Tensor,
        seed: int = -1,
        pcfm_steps: int = -1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Points and energy PointCountFM asks for in each layer.

        As ``UnifiedSampler.per_layer``: events over ``max_points_per_event``
        are drawn again, then scaled down. ``seed`` < 0 draws from the global
        random state; ``pcfm_steps`` < 0 takes the steps of the export.

        Returns ``points_per_layer`` (int64 [n, n_layers]) and
        ``energy_per_layer`` (float64 [n, n_layers], or [n, 0] when the point
        count model gives no energies).
        """
        if not self.has_point_counts:
            raise RuntimeError("This ShowerGenerator was built without PointCountFM")
        if pcfm_steps < 0:
            pcfm_steps = self.pcfm_default_steps
        energy = energy.cpu()
        direction = direction.cpu()
        pdg = pdg.cpu()
        with torch.no_grad():
            counts, energies = self._point_counts(
                energy, direction, pdg, seed, pcfm_steps
            )
            cap = self.max_points_per_event
            over = counts.sum(dim=1) > cap
            for attempt in range(1, self.max_redraws + 1):
                if not bool(over.any()):
                    break
                redo = torch.nonzero(over).flatten()
                redo_seed = -1
                if seed >= 0:
                    redo_seed = seed + attempt * 7919  # REDRAW_SEED_STEP
                new_counts, new_energies = self._point_counts(
                    energy[redo], direction[redo], pdg[redo], redo_seed, pcfm_steps
                )
                counts[redo] = new_counts
                if self.pcfm_generates_energy:
                    energies[redo] = new_energies
                over = counts.sum(dim=1) > cap
            if bool(over.any()):
                totals = counts[over].sum(dim=1, keepdim=True)
                scaled = (counts[over] * cap).to(torch.float64) / totals.to(
                    torch.float64
                )
                counts[over] = torch.floor(scaled).to(torch.int64)
        return counts, energies

    # ------------------------------------------------------------------ #
    # diffusion
    # ------------------------------------------------------------------ #
    def _diffusion_condition(
        self, energy: torch.Tensor, direction: torch.Tensor, pdg: torch.Tensor
    ) -> torch.Tensor:
        """As ``UnifiedSampler.build_cond``, in float32."""
        n = energy.shape[0]
        parts: List[torch.Tensor] = []
        for feature in self.cond_layout:
            if feature == 0:  # COND_ENERGY
                parts.append(energy.to(torch.float32).reshape(n, 1).cpu())
            elif feature == 1:  # COND_DIRECTION
                parts.append(direction.to(torch.float32).cpu())
            else:
                index = self._index_in(pdg, self.simulate_pdgs)
                parts.append(
                    nn.functional.one_hot(index, len(self.simulate_pdgs)).to(
                        torch.float32
                    )
                )
        return torch.cat(parts, dim=1)

    def _denoise(
        self, x: torch.Tensor, sigma: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        """As ``src.diffusion.Denoiser.forward``."""
        sigma_data = self.sigma_data.expand(sigma.shape[0], -1)
        s = sigma.reshape(sigma.shape[0], 1)
        if self.distilled:
            c_skip = sigma_data**2 / ((s - self.sigma_min) ** 2 + sigma_data**2)
            c_out = (s - self.sigma_min) * sigma_data / (s**2 + sigma_data**2) ** 0.5
        else:
            c_skip = sigma_data**2 / (s**2 + sigma_data**2)
            c_out = s * sigma_data / (s**2 + sigma_data**2) ** 0.5
        c_in = 1 / (s**2 + sigma_data**2) ** 0.5
        c_skip = c_skip.unsqueeze(1)
        c_out = c_out.unsqueeze(1)
        c_in = c_in.unsqueeze(1)
        return self.point_net(x * c_in, sigma, context) * c_out + x * c_skip

    def _diffuse(
        self,
        context: torch.Tensor,
        n_points: int,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        """As ``Diffusion.sample`` with k-diffusion's ``sample_heun`` or
        ``sample_euler``."""
        device = self._device()
        batch_size = context.shape[0]
        x = (
            torch.randn(
                [batch_size, n_points, self.feature_dim],
                generator=generator,
                device=device,
            )
            * self.sigma_max
        )
        if self.distilled:
            sigma = torch.full([batch_size, 1], self.sigma_max, device=device)
            return self._denoise(x, sigma, context)
        sigmas = self.sigmas
        n_sigmas = sigmas.shape[0]
        s_in = torch.ones([batch_size], dtype=x.dtype, device=device)
        for i in range(n_sigmas - 1):
            sigma_i = sigmas[i]
            gamma = 0.0
            if self.s_tmin <= float(sigma_i) and float(sigma_i) <= self.s_tmax:
                gamma = min(self.s_churn / (n_sigmas - 1), 2**0.5 - 1)
            eps = (
                torch.randn(x.shape, generator=generator, device=device, dtype=x.dtype)
                * self.s_noise
            )
            sigma_hat = sigma_i * (gamma + 1)
            if gamma > 0:
                x = x + eps * (sigma_hat**2 - sigma_i**2) ** 0.5
            denoised = self._denoise(x, sigma_hat * s_in, context)
            d = (x - denoised) / sigma_hat
            dt = sigmas[i + 1] - sigma_hat
            if self.solver == 1 or bool(sigmas[i + 1] == 0):  # EULER
                x = x + d * dt
            else:
                x_2 = x + d * dt
                denoised_2 = self._denoise(x_2, sigmas[i + 1] * s_in, context)
                d_2 = (x_2 - denoised_2) / sigmas[i + 1]
                d_prime = (d + d_2) / 2
                x = x + d_prime * dt
        return x

    def _sample_points(
        self,
        cond: torch.Tensor,
        num_points: torch.Tensor,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        """As ``inference.Sampler.sample``: the largest count of the batch is
        generated and each event loses its lowest energies."""
        max_points = int(num_points.max().item())
        context = self.diffusion_cond(cond.to(self._device()))
        output = self._diffuse(context, max_points, generator)
        restored = self.diffusion_features.inverse(output).cpu()
        energies = restored[:, :, 3]
        ranks = torch.argsort(
            torch.argsort(energies, dim=1, stable=True), dim=1, stable=True
        )
        remove = ranks < (max_points - num_points)[:, None]
        return torch.where(remove[:, :, None], torch.zeros_like(restored), restored)

    # ------------------------------------------------------------------ #
    # the points of each layer
    # ------------------------------------------------------------------ #
    def _assign_layers(
        self, points: torch.Tensor, points_per_layer: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The layer of each sampled point, as ``inference.sample_to_physical``
        assigns them.

        Each event keeps as many points as ``points_per_layer`` asks for in
        total, dropping the padding rows ``_sample_points`` left (all zero)
        and then the lowest energies. The deepest points (largest data z) go
        to the last layers, filling each layer with its requested number.

        Returns the layers (int64, -1 for no layer) and which points are kept.
        """
        n_points = points.shape[1]
        total = points_per_layer.sum(dim=1)
        is_padding = (points == 0).all(dim=2)
        energies = points[:, :, 3]
        removal_key = torch.where(
            is_padding, torch.full_like(energies, -math.inf), energies
        )
        order = torch.argsort(
            torch.argsort(removal_key, dim=1, stable=True), dim=1, stable=True
        )
        num_to_remove = torch.clamp(n_points - total, min=0)
        remove = order < num_to_remove[:, None]
        heights = torch.where(
            remove, torch.full_like(energies, math.inf), points[:, :, 2]
        )
        by_height = torch.argsort(
            torch.argsort(heights, dim=1, stable=True), dim=1, stable=True
        )
        cumulative = torch.cumsum(points_per_layer, dim=1).contiguous()
        layer = torch.searchsorted(cumulative, by_height.contiguous(), right=True)
        has_layer = layer < points_per_layer.shape[1]
        layer_ids = torch.where(has_layer, layer, torch.full_like(layer, -1))
        return layer_ids, ~remove

    def _rescale_energies(
        self,
        energies: torch.Tensor,
        layer_ids: torch.Tensor,
        energy_per_layer: torch.Tensor,
    ) -> torch.Tensor:
        """As ``inference.energy_corrections``: the energies of the points
        rescaled so each layer sums to ``energy_per_layer``.

        Energies of zero or less become zero and stay out of the sums.
        """
        energies = torch.where(energies <= 0, torch.zeros_like(energies), energies)
        in_layer = layer_ids >= 0
        index = torch.clamp(layer_ids, min=0)
        prior = torch.zeros(
            [energies.shape[0], energy_per_layer.shape[1]], dtype=torch.float32
        )
        prior = prior.scatter_add(
            1, index, torch.where(in_layer, energies, torch.zeros_like(energies))
        ).to(torch.float64)
        ratio = torch.where(
            prior != 0, energy_per_layer / prior, torch.zeros_like(prior)
        )
        per_point = torch.gather(ratio, 1, index)
        return (energies.to(torch.float64) * per_point).to(torch.float32)

    def _lateral(
        self, points: torch.Tensor, layer_ids: torch.Tensor, direction: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Detector z and x of each point, in mm.

        The data x goes onto the detector z axis and the data y onto x, as in
        ``inference.sample_to_physical``; then each point moves along the
        incident direction by the depth of its layer below the first, as in
        ``inference.unshift_points``.
        """
        z = (points[:, :, 0] - self.data_low_x) * self.scale_0
        z = z + self.detector_low_z
        x = (points[:, :, 1] - self.data_low_y) * self.scale_1
        x = x + self.detector_low_x
        direction = direction.to(torch.float64).cpu()
        direction = direction / torch.linalg.norm(direction, dim=1, keepdim=True)
        depth = self.layer_offsets.cpu()[torch.clamp(layer_ids, min=0)]
        # the direction is (x, y, z) in data coordinates, (z, x, y) in detector
        z = (z.to(torch.float64) + depth * direction[:, 0:1]).to(torch.float32)
        x = (x.to(torch.float64) + depth * direction[:, 1:2]).to(torch.float32)
        return z, x

    def _collect(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        layer_ids: torch.Tensor,
        energies: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The points of a batch that have energy, and how many each layer has.

        A point needs energy above zero and a layer. Each event's points are
        moved to its first rows, in order of layer and otherwise in the order
        generated; the rows after them are zero.
        """
        real = (energies > 0) & (layer_ids >= 0)
        n_events = real.shape[0]
        counts = torch.zeros([n_events, self.n_layers], dtype=torch.int64)
        counts = counts.scatter_add(
            1, torch.clamp(layer_ids, min=0), real.to(torch.int64)
        )
        key = torch.where(real, layer_ids, torch.full_like(layer_ids, self.n_layers))
        n_real = real.sum(dim=1)
        width = int(n_real.max().item()) if n_events > 0 else 0
        order = torch.argsort(key, dim=1, stable=True)[:, :width]
        points = torch.stack([z, x, layer_ids.to(torch.float32), energies], dim=2)
        points = torch.gather(points, 1, order[:, :, None].expand(-1, -1, 4))
        valid = torch.arange(width)[None, :] < n_real[:, None]
        points = torch.where(valid[:, :, None], points, torch.zeros_like(points))
        return counts, points

    # ------------------------------------------------------------------ #
    # showers
    # ------------------------------------------------------------------ #
    def showers_from_per_layer(
        self,
        energy: torch.Tensor,
        direction: torch.Tensor,
        pdg: torch.Tensor,
        points_per_layer: torch.Tensor,
        energy_per_layer: torch.Tensor,
        seed: int = -1,
        batch_size: int = -1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The points of showers with given numbers per layer.

        As ``UnifiedSampler.showers_from_per_layer``, up to the points it
        places in the detector. ``energy_per_layer`` may be [n, 0] when the
        energies are not rescaled. Returns what ``forward`` does.
        """
        if batch_size <= 0:
            batch_size = self.default_batch_size
        energy = energy.cpu()
        direction = direction.cpu()
        pdg = pdg.cpu()
        points_per_layer = points_per_layer.to(torch.int64).cpu()
        energy_per_layer = energy_per_layer.to(torch.float64).cpu()
        if points_per_layer.shape[1] != self.n_layers:
            raise ValueError(
                "points_per_layer needs "
                + str(self.n_layers)
                + " layers, not "
                + str(points_per_layer.shape[1])
            )
        if self.rescale_energy and energy_per_layer.shape[1] != self.n_layers:
            raise ValueError("Rescaling the energies needs energy_per_layer")
        n_events = energy.shape[0]
        cond = self._diffusion_condition(energy, direction, pdg)
        direction = direction.to(torch.float64)
        num_points = points_per_layer.sum(dim=1)
        generator = self._generator(seed)
        counts = torch.zeros([n_events, self.n_layers], dtype=torch.int64)
        all_points: List[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, n_events, batch_size):
                stop = min(start + batch_size, n_events)
                batch_points = num_points[start:stop]
                if int(batch_points.max().item()) == 0:
                    all_points.append(torch.zeros([stop - start, 0, 4]))
                    continue
                sample = self._sample_points(cond[start:stop], batch_points, generator)
                layer_ids, kept = self._assign_layers(
                    sample, points_per_layer[start:stop]
                )
                energies = sample[:, :, 3]
                energies = torch.where(kept, energies, torch.zeros_like(energies))
                if self.rescale_energy:
                    energies = self._rescale_energies(
                        energies, layer_ids, energy_per_layer[start:stop]
                    )
                z, x = self._lateral(sample, layer_ids, direction[start:stop])
                batch_counts, batch_out = self._collect(z, x, layer_ids, energies)
                counts[start:stop] = batch_counts
                all_points.append(batch_out)
        width = 0
        for batch in all_points:
            width = max(width, batch.shape[1])
        points = torch.zeros([n_events, width, 4])
        start = 0
        for batch in all_points:
            stop = start + batch.shape[0]
            points[start:stop, : batch.shape[1]] = batch
            start = stop
        return counts, points

    def forward(
        self,
        energy: torch.Tensor,
        direction: torch.Tensor,
        pdg: torch.Tensor,
        seed: int = -1,
        pcfm_steps: int = -1,
        batch_size: int = -1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """One shower per incident particle, as points.

        As ``UnifiedSampler.sample`` with the same seed, as far as its points.

        Parameters
        ----------
        energy : [n]
            Incident energy, in the unit of the CaloCloudi data.
        direction : [n, 3]
            Incident direction, in the coordinates of the CaloCloudi data.
        pdg : [n] integer
        seed : int
            >= 0 repeats a draw (and matches ``UnifiedSampler.sample`` with
            the same seed); < 0 draws from torch's global random state.
        pcfm_steps, batch_size : int
            < 0 takes the values of the export.

        Returns
        -------
        points_per_layer : int64 [n, n_layers]
            How many points of each layer have energy.
        points : float32 [n, n_points, 4]
            Those points: z and x in detector coordinates (mm), layer and
            energy; per event in order of layer, zero padded. See the module
            docstring.
        """
        pcfm_seed = -1
        diffusion_seed = -1
        if seed >= 0:
            pcfm_seed, diffusion_seed = self.stage_seeds(seed)
        points_per_layer, energy_per_layer = self.per_layer(
            energy, direction, pdg, pcfm_seed, pcfm_steps
        )
        return self.showers_from_per_layer(
            energy,
            direction,
            pdg,
            points_per_layer,
            energy_per_layer,
            diffusion_seed,
            batch_size,
        )


# --------------------------------------------------------------------------- #
# building it
# --------------------------------------------------------------------------- #
def _add_diffusion(generator, config, sampler):
    """Fill in the diffusion model and what places its points, from an
    ``inference.Sampler`` and its config."""
    model = sampler.model
    if config.get("sampler") not in ("heun", "euler"):
        raise NotImplementedError(
            f"Only the heun and euler solvers have a standalone version, "
            f"not {config.get('sampler')}"
        )
    generator.distilled = bool(sampler.distilled)
    generator.solver = HEUN if config["sampler"] == "heun" else EULER
    model_config = config["model"]
    generator.sigma_max = float(model_config["sigma_max"])
    generator.sigma_min = float(model_config["sigma_min"])
    generator.s_churn = (
        float(model_config["s_churn"]) if config["sampler"] == "heun" else 0.0
    )
    generator.s_noise = (
        float(model_config["s_noise"]) if config["sampler"] == "heun" else 1.0
    )
    generator.s_tmin = 0.0
    generator.s_tmax = math.inf
    generator.feature_dim = int(model_config["feature_dim"])
    import k_diffusion

    generator.register_buffer(
        "sigmas",
        k_diffusion.sampling.get_sigmas_karras(
            config["num_steps"],
            model_config["sigma_min"],
            model_config["sigma_max"],
            rho=model_config["rho"],
            device="cpu",
        ),
    )
    generator.register_buffer(
        "sigma_data", model.diffusion.sigma_data.detach().cpu().clone()
    )
    point_net = PointNet.from_network(copy.deepcopy(model.diffusion.inner_model).cpu())
    generator.point_net = point_net.float()

    codes = {
        "incident_energy": COND_ENERGY,
        "incident_direction": COND_DIRECTION,
        "incident_pdg": COND_PDG,
    }
    features = list(model_config["cond_features"])
    unknown = [feature for feature in features if feature not in codes]
    if unknown:
        raise NotImplementedError(f"Unknown conditioning features {unknown}")
    if "incident_direction" not in features:
        raise ValueError("Shifting the layers needs incident_direction")
    generator.cond_layout = [codes[feature] for feature in features]
    generator.simulate_pdgs = [int(code) for code in config.get("simulate_pdgs", [])]
    widths = {"incident_energy": 1, "incident_direction": 3}
    widths["incident_pdg"] = len(generator.simulate_pdgs)
    cond_dim = sum(widths[feature] for feature in features)
    generator.diffusion_cond = column_transform(
        sampler.preprocess_conditioning, cond_dim
    )
    generator.diffusion_features = column_transform(
        sampler.preprocess_features, generator.feature_dim
    )

    # depth of each layer below the first, for the shift along the direction
    layer_centers = get_layer_centers(config, coordinates="detector").astype(float)
    generator.register_buffer(
        "layer_offsets", torch.from_numpy(layer_centers - layer_centers[0])
    )
    generator.n_layers = len(layer_centers)
    # data x and y onto detector z and x
    data = config["data"]
    generator.data_low_x = float(data["Xmin"])
    generator.detector_low_z = float(data["Zmin_in_detector"])
    generator.scale_0 = float(
        (data["Zmax_in_detector"] - data["Zmin_in_detector"])
        / (data["Xmax"] - data["Xmin"])
    )
    generator.data_low_y = float(data["Ymin"])
    generator.detector_low_x = float(data["Xmin_in_detector"])
    generator.scale_1 = float(
        (data["Xmax_in_detector"] - data["Xmin_in_detector"])
        / (data["Ymax"] - data["Ymin"])
    )


def _add_point_counts(generator, point_counts, point_count_kwargs):
    """Fill in PointCountFM, from a ``pcfm_sampler.PointCountSampler``."""
    kwargs = dict(point_count_kwargs)
    n_steps = kwargs.pop("n_steps", 100)
    temperature = kwargs.pop("temperature", 1.0)
    batch_size = kwargs.pop("batch_size", 1024)
    bias_correction = kwargs.pop("bias_correction", False)
    sampling_fraction = kwargs.pop("sampling_fraction", None)
    n_layers = kwargs.pop("n_layers", None)
    if kwargs:
        raise NotImplementedError(
            f"No standalone version of the point count options {sorted(kwargs)}"
        )
    if sampling_fraction is None:
        sampling_fraction = point_counts.default_sampling_fraction
    if sampling_fraction is None:
        raise ValueError(
            "The point count model was trained on several sampling fractions; "
            "give one in point_count_kwargs"
        )
    if n_layers is None:
        n_layers = point_counts.default_n_layers
    if point_counts.uses_nlayers and n_layers is None:
        raise ValueError(
            "The point count model was trained on several layer counts; give "
            "n_layers in point_count_kwargs"
        )
    if np.ndim(sampling_fraction) or np.ndim(n_layers):
        raise NotImplementedError("Only one sampling fraction and layer count")

    generator.has_point_counts = True
    network = copy.deepcopy(point_counts.model).cpu().float().eval()
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    generator.pcfm_net = network
    generator.pcfm_dim_input = int(point_counts.dim_input)
    generator.pcfm_n_layers = int(point_counts.n_layers)
    generator.pcfm_generates_energy = bool(point_counts.generates_energy_per_layer)
    generator.pcfm_uses_nlayers = bool(point_counts.uses_nlayers)
    generator.pcfm_uses_direction = bool(point_counts.uses_direction)
    generator.pcfm_uses_labels = bool(point_counts.uses_labels)
    if point_counts.uses_labels:
        if point_counts.pdg_codes is None:
            raise ValueError("The point count model has no data.pdg_codes")
        generator.pcfm_pdg_codes = [int(code) for code in point_counts.pdg_codes]
    else:
        generator.pcfm_pdg_codes = []
    generator.pcfm_sampling_fraction = float(sampling_fraction)
    generator.pcfm_n_layers_condition = float(n_layers) if n_layers is not None else 0.0
    generator.pcfm_layer_cut = int(n_layers) if n_layers is not None else -1
    generator.pcfm_batch_size = int(batch_size)
    generator.pcfm_temperature = float(temperature)
    generator.pcfm_default_steps = int(n_steps)
    generator.pcfm_distilled = bool(getattr(point_counts, "distilled", False))

    generator.pcfm_energy = column_transform(point_counts.transform_energy, 1)
    generator.pcfm_fsamp = column_transform(point_counts.transform_fsamp, 1)
    generator.pcfm_nlayers = column_transform(point_counts.transform_nlayers, 1)
    generator.pcfm_counts = column_transform(
        point_counts.transform_num_points, point_counts.n_layers
    )
    if point_counts.generates_energy_per_layer:
        generator.pcfm_energies = column_transform(
            point_counts.transform_energy_per_layer, point_counts.n_layers
        )
    else:
        generator.pcfm_energies = column_transform(None, point_counts.n_layers)
    mask = point_counts.active_mask
    generator.pcfm_has_mask = mask is not None
    generator.register_buffer(
        "pcfm_active_mask",
        (
            mask.detach().cpu().float().clone()
            if mask is not None
            else torch.ones(1, point_counts.dim_input)
        ),
    )

    generator.has_bias_correction = bool(bias_correction)
    if bias_correction:
        path = point_counts._bias_correction_path(bias_correction)
        with np.load(path) as stored:
            generator.bias_n_layers = int(stored["n_layers"])
            factors = np.asarray(stored["bias_factor"], dtype=np.float64)
        generator.register_buffer("bias_factor", torch.from_numpy(factors))
    else:
        generator.bias_n_layers = 0
        generator.register_buffer("bias_factor", torch.zeros(0, dtype=torch.float64))


def _add_no_point_counts(generator):
    generator.has_point_counts = False
    generator.pcfm_net = _Missing()
    generator.pcfm_dim_input = 0
    generator.pcfm_n_layers = generator.n_layers
    generator.pcfm_generates_energy = False
    generator.pcfm_uses_nlayers = False
    generator.pcfm_uses_direction = False
    generator.pcfm_uses_labels = False
    generator.pcfm_pdg_codes = []
    generator.pcfm_sampling_fraction = 0.0
    generator.pcfm_n_layers_condition = 0.0
    generator.pcfm_layer_cut = -1
    generator.pcfm_batch_size = 1024
    generator.pcfm_temperature = 1.0
    generator.pcfm_default_steps = 100
    for name in ("pcfm_energy", "pcfm_fsamp", "pcfm_nlayers"):
        setattr(generator, name, column_transform(None, 1))
    generator.pcfm_counts = column_transform(None, generator.n_layers)
    generator.pcfm_energies = column_transform(None, generator.n_layers)
    generator.pcfm_has_mask = False
    generator.register_buffer("pcfm_active_mask", torch.ones(1, 1))
    generator.has_bias_correction = False
    generator.bias_n_layers = 0
    generator.register_buffer("bias_factor", torch.zeros(0, dtype=torch.float64))


def build_shower_generator(unified, with_point_counts=True):
    """A ``ShowerGenerator`` doing what ``unified`` (a ``UnifiedSampler``) does,
    as far as its points.

    With ``with_point_counts=False`` PointCountFM is left out, and the
    generator only turns given numbers per layer into points
    (``showers_from_per_layer``); ``forward`` then raises.

    The result runs eagerly as it is; ``torch.jit.script`` it to save it.
    """
    config = unified.config
    if config["training"].get("dtype", "float32") != "float32":
        raise NotImplementedError("Only float32 models have a standalone version")
    generator = ShowerGenerator()
    _add_diffusion(generator, config, unified.sampler)
    if not with_point_counts:
        _add_no_point_counts(generator)
    else:
        _add_point_counts(generator, unified.point_counts, unified.point_count_kwargs)
        if generator.pcfm_n_layers < generator.n_layers:
            raise ValueError("The point count model has too few layers")
    generator.energy_per_layer_scale = float(unified.energy_per_layer_scale)
    generator.rescale_energy = bool(unified.rescale_energy)
    if generator.rescale_energy and with_point_counts:
        if not generator.pcfm_generates_energy:
            raise ValueError("Rescaling the energies needs energies per layer")
    generator.max_points_per_event = int(unified.max_points_per_event)
    generator.max_redraws = int(unified.max_redraws)
    generator.default_batch_size = int(unified.batch_size)
    for parameter in generator.parameters():
        parameter.requires_grad_(False)
    return generator.eval()
