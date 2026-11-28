[![Run python tests](https://github.com/HenryDayHall/CaloCloudi/actions/workflows/ci.yml/badge.svg)](https://github.com/HenryDayHall/CaloCloudi/actions/workflows/ci.yml)
[![cov](https://HenryDayHall.github.io/CaloCloudi/badges/coverage.svg)](https://github.com/HenryDayHall/CaloCloudi/actions)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

# CaloCloudi; CaloClouds diffusion

This is currently a work in progress.

# Installation

Either `conda env create -f environment.yml` (see the notes at the top of
that file), or in a virtual env of Python 3.11
`pip install -r requirements.txt`. `setuptools==69.0.3` is pinned because
newer versions lack `pkg_resources`.

# Use

All scripts run from the repository root, e.g. `python3 scripts/train_teacher.py ...`
(set `PYTHONPATH=.` if `src` is not found).

- Adjust `output_path` and the dataset paths in a config under `config/`.
- Train the diffusion model: `python3 scripts/train_teacher.py config/<config>.yaml`.
  Passing a `..._model.pt` checkpoint instead of a config resumes that run.
- Distil it into a one-step consistency model (optional):
  `python3 scripts/train_student.py config/<config>.yaml <teacher model.pt>`.
- Sample showers for the test set, conditioned on the per-layer point counts
  of the real showers: `python3 scripts/generate_test_set.py <model.pt>`.
  The output lands beside the checkpoint.
- Summarise a model against the test set for the plotting notebooks:
  `python3 scripts/generate_summary.py <model.pt>`.

# Showers from incident particles alone (with PointCountFM)

CaloCloudi needs the number of points and the energy in each layer; normally
they come from the Geant4 shower being reproduced. To generate from only the
energy, direction and pdg of the incident particle, they come from a
[PointCountFM](https://github.com/FLC-QU-hep/PointCountFM) model instead.
That needs a PointCountFM checkout with the `pcfm_sampler` module and energy
per layer (the `multi-geometry` branch plus the CaloCloudi integration
patches).

1. Write its training file from the CaloCloudi dataset; the script prints
   what goes in the PointCountFM config (`config/calocloudi/scratch.yaml`
   there is a template):
   `python3 scripts/prepare_PCFMtraining.py config/<config>.yaml data/pcfm.h5 --sampling-fraction <f>`
2. Train it in PointCountFM: `python src/trainer.py <pcfm config>.yaml`.
3. Generate: `export POINTCOUNTFM_PATH=<PointCountFM checkout>`, then
   `python3 scripts/generate_unified.py <model.pt> <PointCountFM result dir> --n-events 1000 --seed 1`,
   or summarise against the test set with
   `python3 scripts/generate_summary_pcfm.py <model.pt> <PointCountFM result dir>`.

From Python, `src.evaluation.unified_sampler.UnifiedSampler` does the same
(`UnifiedSampler.from_paths(model_path, pcfm_dir).sample(energy, direction, pdg, seed=1)`).

## Without the repositories: one TorchScript file

Both models, with what the unified sampler does around them as far as its
points, can be exported to one TorchScript `.pt` file that gives the points
of each shower in shower local coordinates. Running it needs only torch: no
CaloCloudi, PointCountFM or k-diffusion. It can also be loaded from C++ with
libtorch.

    python3 scripts/export_torchscript.py <model.pt> <PointCountFM result dir> showers.pt \
        --pcfm-repo <PointCountFM checkout>

The export options are those of `generate_unified.py`. They are frozen into
the file, together with the weights, the fitted transforms, the noise
schedule and the depths of the layers. The script then loads the file back
and checks it gives the same points as `UnifiedSampler` for the same seed.

The file returns two tensors and nothing else:

- `points_per_layer`, int64 `[n, n_layers]`: how many points of each layer
  have energy. This can be fewer than PointCountFM asked for, since the
  diffusion model gives some points no energy, and those are not points.
- `points`, float32 `[n, n_points, 4]`: those points, each event's first and
  in order of layer, then zero rows, so in event `i` the points of layer `l`
  start at row `points_per_layer[i, :l].sum()`.
  - `points[:, :, 0]`: z in detector coordinates, mm
  - `points[:, :, 1]`: x in detector coordinates, mm
  - `points[:, :, 2]`: layer, from 0 for the first, held as a float
  - `points[:, :, 3]`: energy

The positions are those of the data, moved along the incident direction with
the depth of their layer as `inference.unshift_points` moves them; they are
not placed at the heights of the layers or binned into cells.

To run it, copy `scripts/run_exported_model.py` next to the `.pt` file
(it needs torch and numpy, and h5py only to write .h5):

    python3 run_exported_model.py showers.pt --n-events 1000 --energy 10 100 \
        --direction 0 0 1 --pdg 22 --seed 1 --output showers.npz

or use it directly:

```python
import torch
generator = torch.jit.load("showers.pt")  # map_location="cuda" for a gpu
points_per_layer, points = generator(energy, direction, pdg, seed=1)  # [n], [n, 3], [n]
```

```cpp
#include <torch/script.h>
auto generator = torch::jit::load("showers.pt");
auto out = generator.forward({energy, direction, pdg, /*seed*/ int64_t(1),
                              /*pcfm_steps*/ int64_t(-1), /*batch_size*/ int64_t(-1)})
               .toTuple();
torch::Tensor points_per_layer = out->elements()[0].toTensor();
torch::Tensor points = out->elements()[1].toTensor();
```

The inputs are those of `UnifiedSampler.sample`: the energy in the unit of
the CaloCloudi data, the direction in its coordinates, the pdg. A seed < 0
draws from torch's global random state.

# Tests

`pip install pytest pytest-mock`, then `pytest` from the repository root; see
`tests/README.md`.
