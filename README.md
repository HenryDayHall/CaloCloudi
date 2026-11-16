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

# Tests

`pip install pytest pytest-mock`, then `pytest` from the repository root; see
`tests/README.md`.
