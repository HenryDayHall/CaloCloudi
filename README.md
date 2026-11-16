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

# Tests

`pip install pytest pytest-mock`, then `pytest` from the repository root; see
`tests/README.md`.
