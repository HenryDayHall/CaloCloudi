# How to train the CaloCloudi diffusion model (teacher and one-step student)

CaloCloudi trains two things in sequence:

1. a **diffusion teacher** (`scripts/train_teacher.py`) over point clouds
   `(x, y, layer, energy)` conditioned on incident energy, direction and PDG;
2. a **consistency-distilled one-step student** (`scripts/train_student.py`)
   that approximates the teacher's 20-step sampler in one network call.

Sampling also needs a **PointCountFM** model (per-layer point counts and energy
budget) — that is a separate repository, see `~/PointCountFM/HOW_TO_TRAIN.md`.
The export step is described in `HOW_TO_EXPORT.md`.

All commands run from the CaloCloudi repository root.

## Environment

```bash
~/envs/calogpu/bin/python --version        # 3.12, torch 2.6.0+cu126, k_diffusion, h5py, scipy, matplotlib, yaml
```

A GPU is required for training (`device: cuda`). The production runs used a
single V100-32GB.

## Training data

Read-only, durable mount:

```
/data/dust/group/ilc/sft-ml/datasets/merged_AllShowersEM_CaloClouds/
  combi_000_test.h5    2,000 events   (test split, file range 0-1)
  combi_001_val.h5     4,000 events   (validation split, file range 1-2)
  combi_002_train.h5   3,178,174 events (training split, file range 2-3, 306 GB)
  combi_DATA_DESCRIPTION.md           (full schema, provenance, statistics)
  harmonise_padem.py, pack_dataset.py, repack_sorted.py   (how it was made)
```

It is the merged CaloCloudi set (caloclouds3_matched + harmonised padded_EM, 30
ECal layers). The HDF5 files hold `showers (n, 6016, 4)` float32
`(x mm, y mm, layer 0-30 continuous, energy GeV)` with real points contiguous at
the front, plus `directions`, `genE`, `pdg`, `shower_ids` and `n_points`. The
train file is physically sorted by point count so that a training batch (32
consecutive entries of the loader's count-sorted index list) is 32 contiguous
rows; `n_points` lets the trainer build its index list without reading 306 GB.
See `combi_DATA_DESCRIPTION.md` for the details and per-split statistics.

## Production teacher config

`/work/configs_step2_v2.yaml` (a copy of the config is in each run's log
directory as `config.yaml`). The key fields:

```yaml
data:
  dataset_path: /data/dust/group/ilc/sft-ml/datasets/merged_AllShowersEM_CaloClouds/combi_*.h5
  test_range_start/end: 0 / 1
  val_range_start/end:  1 / 2
  train_range_start/end: 2 / 3
  n_points_key: n_points
  # normalisation refit on the train files
  Xmean: 0.189, Xstd: 21.04, Ymean: 0.438, Ystd: 21.28,
  Zmean: 13.33, Zstd: 5.490,
  log_Emean: -8.206, log_Estd: 1.119,            # ln(E + 1e-6)
  log_incidentE_mean: 3.959, log_incidentE_std: 0.780,
  contains_pdgs: [-11, 11, 22]
simulate_pdgs: [-11, 11, 22]
preprocessing:
  features:    # x, y, z: (x - mean) / std
    - Affine inverse_scale Xstd neg_shift Xmean      (same for Y, Z)
    - Log alpha 1e-6, Affine inverse_scale log_Estd neg_shift log_Emean,
      Clamp min -3 max 5                             # energy channel
  conditioning: [Log alpha 0.5, Affine log_incidentE_std/log_incidentE_mean], null
model:
  cond_dim: 7
  cond_features: [incident_energy, incident_direction, incident_pdg]
  feature_dim: 4
  rho: 7.0, sigma_max: 80.0, sigma_min: 0.002
  logarithmic_point_energy: true
num_steps: 20
sampler: heun
training:
  batch_size: 32
  optimiser: Adam, lr 1e-3
  end_epoch: 1                 # one loader epoch = 32 passes over the train set
  max_points_per_event: 6000
  num_workers: 3
  sigma_data: [1.0, 1.0, 1.0, 1.0]
  start_ema: 0.95, ema_max_value: 0.9999
  validation_interval: 2000
  physics_metric: {n_events: 32, max_points: 4000, every: 5}
  physics_patience: 5, physics_min_improvement: 0.05
  checkpoint_time_interval_min: 30
device: cuda
output_path: /work/diffusion_output
```

These preprocessing settings are not cosmetic — they are the calibration fixes
that made the joint (position, energy) structure learnable; do not revert them:

- stats refit on this dataset (the shipped `padded_all` values were 3x too wide);
- `Log alpha 1e-6` (with `1e-3` the energy channel was squashed to std 0.27);
- energy `Affine` as `inverse_scale`/`neg_shift` (the old `scale`/`shift` form
  evaluated to `1.535*(lnE - 8.555)`, centred at -20.6);
- `Clamp [-3, 5]` on the normalised log energy (22 % of the L2 mass sat on
  points carrying 0.01 % of the energy, and only in the cc3 half);
- `sigma_data: [1, 1, 1, 1]` (the four channels are unit variance);
- `cond_dim: 7` = 1 log-energy + 3 direction + 3 pdg one-hot.

## Train the teacher

```bash
~/envs/calogpu/bin/python scripts/train_teacher.py /work/configs_step2_v2.yaml
```

- Resume from a checkpoint: `scripts/train_teacher.py <log dir>/checkpoints/<ts>_model.pt`
  (also loads `_ema_model`, `_ema_sched`, `_optimiser`, `_scheduler` siblings
  and the run's own `config.yaml`).
- One loader "epoch" is `len(dataset)` updates = 32 passes over the events
  (3.18 M updates ≈ 35 h at 25 updates/s), so the run is ended by early
  stopping or the wall time, not by `end_epoch` (the teacher loop has no
  update cap; set `end_epoch` or stop it by hand if you need a bound).
- Throughput on the v2 file: ~24 updates/s with `num_workers: 3-4` (1 worker:
  9/s; the pre-v2 unsorted file: 1.2-1.75/s). The `num_workers` are *processes*:
  HDF5 serialises IO per process (threads gain nothing).
- Output in `output_path/logs/<YYYY_MM_DD__HH_MM_SS>/`: `config.yaml`,
  `logs.txt`, `n_updates.npy`, `n_events.npy`, `epoch_number.npy`, `loss.npy`,
  `time.npy`, `val_loss.npy`, `val_physics.npy`, `val_n_events.npy`,
  `run_info.yaml`, `checkpoints/<ts>_{model,ema_model,optimiser,scheduler,
  ema_sched}.pt` every `checkpoint_time_interval_min` and at the end.
- Early stopping (optional, config-driven): after each validation the physics
  metric is compared with `physics_patience` and `physics_min_improvement`;
  the run stops when the last `physics_patience` measurements have not improved
  on the best earlier one by `min_improvement`. It is attached in
  `src/training/teacher.py` (`PhysicsMetric`, `src/training/physics_metric.py`)
  and implemented in `scripts/train_teacher.py`.
  **Caveat**: the anchor is the minimum over all earlier values, including the
  first validation; a collapsed/init cloud can score well on top-50 radius
  alone (e.g. pilot init 0.862 with mean radius 4.3 mm vs 11.4) and cause a
  premature stop. Watch the top-50 fraction and mean radius too, and use
  `physics_patience` large enough that a healthy run cannot stop.
- `loss.npy`/`val_loss.npy` alone are not a quality signal for this model: the
  val loss fell smoothly while the shower core stayed empty.

## Distil the one-step student

```bash
~/envs/calogpu/bin/python scripts/train_student.py /work/configs_student_v2.yaml <teacher ema checkpoint>
```

- Same data/model/preprocessing blocks as the teacher config; student settings:
  `optimiser_kwargs.lr: 0.002`, `start_ema: 0.95` (`cm_random_init: false`:
  online + EMA target start from the teacher weights), `max_updates: 200000`,
  `physics_metric` as above with `physics_patience: 6` and
  `physics_min_improvement: 0.01`.
- The student is the same network architecture with the boundary-conditioned
  consistency function; `Sampler`/`train_student.py` sample it in one step
  (`Diffusion.sample` takes the `distilled=True` branch). The run writes
  `run_info.yaml` with `run_type: student` and `distilled_roles: [model,
  ema_model]`, so `model_kind.is_distilled()` (used by the sampler, the scorer
  scripts and the exporter) recognises it automatically.
- Resume: `scripts/train_student.py <student model checkpoint>`; the loop is
  `for epoch in range(start_epoch+1, end_epoch+1)` and the restored epoch is
  the last one, so a finished/resumed run needs `end_epoch` in the run's
  `config.yaml` raised (and `scripts/train_student.py` reads the config from
  the log dir, not from the source config path).
- Student checkpoints: `<ts>_model.pt` (online), `<ts>_ema_model.pt` (target =
  the one to export), `<ts>_teacher_model.pt` (frozen teacher),
  `<ts>_optimiser.pt`.
- Known behaviour: with EMA 0.95 the physics score peaks around epoch 8 and
  then degrades (consistency collapse); lr decay does not prevent it. The best
  checkpoint is an early one — that is what `best_physics_model.pt` selection
  and early stopping are for.

## Evaluating a checkpoint

- `src/training/physics_metric.py::PhysicsMetric` is the training-time metric:
  sample `n_events` held-out events (from `data.val_range_*`), compute the
  top-50 radius (mean distance of an event's 50 most energetic points from
  their layer's energy-weighted centroid) and top-50 energy fraction; score =
  `top_radius / target_top_radius` (lower is better, 1.0 = data). Works for
  teachers and students.
- `/work/score_physics.py --checkpoint <ckpt> --n-events 32` prints the detail
  (top-50 radius / fraction, mean radius, r<2/5/10 containment, total energy)
  against the held-out targets. It auto-detects teacher vs distilled via
  `model_kind` — never force `distilled=False` on a student, that silently
  runs the consistency model through the 20-step sampler.
- `/work/eval_final.py` produces the comparison plots (radial, longitudinal,
  energy response) and `/work/radial_analysis.py`, `/work/loss_curve.py` the
  rest; `/work/step0_diagnostics.py` + `/work/probe_checkpoint.py` are the
  shuffle test and the denoiser probe used to diagnose the original failure.

Reference numbers (48 held-out photons, `eval_final.py`):

| | top-50 r (mm) | top-50 frac | r<2 | mean r | total E (GeV) |
|---|---|---|---|---|---|
| data | 3.01 | 0.195 | 0.130 | 11.48 | 1.854 |
| shipped cc3p5 | 15.82 | 0.048 | 0.030 | 18.89 | 1.964 |
| teacher (336k updates) | 3.85 | 0.163 | 0.113 | 12.79 | 1.865 |
| student (112k updates) | 3.93 | 0.161 | 0.111 | 12.81 | 1.856 |

Production artefacts: teacher run `output_path/logs/2026_12_15__15_48_34`
(final EMA `checkpoints/2026-12-15_19-38-10_ema_model.pt`), student run
`output_path/logs/2026_12_15__23_20_00` (final EMA
`checkpoints/2026-12-16_01-58-00_ema_model.pt`).

## Notes and gotchas

- The v2 dataset layout and `n_points_key: n_points` are a large part of the
  speed; do not use the old 290-file merged set directly (random reads across
  files are ~0.5 s per batch).
- Configs are resolved against the working directory for any relative path;
  use absolute paths.
- `output_path` in production is `/work/diffusion_output`; pick another for a
  fresh run.
- No random seeds are set in the configs: runs are statistically, not bitwise,
  reproducible.
