# How to export a CaloCloudi model as a TorchScript shower generator

`scripts/export_torchscript.py` combines a trained **CaloCloudi diffusion**
checkpoint (a teacher or its consistency-distilled student) with a trained
**PointCountFM** model into a single self-contained TorchScript file that runs
without either repository:

```python
points_per_layer, points = torch.jit.load("caloclouds3p5_student_distilled.pt")(
    energy,       # float32 [n], incident energy in GeV
    direction,    # float32 [n, 3], unit vector (sin t cos p, sin t sin p, cos t)
    pdg,          # int64 [n], particle id (the model uses 22 for photons)
)
# points_per_layer: int64   [n, n_layers]   number of points of each layer with energy
# points:           float32 [n, n_points, 4]
#     points[:, :, 0]  z     detector coordinates, mm
#     points[:, :, 1]  x     detector coordinates, mm
#     points[:, :, 2]  layer, from 0 for the first layer, held as a float
#     points[:, :, 3]  energy (GeV)
```

The points are in the diffusion model's generated frame, put on detector axes
and shifted along the incident direction with the depth of their layer, as in
`inference.unshift_points`; they are not binned into cells. Each event's points
are in order of layer, then zero rows.

## What you need

1. **A CaloCloudi diffusion checkpoint** — any checkpoint from a `train_teacher`
   run (multi-step; exported with the Karras/Heun sampler) or a distilled
   student run (one-step; `*_ema_model.pt` is the target model normally
   exported). The config is read from the checkpoint's run directory
   (`../config.yaml`), so the checkpoint must stay inside its
   `logs/<run>/checkpoints/` folder. Which kind the file is is detected from
   the run's `run_info.yaml` (`run_type: student`), not from the weights:
   teacher and student have identical state-dict keys, and loading a student as
   a teacher silently samples nonsense (20 ODE steps through a consistency
   model). Override with `--distilled yes|no` only if the checkpoint was moved
   out of its run directory.
2. **A PointCountFM model directory** containing `conf.yaml` and a checkpoint
   (`best_physics_model.pt` or `best_model.pt`, or whichever file
   `--pcfm-checkpoint` names), and optionally `bias_correction.npz`.
   **How to get a PointCountFM model (teacher or one-step student) is
   documented in the PointCountFM repository — see
   `~/PointCountFM/HOW_TO_TRAIN.md`.** A model trained for a multi-layer
   detector is fine: the exporter cuts it to the diffusion's `n_layers`.
   The model's `conf.yaml` carries `distilled: true` if it is a consistency
   student; the exporter's standalone PCFM rollout takes a one-step branch in
   that case.
   For the production file the directory is `/work/pcfm_student/final/`.
3. **The PointCountFM repository** checked out locally — needed at export time
   only (`--pcfm-repo ~/PointCountFM`, or `$POINTCOUNTFM_PATH`), to read the
   PointCountFM config and load its checkpoint. See
   `~/PointCountFM/HOW_TO_TRAIN.md` for how PointCountFM models are built and
   distilled.
4. A bias correction file (`bias_correction.npz`) in the PointCountFM
   directory if you want to pass `--bias-correction`. For label-conditioned
   PointCountFM models (the CaloCloudi ones) `src/compute_bias_correction.py`
   raises `NotImplementedError`; `/work/compute_pcfm_bias.py` computes the same
   per-layer correction through `PointCountSampler`
   (`--n-samples 384 --n-steps 1` for a distilled student) and writes the `.npz`.

## Run

```bash
cd ~/CaloCloudi
~/envs/calogpu/bin/python scripts/export_torchscript.py \
    <diffusion checkpoint .pt> \
    <PointCountFM result directory> \
    <output .pt> \
    --pcfm-repo ~/PointCountFM \
    --bias-correction
```

Options (defaults in brackets):

| option | meaning |
|---|---|
| `--pcfm-repo` | PointCountFM checkout (`$POINTCOUNTFM_PATH`) |
| `--pcfm-checkpoint` | checkpoint file name inside the PCFM dir (`best_physics_model.pt` / `best_model.pt`) |
| `--distilled auto\|yes\|no` | whether the CaloCloudi checkpoint is a consistency student (`auto`: from its run) |
| `--pcfm-steps` | ODE steps for a *teacher* PCFM (`100`); ignored for a distilled PCFM |
| `--bias-correction` | apply `bias_correction.npz` from the PCFM dir to the counts |
| `--energy-per-layer-scale`, `--no-rescale-energy` | per-layer energy rescaling (defaults: 1.0, rescale on) |
| `--batch-size` | export-time sampling batch (`32`) |
| `--check-events`, `--check-seed` | self-check particles (`64`, seed `1`; `0` skips the check) |

The script samples 64 incident particles from the test split (or made-up ones
if the dataset cannot be read) with both the exported TorchScript file and the
`UnifiedSampler` it was built from, and **fails if they differ** (`max
|difference|` 0 on counts/layers/geometry, ~1e-8 on energies). Success prints
`The exported model reproduces the UnifiedSampler`.

## Production artefacts

| item | path |
|---|---|
| diffusion student checkpoint | `/work/diffusion_output/logs/2026_12_15__23_20_00/checkpoints/2026-12-16_01-58-00_ema_model.pt` |
| PointCountFM model dir | `/work/pcfm_student/final/` (`best_physics_model.pt`, `conf.yaml`, `bias_correction.npz`) |
| exported file | `/work/caloclouds3p5_student_distilled.pt` (4.6 MB, md5 `5e851a574b35f2802f32074e5cb8c8b7`) |

Quick check of an exported file without FaSiNaTe:

```bash
~/envs/calogpu/bin/python - <<'EOF'
import torch
m = torch.jit.load("/work/caloclouds3p5_student_distilled.pt").eval()
th, ph = torch.deg2rad(torch.tensor([46.59])), torch.deg2rad(torch.tensor([-175.81]))
d = torch.cat([torch.sin(th)*torch.cos(ph), torch.sin(th)*torch.sin(ph), torch.cos(th)], 0)[None]
counts, pts = m(torch.tensor([100.0]), d, torch.tensor([22]))
print(int(counts.sum()), pts.shape, pts[..., 3].sum().item(), "GeV")
EOF
```

## Installing in FaSiNaTe

The module `~/FaSiNaTe/models/caloclouds3p5.py` loads
`models/weights/caloclouds3p5.pt` and turns DDML's degree-valued angles into
the unit vector with `torch.deg2rad`; the weights md5 is checked by
`simulate_models.sh`.

```bash
cp <output .pt> ~/FaSiNaTe/models/weights/caloclouds3p5.pt
md5sum ~/FaSiNaTe/models/weights/caloclouds3p5.pt
# put that md5 into weights_md5: in ~/FaSiNaTe/models/caloclouds3p5.yaml
```

Then run the usual simulation / observable comparison (e.g. the n1000
single-photon run with `simulate_models.sh --no-fetch -n 1000 ... caloclouds3p5`
and the observables/plots scripts; see `/work/MODEL_DEBUG.md` §6 and
`FASINATE_USAGE.md`).

## Troubleshooting

- `NotImplementedError: No standalone version of the Clamp transform` — the
  export needs the `Clamp` transform in `src/evaluation/standalone.py`
  (present in this repo); a config with a clamp cannot be exported by an older
  checkout.
- `FileNotFoundError: .../bias_correction.npz not found` — either drop
  `--bias-correction` or run `/work/compute_pcfm_bias.py --model-dir <pcfm dir>`
  first.
- The exported numbers are nonsense (huge energies, wrong shapes) — the most
  common cause is loading a distilled student with `--distilled no` (or a
  checkpoint that was moved out of its run dir so auto-detection fell back to
  teacher). Keep the checkpoint in `logs/<run>/checkpoints/`, or pass
  `--distilled yes`.
- `Could not find ... checkpoint` in the PCFM dir — the directory needs
  `conf.yaml` and one of `best_physics_model.pt`, `best_model.pt` (or
  `--pcfm-checkpoint`). See `~/PointCountFM/HOW_TO_TRAIN.md` for producing a
  PointCountFM model.
