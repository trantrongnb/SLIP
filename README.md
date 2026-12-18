# CUE-LQ: Energy-Based Cue Maps with Live-Quantile Thresholding for Open-World Face Anti-Spoofing

CUE-LQ face anti-spoofing experiments with a CLIP baseline for comparison.

Repository: https://github.com/trantrongnb/SLIP

The CUE-LQ implementation on `main` uses DINOv3 Tiny + residual adapter, an EMA teacher,
live/attack cue-conditioned prediction, non-contrastive regularization and signed
relative patch energy with top-k pooling. Training uses labeled live and spoof
frames; calibration uses held-out live only. It supports incremental cue addition
and replay/distillation for domain adaptation. See [the CUE-LQ method documentation](CUE_JEPA.md) for
the exact method, data protocol and `cue_jepa_train.py` / `cue_jepa_eval.py` commands.
The completed 50-epoch run scored APCER 22.53%, BPCER 0.46%, ACER 11.49%,
and AUC 96.94% on the fixed test. See [the base comparison](reports/comparison_base_cue_jepa_2026-11-29.docx).
The CLIP baseline commands below remain available for comparison.
See [the ablation study scripts and plan](ablation_study/README.md) for controlled experiments,
ready-to-run commands and extensions that still require implementation.

## Setup

Use Python 3.10 or newer. Install a compatible PyTorch/torchvision pair for your
GPU first, following the [official installation guide](https://pytorch.org/get-started/locally/).
For RTX 5090, use a Blackwell-compatible CUDA build; the previous CUDA 11.7 pins
are no longer used. See [PyTorch's Blackwell support announcement](https://pytorch.org/blog/pytorch-2-7/).

```bash
pip install -r requirements.txt
```

The CLIP Python source is bundled in `clip/`. Pretrained ViT-B/32 weights live
inside this project at `pretrained/clip/ViT-B-32.pt`:

```bash
python scripts/download_clip.py
```

The downloader uses the official URL from the bundled CLIP registry and verifies
SHA-256 before installing the file. Train and test use this local pretrained
directory by default; they reuse the verified file without downloading it again.
Use `--clip-cache /path/to/pretrained/clip` to override the directory.
The large `.pt` file is stored locally and excluded from Git; the download script
and checksum are tracked with the source.

## Running on this NVIDIA MPS server

Direct CUDA also works on this machine. When the shared MPS controller is not
responding, the following configuration was used for the completed CUE-LQ run:

```bash
export CUDA_VISIBLE_DEVICES=0
mkdir -p /tmp/stage-no-mps
export CUDA_MPS_PIPE_DIRECTORY=/tmp/stage-no-mps
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
python cue_jepa_train.py --device cuda --epochs 50 --batch-size 8 --workers 0 \
  --backbone-mode frozen --learning-rate 1e-4 \
  --output-dir checkpoints/dev_cue_jepa
```

The isolated directory must have no MPS control socket. This uses CUDA directly
without restarting the shared service; invoke Python directly instead of the MPS
launcher in this mode. See [the CUE-LQ method documentation](CUE_JEPA.md) for the full CUE-LQ protocol.

The server already runs NVIDIA MPS with its control socket in `/tmp/nvidia-mps`.
Launch GPU commands through the helper so the client uses that pipe directory
and a GPU UUID. By default it selects the physical GPU at index 0. An existing
`CUDA_VISIBLE_DEVICES` or `CUDA_MPS_PIPE_DIRECTORY` setting is preserved.

```bash
bash scripts/run_mps.sh python SLIP_train.py --device cuda --epochs 50
bash scripts/run_mps.sh python SLIP_test.py --device cuda
```

Equivalent environment settings for the current server:

```bash
export CUDA_VISIBLE_DEVICES=GPU-e718cb7b-8bb7-ded5-bb93-1975a8b73c84
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
```

Set these before starting Python. `CUDA_VISIBLE_DEVICES` selects the GPU;
`CUDA_MPS_PIPE_DIRECTORY` must match the running daemon. GPU UUIDs avoid MPS
index-remapping ambiguity. See [NVIDIA's MPS environment variable documentation](https://docs.nvidia.com/deploy/mps/latest/appendix-environment-variables.html).
The helper uses the existing daemon and does not change its resource limits.
It first queries the control daemon with a 10-second timeout. A stale control
socket no longer leads directly into an indefinitely waiting Python CUDA check.
If the controller does not reply, the helper exits before starting training and
prints a diagnostic. `MPS_STARTUP_TIMEOUT=30` can extend this check when needed;
controller responsiveness alone does not guarantee GPU allocation will succeed.

On this machine the daemon belongs to the root-owned `nvidia-mps.service`.
If both the control query and a minimal CUDA allocation stall, the server
administrator must inspect its logs and restore the service after checking for
other clients. The launcher never restarts it automatically. Keep the trailing
`\` as the last character on each continued shell line (no spaces after it).

## Frames and splits

Images remain outside Git in their existing folders. No `.npy` conversion or
image copying is needed:

```text
../Drive-projects/dataset_15_12_2022/
├── train/                  # real_* and spoof_* JPG/PNG source frames
└── val/                    # fixed TEST images, despite the folder name

splits/
├── train.csv               # live frames only
├── validation.csv          # live + spoof, taken from source train/
├── test.csv                # every image from source val/
└── metadata.json           # seed, grouping policy and counts
```

Create the manifests once, using a fixed seed and 20% of source groups per class
for validation:

```bash
python prepare_data.py --seed 42 --validation-fraction 0.2
```

Manifests are already included for the local dataset. To intentionally regenerate
them, add `--overwrite`. Keep the same manifests throughout an experiment.
Paths inside each CSV are relative to `--data-root`, so the files can be used on
another machine without embedding an absolute local path.

```csv
path,label,group
train/real_zalo123_0.png,0,train/real_zalo123
train/real_zalo123_1.png,0,train/real_zalo123
```

Labels: **live = 0, spoof = 1**. The seed-42 manifests contain:

| Split | Live | Spoof |
|---|---:|---:|
| Training | 5,388 | 0 |
| Validation | 1,360 | 1,137 |
| Test | 1,093 | 1,283 |

The remaining 5,389 source-training spoof frames are not used by the one-class
CLIP baseline. CUE-LQ includes them via `splits/cue/train.csv`. Original
images are left untouched.

Frames named `real_zalo<ID>_<frame>` or `spoof_zalo<ID>_<frame>` stay in the same
source group. For legacy `*_train<frame>` names, the source ID is also grouped.
Other names use the individual file as their group. These are filename-derived
source groups, **not verified person identities**. Image duplicates under different
names and person overlap cannot be ruled out from filenames alone.

If verified video/subject metadata is available, supply a CSV with `path,group`
covering every image in both source folders:

```bash
python prepare_data.py --groups-csv subjects.csv --output-dir splits_by_subject
```

Explicit group IDs are checked across train, validation and the fixed test set.
Preparation fails if the same group appears in source `train/` and fixed `val/`.

## Training

```bash
bash scripts/run_mps.sh python SLIP_train.py --device cuda --epochs 50 --batch-size 8 --workers 4
```

The loader reads one frame at a time, converts it to RGB, applies the baseline
per-image min-max normalization, then CLIP preprocessing. It keeps the baseline
prompts, pseudo maps, architecture, loss formulas and two optimizer updates per
batch. Constant-color frames are handled without division by zero. Worker
processes use `spawn` and remain on the CPU.

Training defaults to **FP32 master parameters and FP32 computation**. It does not
convert CLIP weights back to FP16 after optimizer updates. Feature normalization
and loss reductions are FP32. The I phase updates the image encoder and decoder;
the T phase updates the full text encoder and entanglement module, using actual
parameter freezing via `requires_grad_`.

Every phase validates the loss before backward, clips the gradient norm to 1.0,
and rejects non-finite gradients **before** the optimizer step. Use
`--max-grad-norm` to change the clipping threshold. `--precision bf16` enables
optional BF16 autocast on a supported CUDA GPU while retaining FP32 master
weights, normalization and losses. It is not the default stability setting.

Training keeps only **two checkpoint files** in `checkpoints/base/`:

- `last.pth`: overwritten every 100 completed batches and at each epoch end.
- `best.pth`: updated after epoch-end validation when ACER decreases, or AUC
  increases with equal ACER. Exact ties keep the earlier best checkpoint.

Together these use about **1.3 GiB**, independent of the number of epochs.
Saves use a temporary file and atomic replacement, so a write briefly needs space
for one extra checkpoint. `--save-every-steps N` changes the `last.pth` interval;
`0` updates it only at epoch end. The interval never creates additional snapshots.
Validation uses `splits/validation.csv` (source `train/` only), never the fixed test
set. Train/validation paths and source groups must be disjoint. Validation runs
in FP32 with a fixed seed and `--validation-batch-size 10`, matching the default
batch size in `SLIP_test.py`. Keep those batch sizes equal for reproducibility.
`validation_history.json` records epoch metrics; `best.pth` also includes its
validation metrics and threshold. A `--max-steps` smoke run validates at its final
partial epoch as well.

If a training phase fails, `failure.json` records its phase, loss components,
frame paths and last saved checkpoint. No checkpoint is written from the failed
batch. A failure in the T phase may follow one valid I-phase update; restart from
a checkpoint of a fully completed batch, not that partial batch. Existing older
snapshot files are left untouched; the new policy applies to new training runs.

Existing run directories are never deleted or overwritten. After the previous
FP16 failure, start a fresh run from pretrained CLIP:

```bash
bash scripts/run_mps.sh python SLIP_train.py --device cuda --precision fp32 \
  --epochs 50 --batch-size 8 --save-every-steps 100 \
  --output-dir checkpoints/base_fp32
```

To warm start from a saved finite model in a new run, pass
`--init-checkpoint checkpoints/previous/last.pth`. This restores
**model weights only**; optimizer state, shuffle order and step count restart.
It is not an exact resume. The failed first run saved only `run.json`, so it has
no model checkpoint to recover.

Use `--max-steps 1 --output-dir checkpoints/smoke` for a short runtime check.

For another dataset location or split directory, pass the paths explicitly:

```bash
bash scripts/run_mps.sh python SLIP_train.py \
  --data-root /path/to/dataset_15_12_2022 \
  --train-manifest splits_by_subject/train.csv \
  --validation-manifest splits_by_subject/validation.csv \
  --output-dir checkpoints/custom
```

## Validation and test

After training:

```bash
bash scripts/run_mps.sh python SLIP_test.py --device cuda --checkpoint checkpoints/base/best.pth
```

The command evaluates the training-selected `best.pth`, reproducing its
validation threshold with the same seed and batch size. For older runs containing
many snapshots, `--checkpoint-dir checkpoints/old_run` scores candidates on
**validation only**, selecting the lowest ACER (then highest AUC for ties).
The threshold is chosen by the validation Youden index. It saves that selection before scoring the fixed test set with the selected
checkpoint and threshold. The test set is not used to select either one.

Outputs in `results/base/`:

- `validation_results.json`: validation metrics for each checkpoint.
- `selection.json`: selected checkpoint, threshold, seed and integrity hashes.
- `test_metrics.json`: final test APCER, BPCER, ACER, AUC and confusion counts.
- `test_predictions.csv`: source image path, label, spoof score and prediction.

APCER is the fraction of spoof images accepted as live. BPCER is the fraction of
live images rejected as spoof. ACER is their mean. JSON metrics are fractions
between 0 and 1; console reports use percentages. Scores at or above the threshold
predict spoof.

To separate model selection from final testing:

```bash
bash scripts/run_mps.sh python SLIP_test.py --mode select \
  --checkpoint checkpoints/base/best.pth --output-dir results/run1
bash scripts/run_mps.sh python SLIP_test.py --mode test --selection results/run1/selection.json \
  --output-dir results/run1
```

Use a fresh `--output-dir` for a new experiment. Custom splits require the matching
`--train-manifest`, `--validation-manifest` and `--test-manifest` arguments.
The evaluation loader is sequential; keep the same batch size for reproducing a
run. Existing selection and test-report files are protected from accidental reuse.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover source grouping, fixed test membership, manifest validation, lazy
RGB loading, baseline normalization, multiworker batches, two optimizer steps,
metric definitions and validation-only checkpoint/threshold selection.
