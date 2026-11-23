# Dev: frozen DINOv3 + masked patch predictor

This is the first experimental implementation. It learns to predict held-out
DINOv3 patch features from visible context on live frames. High prediction error
is an anomaly score to evaluate, not an established guarantee of spoof detection.
The existing `SLIP_train.py` / `SLIP_test.py` CLIP baseline remains available.

## Implemented scope

- Official DINOv3 ViT-S/16, frozen in FP32 and always in eval mode.
- A two-layer transformer predictor, width 192, with positional encodings and
  learned mask queries. No text/attack/domain prompts in this first version.
- Contiguous block masks during training. Target image patches are replaced
  before DINO self-attention. The predictor also replaces hidden-position outputs
  with its own queries; it cannot read target features as context.
- A full-image frozen target encoder, using the same fixed backbone weights.
  No EMA is needed while that backbone is frozen.
- Mean squared feature prediction loss **only at hidden patches**. There are no
  synthetic spoof feature labels, SCM square-mask targets, or contrastive losses.
- Deterministic inference: four disjoint blocks at the default `--mask-blocks 2`.
  Every patch is hidden and scored once. Energy is mean squared residual across
  feature dimensions; image score is the mean of the largest 10% of patch energies.
- Held-out live quantile calibration, then fixed-threshold test evaluation.

VICReg, trainable backbone adapters/EMA, semantic attack prompts and continual
learning are future ablations. This version does not implement or claim them.

## Environment and pretrained assets

Use the existing `manta` environment (Python 3.11, PyTorch 2.11 CUDA 12.8 tested):

```bash
conda activate manta
cd /home/iec/disk2/TrongTV/SLIP/SLIP
pip install -r requirements.txt
python scripts/download_dinov3.py
```

The setup script downloads the official source at pinned revision
`6876159a11b4df116f30f667f8c9888617df0751` into
`pretrained/dinov3/source/`, retaining its license. Inference imports only its
backbone module, so segmentation/detection extras are not required. No package
installation of DINOv3 or Transformers is needed.

The current workspace already has verified ViT-S/16 pretrained weights from
the public VISIONx @ NYU model collection. See
[the asset record](pretrained/dinov3/README.md#installed-checkpoint) for its pinned
source and full SHA-256. Training reuses this local file offline.

**Direct Meta/Hugging Face official downloads require access approval.** Get the ViT-S/16
`.pth` download from [Meta's DINOv3 repository](https://github.com/facebookresearch/dinov3).
Once obtained, install a local file:

```bash
python scripts/download_dinov3.py \
  --weights-file /path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
```

Or use the authorized URL supplied by Meta:

```bash
python scripts/download_dinov3.py --weights-url "$DINOV3_WEIGHTS_URL"
```

The script does not record signed URLs. It validates the official filename's
SHA-256 prefix `08c60483` and records the full digest. The model loader verifies
that digest prefix, strict state-dict compatibility, and the pinned source marker.
Training checkpoints also bind the exact full weight digest and source revision.
There is no automatic fallback to random weights or another backbone.

Assets live locally and are ignored by Git:

```text
pretrained/dinov3/
├── source/                      # pinned official code and license
├── dinov3_vits16_pretrain_lvd1689m-08c60483.pth
├── assets.json                  # local checksum metadata, no signed URL
└── README.md
```

## Data and protocol

```bash
python prepare_jepa_data.py
```

The included dev manifests reuse the base train/test membership. Only live groups
from the base validation split are divided into monitoring and calibration:

| Manifest in `splits/dev/` | Live | Spoof | Source groups |
|---|---:|---:|---:|
| `train.csv` | 5,388 | 0 | 2,078 |
| `validation_live.csv` | 638 | 0 | 260 |
| `calibration_live.csv` | 722 | 0 | 260 |
| `test.csv` | 1,093 | 1,283 | 2,376 |

The 1,137 spoof frames in base validation are unused. The original dataset
`val/` remains the fixed test set. No image conversion/copying is performed.
The seed is 42; calibration gets 50% of held-out **groups**, not 50% of frames.
Preparation refuses to overwrite manifests unless `--overwrite` is supplied.

All four splits are checked for shared image paths and source groups before
calibration/test. Groups remain filename-derived, so person overlap and duplicate
images under different names are not ruled out. Domain continual-learning claims
require verified domain metadata and separate experiments.

The dev preprocessing reads raw RGB, resizes to 224 square with bicubic
interpolation, and applies ImageNet mean/std. It does **not** use CLIP's per-image
min-max normalization or CLIP preprocessing. These are additional differences to
control in a fair backbone comparison.

### Face region

There is **no automatic face detector** in this implementation. By default all
patches in the supplied frame contribute to the score; this is appropriate when
frames are already face crops. For full images, provide verified face boxes:

```csv
path,x0,y0,x1,y1
train/real_zalo123_0.png,0.20,0.10,0.80,0.90
```

Coordinates are normalized relative to the original image. The box is cropped
before resizing, so top-k scores refer to that crop. Supply `--face-boxes faces.csv`
to both training and evaluation. Use one fixed CSV covering all four manifests;
missing/invalid boxes are rejected and its content hash is bound to the checkpoint.
Changing the box CSV requires a new training/calibration run.

## Training

```bash
bash scripts/run_mps.sh python jepa_train.py \
  --device cuda --epochs 50 --batch-size 8 --workers 4 \
  --output-dir checkpoints/dev
```

The existing MPS launcher sets `CUDA_MPS_PIPE_DIRECTORY` and
`CUDA_VISIBLE_DEVICES` to use the server daemon. It does not start/reconfigure MPS.
All GPU commands should use it.

AdamW updates the predictor only, with learning rate `1e-4`, weight decay `0.01`,
FP32 and gradient clipping at 1.0. Non-finite input/loss/gradients stop training;
`failure.json` identifies the failed batch. The frozen backbone has no gradients.

Only **two model files** are retained, containing predictor weights and metadata
rather than a duplicate pretrained backbone:

- `last.pth`: rolling snapshot every 100 batches and at epoch end. This is the
  default evaluation checkpoint after the predeclared full training schedule.
- `best.pth`: lowest prediction loss on held-out live monitoring frames, for
  diagnostics/ablation. It is not selected by spoof ACER or AUC and is not the
  default deployment/evaluation checkpoint.

Changing `--save-every-steps` changes overwrite frequency, not retention count.
Writes use atomic replacement. Checkpoints contain model weights and provenance,
not optimizer/RNG state; exact interrupted-run resume is not implemented.
Existing run directories and older baseline checkpoints are never deleted.
`history.json` records training and live-monitor losses.

Pick epochs, top-k, masking and architecture before final testing. A low live
prediction loss alone does not prove good attack rejection. Do not repeatedly
choose settings from test metrics or calibration BPCER and report them as an
untouched test protocol.

## Live calibration and test

After a completed training schedule:

```bash
bash scripts/run_mps.sh python jepa_eval.py \
  --device cuda --checkpoint checkpoints/dev/last.pth \
  --mode calibrate --alpha 0.01 --output-dir results/dev

bash scripts/run_mps.sh python jepa_eval.py \
  --device cuda --mode test --calibration results/dev/calibration.json \
  --output-dir results/dev
```

Or combine the two phases with `--mode all` (the default). Calibration is saved
before test frames are scored. It uses the `higher` empirical 99th-percentile live
score and predicts spoof strictly above that cutoff. The saved numeric threshold
is the next representable float, compatible with the existing `score >= threshold`
metric code, so ties at the live cutoff are accepted as live.

`alpha=0.01` is a calibration target for live rejection (BPCER), not an attack
miss rate (APCER). This frame quantile is not a distribution-free/domain-shift
coverage guarantee; extracted frames from the same source are correlated.
The program does not use Youden, spoof scores, or test metrics to set the threshold.

Outputs:

- `calibration.json`: frozen checkpoint/asset/manifest/preprocessing hashes,
  top-k configuration, live cutoff, threshold and empirical calibration BPCER.
- `calibration_scores.csv`: held-out live scores and predictions.
- `test_metrics.json`: APCER, BPCER, ACER, AUC, threshold and confusion counts.
- `test_predictions.csv`: each test path, label, score and prediction.

Separate test mode verifies the recorded checkpoint and manifests. Training and
evaluation must use the same preprocessing/face boxes and DINO assets. Scoring
settings are loaded from the checkpoint, not retuned by the evaluation command.
Existing calibration/test reports are protected against accidental overwrite.

## Verification and smoke runs

```bash
python -m pytest -q
```

The tests include masked-pixel isolation, frozen-backbone gradients, mask coverage,
batch-partition consistency, top-k, live quantile ties, split disjointness,
calibration-before-test, changed-checkpoint rejection, and two-file retention.

After installing real pretrained weights, a short runtime check is:

```bash
bash scripts/run_mps.sh python jepa_train.py \
  --device cuda --max-steps 1 --workers 0 --output-dir checkpoints/dev_smoke
```

It still monitors the full live validation split. This checkpoint is marked
partial; evaluation refuses it unless `--allow-partial-checkpoint` is explicitly
supplied for debugging. A smoke result is not an accuracy or stability benchmark.
