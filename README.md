# SLIP

Face anti-spoofing experiments with CLIP and one-class training on live face images.

## Repository

https://github.com/trantrongnb/SLIP

## Files

- `SLIP_models.py`: model architecture.
- `SLIP_train.py`: training script.
- `SLIP_test.py`: evaluation script.
- `clip/`: bundled CLIP implementation and tokenizer.

## Data

The local dataset is stored outside this repository at
`../Drive-projects/dataset_15_12_2022/`.

- Use live images from `train/` for training.
- Reserve a separate validation split from `train/` for checkpoint and threshold selection.
- Use the existing `val/` directory as the held-out test set.

The scripts currently load RGB image arrays from `.npy` files. Configure the data
and checkpoint paths before running them. Image-folder loading and validation-based
checkpoint and threshold selection still need to be adapted for this dataset.

## Setup

Use a Python environment with compatible PyTorch and torchvision packages.
Review `requirements.txt` before installation: it currently contains conflicting
Pillow pins and requires compatible NumPy and SciPy versions.

```bash
pip install -r requirements.txt
```

## Training and evaluation

After configuring the scripts:

```bash
python SLIP_train.py
python SLIP_test.py
```

Report APCER, BPCER, ACER, and ROC-AUC. The evaluation script currently needs its
APCER/BPCER names corrected and its checkpoint and threshold selection moved to
the validation split before reporting final test results.
