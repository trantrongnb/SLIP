# DINOv3 assets for dev

Model: official Meta `dinov3_vits16`, 21M parameters, 16-pixel patches.
Source: https://github.com/facebookresearch/dinov3
Pinned revision: `6876159a11b4df116f30f667f8c9888617df0751`.

```bash
python scripts/download_dinov3.py
python scripts/download_dinov3.py --weights-file /path/to/official/ViT-S-16.pth
```

Weights must be the official `dinov3_vits16_pretrain_lvd1689m-08c60483.pth`
checkpoint (SHA-256 prefix `08c60483`). Access is granted by Meta; no weights
or random fallback are bundled. Source and model assets are kept outside Git.
The downloaded official source retains its DINOv3 license.
See [the dev instructions](../../DEV.md) for the complete training/calibration workflow.

## Installed checkpoint

The current workspace has the verified pretrained checkpoint (86,531,063 bytes).
It was downloaded from the public VISIONx @ NYU RAEv2 model collection:

- Repository: https://huggingface.co/nyu-visionx/RAEv2-models
- Revision: `9770b7b980fa1875c8e6d65f226c615c0ce908a8`
- File: `encoders/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`
- Full SHA-256: `08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d`

Reproduce the download without a Meta signed URL:

```bash
python scripts/download_dinov3.py --weights-url \
  https://huggingface.co/nyu-visionx/RAEv2-models/resolve/9770b7b980fa1875c8e6d65f226c615c0ce908a8/encoders/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
```

`SHA256SUMS` records the installed file digest. The original DINOv3 license is
retained in `LICENSE.md` and in the downloaded source tree. The weight remains
excluded from Git.
