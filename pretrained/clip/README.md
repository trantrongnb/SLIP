# CLIP pretrained weights

The project uses `ViT-B/32`. Its Python implementation is vendored in `../../clip/`.
The pretrained parameters are stored here as `ViT-B-32.pt`, separate from SLIP's
training checkpoints.

Download and verify the official pretrained file from the project root:

```bash
python scripts/download_clip.py
```

Verify an existing file from this directory:

```bash
sha256sum -c SHA256SUMS
```

Training and evaluation use this directory by default. Override it with
`--clip-cache /another/directory` when needed. The `.pt` file is excluded from
Git; it remains part of the local project directory.
