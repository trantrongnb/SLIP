# DINOv3 Tiny assets for cue-JEPA

The retained dev method uses the Lightly DINOv3 ViT-T/16 distillation v2
checkpoint, distilled from DINOv3 ViT-L/16. The backbone has 5,492,160
parameters. It is not an official Meta Tiny release.

- Model documentation: https://docs.lightly.ai/train/stable/pretrain_distill/models/dinov3.html
- Lightly source revision: `507c01c2ed54a97fe77d2227943fb4f41069ea9e`
- Weight file: `dinov3_vitt16_distillationv2.pth` (22,061,011 bytes)
- SHA-256: `5c702cf1a73a22f1648d2696cf13378578efd7de7b4ff550e9ba48280ce7ab68`
- Meta DINOv3 source revision: `6876159a11b4df116f30f667f8c9888617df0751`

```bash
python scripts/download_dinov3_tiny.py
```

The installer accepts `--weights-file /path/to/dinov3_vitt16_distillationv2.pth`
for offline installation. Source and weight digests are checked before use.
The Tiny builder uses the pinned Meta source with Lightly's ViT-T/16 settings:
patch size 16, width 192, depth 12, three heads, four storage tokens,
LayerScale 1e-5, LayerNorm epsilon 1e-5, and RoPE base 100. Weight loading is
strict. No Lightly Python dependency is required at inference or training time.

The downloaded source and pretrained weight are excluded from Git. The DINOv3
license is retained in `LICENSE.md` and in the downloaded source tree.
See [CUE_JEPA.md](../../CUE_JEPA.md) for training and test commands.
