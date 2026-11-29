"""Pinned DINOv3 backbone loading shared by the retained cue-JEPA method."""

import importlib
import sys
from pathlib import Path

import torch

from frame_manifest import REPO_ROOT
from experiment_utils import file_digest, load_torch

DINOV3_COMMIT = '6876159a11b4df116f30f667f8c9888617df0751'
DEFAULT_DINO_DIR = REPO_ROOT / 'pretrained' / 'dinov3'
TINY_WEIGHTS = 'dinov3_vitt16_distillationv2.pth'
TINY_SHA256 = '5c702cf1a73a22f1648d2696cf13378578efd7de7b4ff550e9ba48280ce7ab68'
LIGHTLY_REVISION = '507c01c2ed54a97fe77d2227943fb4f41069ea9e'


def build_dino_architecture(source_dir, architecture='dinov3_vitt16'):
    """Load only the official backbone module, avoiding unrelated hub task dependencies."""
    if architecture != 'dinov3_vitt16':
        raise ValueError(f'Unsupported backbone architecture: {architecture}')
    source_dir = Path(source_dir).resolve()
    marker = source_dir / 'SOURCE_COMMIT'
    if not marker.is_file() or marker.read_text().strip() != DINOV3_COMMIT:
        raise ValueError('DINOv3 source revision differs; install pinned source with scripts/download_dinov3.py')
    existing = sys.modules.get('dinov3')
    if existing is not None and not Path(existing.__file__).resolve().is_relative_to(source_dir):
        raise ValueError('A different DINOv3 source tree is already imported in this process')
    sys.path.insert(0, str(source_dir))
    try:
        backbones = importlib.import_module('dinov3.hub.backbones')
        # Lightly ViT-T/16 configuration; same pinned DINO implementation.
        return backbones._make_dinov3_vit(
            img_size=224, patch_size=16, in_chans=3, embed_dim=192, depth=12,
            num_heads=3, ffn_ratio=4, qkv_bias=True, drop_path_rate=0.0,
            layerscale_init=1e-5, norm_layer='layernormbf16', ffn_layer='mlp',
            ffn_bias=True, proj_bias=True, n_storage_tokens=4, mask_k_bias=True,
            pos_embed_rope_base=100, pos_embed_rope_normalize_coords='separate',
            pos_embed_rope_rescale_coords=2, pos_embed_rope_dtype='fp32',
            pretrained=False, compact_arch_name='vitt')
    finally:
        sys.path.remove(str(source_dir))


def load_backbone(source_dir, weights, architecture='dinov3_vitt16'):
    source_dir, weights = Path(source_dir).resolve(), Path(weights).resolve()
    if not (source_dir / 'hubconf.py').is_file() or not weights.is_file():
        raise FileNotFoundError(
            'DINOv3 assets missing. Run python scripts/download_dinov3_tiny.py '
            '(supports --weights-file for local weights). '
            f'Expected source={source_dir}, weights={weights}'
        )
    digest = file_digest(weights)
    if architecture != 'dinov3_vitt16' or digest != TINY_SHA256:
        raise ValueError('Expected verified Lightly ViT-T/16 weights; run scripts/download_dinov3_tiny.py')
    backbone = build_dino_architecture(source_dir, architecture)
    backbone.load_state_dict(load_torch(weights), strict=True)
    info = {'architecture': architecture, 'weights_sha256': digest, 'source_commit': DINOV3_COMMIT}
    info.update(provider='Lightly', pretraining='DINOv3 ViT-L/16 distillationv2 on ImageNet-1K',
                architecture_reference_commit=LIGHTLY_REVISION)
    return backbone.float(), info
