"""Frozen DINOv3 patch prediction. No text alignment or synthetic spoof labels."""

import importlib
import math
import sys
from pathlib import Path

import torch
from torch import nn

from frame_manifest import REPO_ROOT
from jepa_utils import file_digest, load_torch

DINOV3_COMMIT = '6876159a11b4df116f30f667f8c9888617df0751'
DEFAULT_DINO_DIR = REPO_ROOT / 'pretrained' / 'dinov3'
DINO_WEIGHTS = 'dinov3_vits16_pretrain_lvd1689m-08c60483.pth'


def build_dino_architecture(source_dir):
    """Load only the official backbone module, avoiding unrelated hub task dependencies."""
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
        return backbones.dinov3_vits16(pretrained=False)
    finally:
        sys.path.remove(str(source_dir))


def load_backbone(source_dir, weights):
    source_dir, weights = Path(source_dir).resolve(), Path(weights).resolve()
    if not (source_dir / 'hubconf.py').is_file() or not weights.is_file():
        raise FileNotFoundError(
            'DINOv3 assets missing. Run python scripts/download_dinov3.py for source; '
            'install authorized ViT-S/16 .pth weights with --weights-file or --weights-url. '
            f'Expected source={source_dir}, weights={weights}'
        )
    digest = file_digest(weights)
    if not digest.startswith('08c60483'):
        raise ValueError('Expected official DINOv3 ViT-S/16 LVD1689M weights (SHA256 prefix 08c60483)')
    backbone = build_dino_architecture(source_dir)
    backbone.load_state_dict(load_torch(weights), strict=True)
    return backbone.float(), {'architecture': 'dinov3_vits16', 'weights_sha256': digest,
                              'source_commit': DINOV3_COMMIT}


def position_encoding(grid_size, width):
    if width % 4:
        raise ValueError('predictor width must be divisible by 4')
    yy, xx = torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing='ij')
    omega = 1 / (10000 ** (torch.arange(width // 4).float() / (width // 4)))
    x, y = xx.flatten().float()[:, None] * omega, yy.flatten().float()[:, None] * omega
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], dim=-1).unsqueeze(0)


class PatchPredictor(nn.Module):
    def __init__(self, feature_dim=384, width=192, depth=2, heads=6, grid_size=14):
        super().__init__()
        if width % heads or depth < 1:
            raise ValueError('predictor width must divide heads, depth must be positive')
        self.input = nn.Linear(feature_dim, width)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        self.register_buffer('position', position_encoding(grid_size, width))
        layer = nn.TransformerEncoderLayer(width, heads, dim_feedforward=width * 4,
                                           dropout=0.0, activation='gelu', batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, feature_dim))
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, context, mask):
        # Masked DINO outputs are NOT predictor inputs; replace them with learned queries.
        tokens = torch.where(mask.unsqueeze(-1), self.mask_token, self.input(context))
        return self.output(self.blocks(tokens + self.position))


class FrozenDinoJEPA(nn.Module):
    def __init__(self, backbone, image_size=224, predictor_width=192, predictor_depth=2,
                 predictor_heads=6, mask_blocks=2):
        super().__init__()
        if image_size % backbone.patch_size or image_size < backbone.patch_size:
            raise ValueError('image_size must be a positive multiple of backbone patch size')
        self.grid_size = image_size // backbone.patch_size
        if not 2 <= mask_blocks <= self.grid_size:
            raise ValueError('mask_blocks must be between 2 and grid_size')
        self.mask_blocks = mask_blocks
        self.backbone = backbone.requires_grad_(False).eval()
        self.predictor = PatchPredictor(backbone.embed_dim, predictor_width, predictor_depth,
                                        predictor_heads, self.grid_size)
        self.config = {'image_size': image_size, 'predictor_width': predictor_width,
                       'predictor_depth': predictor_depth, 'predictor_heads': predictor_heads,
                       'mask_blocks': mask_blocks}

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def encode(self, images, masks=None):
        # The official backbone replaces patch embeddings BEFORE self-attention.
        features = self.backbone.forward_features(images, masks=masks)['x_norm_patchtokens'].float()
        if features.shape[1] != self.grid_size ** 2 or not torch.isfinite(features).all():
            raise ValueError('Invalid DINOv3 patch features')
        return features

    def forward(self, images, mask):
        mask = mask.to(device=images.device, dtype=torch.bool)
        if mask.shape != (len(images), self.grid_size ** 2) or not mask.any(1).all() or mask.all(1).any():
            raise ValueError('Each mask must hide some, but not all, image patches')
        target = self.encode(images)
        context = self.encode(images, mask)
        prediction = self.predictor(context, mask)
        return prediction, target

    def prediction_loss(self, images, mask):
        prediction, target = self(images, mask)
        residual = (prediction.float() - target).square().mean(-1)
        return residual[mask.to(residual.device)].mean()

    @torch.no_grad()
    def energy_map(self, images):
        self.eval()
        target = self.encode(images)
        energy = torch.zeros(target.shape[:2], device=images.device)
        for patch_mask in tiled_masks(self.grid_size, self.mask_blocks):
            mask = patch_mask.to(images.device).unsqueeze(0).expand(len(images), -1)
            prediction = self.predictor(self.encode(images, mask), mask)
            residual = (prediction.float() - target).square().mean(-1)
            energy[:, mask[0]] = residual[:, mask[0]]
        if not torch.isfinite(energy).all():
            raise FloatingPointError('Non-finite patch energy')
        return energy.reshape(-1, self.grid_size, self.grid_size)


def tiled_masks(grid_size, blocks=2):
    """Deterministic block cover: every patch is hidden/scored exactly once."""
    if not 2 <= blocks <= grid_size:
        raise ValueError('Need between 2 and grid_size blocks per axis')
    boundaries = [i * grid_size // blocks for i in range(blocks + 1)]
    result = []
    for row in range(blocks):
        for col in range(blocks):
            mask = torch.zeros(grid_size, grid_size, dtype=torch.bool)
            mask[boundaries[row]:boundaries[row + 1], boundaries[col]:boundaries[col + 1]] = True
            result.append(mask.flatten())
    return result


def random_block_masks(batch_size, grid_size, blocks=2, generator=None):
    """Random contiguous target block, at the inference block scale."""
    if blocks < 2 or blocks > grid_size:
        raise ValueError('Invalid blocks per axis')
    side = math.ceil(grid_size / blocks)
    masks = torch.zeros(batch_size, grid_size, grid_size, dtype=torch.bool)
    positions = torch.randint(grid_size - side + 1, (batch_size, 2), generator=generator)
    for mask, (row, col) in zip(masks, positions.tolist()):
        mask[row:row + side, col:col + side] = True
    return masks.flatten(1)


def topk_energy(energy, fraction=0.1):
    if not 0 < fraction <= 1:
        raise ValueError('top-k fraction must be in (0, 1]')
    flat = energy.flatten(1)
    if not torch.isfinite(flat).all() or (flat < 0).any():
        raise ValueError('Energy must be finite and nonnegative')
    count = max(1, math.ceil(flat.shape[1] * fraction))
    return flat.topk(count, dim=1).values.mean(1)
