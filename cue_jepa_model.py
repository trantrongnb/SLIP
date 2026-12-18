"""CUE-LQ: Energy-Based Cue Maps with Live-Quantile Thresholding
for Open-World Face Anti-Spoofing.

Cue-conditioned JEPA with EMA targets and normalized patch errors.

Cues are supervised learned embeddings, not a pretrained language encoder.
The residual adapter operates on patch features after the DINO transformer.
"""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from patch_masks import position_encoding, tiled_masks


def validate_cues(cues):
    if not isinstance(cues, list) or len(cues) < 2:
        raise ValueError('Need live first and at least one attack cue')
    if any(not isinstance(c, dict) or set(c) != {'id', 'label', 'description'} for c in cues):
        raise ValueError('Each cue requires exactly id,label,description')
    if [c['label'] for c in cues] != [0] + [1] * (len(cues) - 1):
        raise ValueError('Cue zero must be live; remaining cues must be attacks')
    if any(not isinstance(c[k], str) or not c[k].strip() for c in cues for k in ['id', 'description']):
        raise ValueError('Cue IDs and descriptions must be nonempty strings')
    if len({c['id'] for c in cues}) != len(cues):
        raise ValueError('Duplicate cue IDs')


def relative_energy(errors, temperature):
    """errors [B, live+attacks, patches]; normalized soft minimum over attacks."""
    if errors.ndim != 3 or errors.shape[1] < 2 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Expected [batch, >=2 cues, patches] and positive temperature')
    live = errors[:, 0]
    attacks = -temperature * (torch.logsumexp(-errors[:, 1:] / temperature, dim=1)
                               - math.log(errors.shape[1] - 1))
    return live, attacks, live - attacks


def signed_topk(energy, fraction):
    if energy.ndim < 2 or not 0 < fraction <= 1 or not torch.isfinite(energy).all():
        raise ValueError('Invalid energy or top-k fraction')
    flattened = energy.flatten(1)
    count = max(1, math.ceil(flattened.shape[1] * fraction))
    return flattened.topk(count, dim=1).values.mean(1)


class ResidualAdapter(nn.Module):
    def __init__(self, dimension, bottleneck):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, bottleneck),
                                 nn.GELU(), nn.Linear(bottleneck, dimension))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, value):
        return value + self.net(value)


class CuePredictor(nn.Module):
    def __init__(self, dimension, width, depth, heads, grid_size, cues, prompt_tokens):
        super().__init__()
        self.input = nn.Linear(dimension, width)
        self.query = nn.Parameter(torch.randn(1, 1, width) * .02)
        self.prompts = nn.ParameterList([nn.Parameter(torch.randn(prompt_tokens, width) * .02)
                                        for _ in range(cues)])
        self.register_buffer('position', position_encoding(grid_size, width))
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=0.,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dimension))

    def forward(self, context, mask):
        batch, patches, _ = context.shape
        prompts = torch.stack(list(self.prompts))
        count, prefix, width = prompts.shape
        tokens = torch.where(mask[..., None], self.query, self.input(context)) + self.position
        tokens = tokens[:, None].expand(-1, count, -1, -1)
        # Cue-specific query shift plus prefix makes each prediction conditional.
        tokens = tokens + mask[:, None, :, None] * prompts.mean(1)[None, :, None, :]
        prompt_batch = prompts[None].expand(batch, -1, -1, -1)
        joined = torch.cat([prompt_batch, tokens], dim=2).reshape(batch * count, prefix + patches, width)
        hidden = self.blocks(joined)[:, prefix:]
        return F.normalize(self.output(hidden), dim=-1).reshape(batch, count, patches, -1)


class CueJEPA(nn.Module):
    def __init__(self, backbone, cues, image_size=224, adapter_dim=64, predictor_width=192,
                 predictor_depth=2, predictor_heads=6, prompt_tokens=4, projector_dim=128,
                 mask_blocks=2, backbone_mode='frozen', temperature=.1):
        super().__init__()
        validate_cues(cues)
        if (image_size % backbone.patch_size or image_size < backbone.patch_size or
                min(adapter_dim, predictor_width, predictor_depth, predictor_heads, prompt_tokens, projector_dim) < 1
                or predictor_width % predictor_heads or predictor_width % 4):
            raise ValueError('Invalid image, adapter, predictor or prompt dimensions')
        self.grid_size = image_size // backbone.patch_size
        tiled_masks(self.grid_size, mask_blocks)
        if backbone_mode not in {'frozen', 'last2'} or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('Invalid backbone mode or temperature')
        self.cues = copy.deepcopy(cues)
        self.config = dict(cues=self.cues, image_size=image_size, adapter_dim=adapter_dim,
                           predictor_width=predictor_width, predictor_depth=predictor_depth,
                           predictor_heads=predictor_heads, prompt_tokens=prompt_tokens,
                           projector_dim=projector_dim, mask_blocks=mask_blocks,
                           backbone_mode=backbone_mode, temperature=temperature)
        self.backbone = backbone.requires_grad_(False).eval()
        self.target_backbone = None
        if backbone_mode == 'last2':
            if not hasattr(backbone, 'blocks') or len(backbone.blocks) < 2:
                raise ValueError('last2 requires transformer blocks')
            self.target_backbone = copy.deepcopy(backbone).requires_grad_(False).eval()
            for block in self.backbone.blocks[-2:]:
                block.requires_grad_(True)
        self.adapter = ResidualAdapter(backbone.embed_dim, adapter_dim)
        self.target_adapter = copy.deepcopy(self.adapter).requires_grad_(False)
        self.predictor = CuePredictor(backbone.embed_dim, predictor_width, predictor_depth,
                                      predictor_heads, self.grid_size, len(cues), prompt_tokens)
        self.projector = nn.Sequential(nn.Linear(backbone.embed_dim, projector_dim), nn.GELU(),
                                       nn.Linear(projector_dim, projector_dim))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.target_adapter.eval()
        if self.target_backbone is not None:
            self.target_backbone.eval()
        return self

    @torch.no_grad()
    def target(self, images):
        backbone = self.target_backbone if self.target_backbone is not None else self.backbone
        features = backbone.forward_features(images)['x_norm_patchtokens'].float()
        return F.normalize(self.target_adapter(features), dim=-1)

    def context(self, images, mask):
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.config['backbone_mode'] == 'last2'):
            features = self.backbone.forward_features(images, masks=mask)['x_norm_patchtokens'].float()
        return self.adapter(features)

    def forward(self, images, mask):
        if mask.dtype != torch.bool or mask.shape != (len(images), self.grid_size ** 2):
            raise ValueError('Mask must be Boolean [batch, patches]')
        if not mask.any(1).all() or mask.all(1).any():
            raise ValueError('Each mask must hide some, but not all patches')
        context = self.context(images, mask)
        visible = (~mask).unsqueeze(-1)
        pooled = (context * visible).sum(1) / visible.sum(1)
        return self.predictor(context, mask), self.target(images), self.projector(pooled)

    @torch.no_grad()
    def update_teacher(self, momentum):
        if not 0 <= momentum <= 1:
            raise ValueError('EMA momentum must be in [0,1]')
        pairs = [(self.adapter, self.target_adapter)]
        if self.target_backbone is not None:
            pairs.append((self.backbone, self.target_backbone))
        for student, teacher in pairs:
            for source, target in zip(student.parameters(), teacher.parameters()):
                target.lerp_(source, 1 - momentum)
            for source, target in zip(student.buffers(), teacher.buffers()):
                target.copy_(source)

    def configure_incremental(self, old_cue_count, adaptation):
        if not 2 <= old_cue_count <= len(self.cues) or adaptation not in {'prompt-only', 'replay'}:
            raise ValueError('Invalid incremental setup')
        if adaptation == 'prompt-only':
            if old_cue_count == len(self.cues):
                raise ValueError('prompt-only requires at least one new cue')
            self.requires_grad_(False)
            for prompt in self.predictor.prompts[old_cue_count:]:
                prompt.requires_grad_(True)
        for prompt in self.predictor.prompts[:old_cue_count]:
            prompt.requires_grad_(False)

    @torch.no_grad()
    def error_maps(self, images):
        self.eval()
        target = self.target(images)
        errors = torch.zeros(len(images), len(self.cues), self.grid_size ** 2, device=images.device)
        for tile in tiled_masks(self.grid_size, self.config['mask_blocks']):
            mask = tile.to(images.device)[None].expand(len(images), -1)
            prediction = self.predictor(self.context(images, mask), mask)
            residual = (prediction - target[:, None]).square().sum(-1)
            errors[:, :, mask[0]] = residual[:, :, mask[0]]
        if not torch.isfinite(errors).all():
            raise FloatingPointError('Non-finite cue error maps')
        return errors

    @torch.no_grad()
    def energy_map(self, images):
        return relative_energy(self.error_maps(images), self.config['temperature'])[2].reshape(
            -1, self.grid_size, self.grid_size)
