"""Patch position encodings and block masks for cue-JEPA."""

import math

import torch

def position_encoding(grid_size, width):
    if width % 4:
        raise ValueError('predictor width must be divisible by 4')
    yy, xx = torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing='ij')
    omega = 1 / (10000 ** (torch.arange(width // 4).float() / (width // 4)))
    x, y = xx.flatten().float()[:, None] * omega, yy.flatten().float()[:, None] * omega
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], dim=-1).unsqueeze(0)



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
