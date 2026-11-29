"""Non-contrastive regularization of paired image representations."""

import torch
from torch.nn import functional as F


def invariance_variance_covariance(first, second, variance_target=0.1):
    """VICReg-inspired statistics across images, not correlated patch samples.

    Inputs pool predictions of the same masked region in two aligned views.
    The variance floor is configurable in the DINO feature space.
    """
    if first.ndim != 2 or first.shape != second.shape or len(first) < 2:
        raise ValueError('Regularization requires matching [batch, feature] tensors and batch >= 2')
    if variance_target <= 0:
        raise ValueError('variance_target must be positive')
    first, second = first.float(), second.float()
    invariance = F.mse_loss(first, second)
    variance, covariance = [], []
    for features in (first, second):
        centered = features - features.mean(0)
        std = (features.var(0, unbiased=False) + 1e-4).sqrt()
        variance.append(F.relu(variance_target - std).mean())
        cov = centered.T @ centered / (len(features) - 1)
        off_diagonal = cov - torch.diag_embed(cov.diagonal())
        covariance.append(off_diagonal.square().sum() / features.shape[1])
    return {'invariance': invariance, 'variance': sum(variance) / 2,
            'covariance': sum(covariance) / 2}
