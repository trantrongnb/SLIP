"""Label-grounded predictive loss and non-contrastive view regularization."""

import torch
from torch.nn import functional as F

from cue_jepa_model import relative_energy, signed_topk
from feature_regularization import invariance_variance_covariance


def predictive_terms(prediction, target, mask, cue_ids, temperature, topk_fraction, margin):
    errors = (prediction - target[:, None]).square().sum(-1)
    batch = torch.arange(len(errors), device=errors.device)
    matched = errors[batch, cue_ids]
    reconstruction = matched[mask].mean()
    means = (errors * mask[:, None]).sum(-1) / mask.sum(1, keepdim=True)
    correct = means[batch, cue_ids]
    wrong = torch.ones_like(means, dtype=torch.bool)
    wrong[batch, cue_ids] = False
    # Supervised margin between cue hypotheses, not in-batch contrastive learning.
    cue_margin = F.relu(margin + correct[:, None] - means)[wrong].mean()
    energy = relative_energy(errors, temperature)[2]
    # Training uses a shared mask, so each image has the same hidden patch count.
    if not torch.equal(mask, mask[:1].expand_as(mask)):
        raise ValueError('Loss requires the same mask across images')
    score = signed_topk(energy[:, mask[0]], topk_fraction)
    sign = torch.where(cue_ids == 0, -1., 1.)
    separation = F.relu(margin - sign * score).mean()
    return dict(reconstruction=reconstruction, cue_margin=cue_margin, separation=separation)


def training_loss(model, views, mask, cue_ids, config, regularization_scale=1., reference=None):
    if views.ndim != 5 or views.shape[1] != 2 or len(views) < 2:
        raise ValueError('Need two aligned views and batch >= 2')
    terms, representations, distill = {}, [], []
    for view in views.unbind(1):
        prediction, target, representation = model(view, mask)
        values = predictive_terms(prediction, target, mask, cue_ids, model.config['temperature'],
                                   config['topk_fraction'], config['margin'])
        for key, value in values.items():
            terms[key] = terms.get(key, 0.) + value / 2
        representations.append(representation)
        if reference is not None:
            with torch.no_grad():
                old_prediction, _, old_representation = reference(view, mask)
            # Preserve old cue behavior on replay AND incoming examples.
            distill.append((prediction[:, :len(reference.cues)] - old_prediction).square().sum(-1).mean()
                           + F.mse_loss(representation, old_representation))
    terms.update(invariance_variance_covariance(*representations, variance_target=config['variance_target']))
    total = terms['reconstruction'] + config['cue_margin_weight'] * terms['cue_margin'] + config['separation_weight'] * terms['separation']
    total = total + regularization_scale * sum(config[f'{key}_weight'] * terms[key]
                                               for key in ['invariance', 'variance', 'covariance'])
    if reference is not None:
        terms['distillation'] = sum(distill) / len(distill)
        total = total + config['distillation_weight'] * terms['distillation']
    return total, terms
