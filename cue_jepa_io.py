"""Versioned artifacts and split provenance for cue-conditioned experiments."""

import copy
from dataclasses import asdict

import torch

from cue_jepa_model import CueJEPA
from frame_manifest import Frame, assert_disjoint
from dino_backbone import load_backbone
from experiment_utils import load_torch


FORMAT = 'cue-jepa-v1'


def union_records(*collections):
    result = {}
    for collection in collections:
        for frame in collection:
            if frame.path in result and result[frame.path] != frame:
                raise ValueError(f'Conflicting historical frame metadata: {frame.path}')
            result[frame.path] = frame
    return list(result.values())


def historical_frames(checkpoint, key):
    return [Frame(**row) for row in checkpoint.get(key, [])]


def protect_splits(training, protected, previous=None):
    previous = previous or {}
    all_training = union_records(historical_frames(previous, 'training_frames'), training)
    all_protected = union_records(historical_frames(previous, 'protected_frames'), protected)
    assert_disjoint(all_training, all_protected)
    return dict(training_frames=[asdict(f) for f in all_training],
                protected_frames=[asdict(f) for f in all_protected])


def load_model(path, source, weights, device='cpu', allow_partial=False):
    payload = load_torch(path)
    if payload.get('format') != FORMAT:
        raise ValueError('Expected a cue-jepa-v1 checkpoint; old dev checkpoints are incompatible')
    if not payload.get('completed_schedule') and not allow_partial:
        raise ValueError('Incomplete training schedule; allow partial only for smoke/debug runs')
    backbone, info = load_backbone(source, weights, 'dinov3_vitt16')
    if info != payload['backbone']:
        raise ValueError('Backbone assets differ from checkpoint')
    model = CueJEPA(backbone, **payload['model_config'])
    model.load_state_dict(payload['model'], strict=True)
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError('Checkpoint contains non-finite tensors')
    return model.to(device).eval(), payload


def extend_model(previous, cues, adaptation):
    old_count = len(previous.cues)
    if len(cues) < old_count or cues[:old_count] != previous.cues:
        raise ValueError('Existing cue IDs, order, labels and descriptions must remain unchanged; append only')
    config = copy.deepcopy(previous.config)
    config['cues'] = cues
    result = CueJEPA(copy.deepcopy(previous.backbone), **config)
    current = result.state_dict()
    old = previous.state_dict()
    extra = set(current) - set(old)
    expected = {f'predictor.prompts.{i}' for i in range(old_count, len(cues))}
    if extra != expected or set(old) - set(current):
        raise ValueError('Incremental model has unexpected parameter changes')
    current.update(old)
    result.load_state_dict(current, strict=True)
    result.configure_incremental(old_count, adaptation)
    return result
