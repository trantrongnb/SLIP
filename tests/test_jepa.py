import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

import jepa_eval
import jepa_train
from frame_manifest import Frame, assert_disjoint, read_manifest
from jepa_data import DinoFrameDataset, preprocessing_config
from jepa_model import FrozenDinoJEPA, random_block_masks, tiled_masks, topk_energy
from jepa_utils import file_digest, load_torch
from prepare_data import write_splits
from prepare_jepa_data import make_dev_splits


class ToyBackbone(nn.Module):
    """Small contextual encoder that masks patches before any cross-patch mixing."""
    patch_size = 16
    embed_dim = 8
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, self.embed_dim, self.patch_size, stride=self.patch_size)
        self.calls = []
    def forward_features(self, images, masks=None):
        tokens = self.patch(images).flatten(2).transpose(1, 2)
        self.calls.append(None if masks is None else masks.detach().clone())
        if masks is not None:
            tokens = tokens.masked_fill(masks.unsqueeze(-1), 0)
        return {'x_norm_patchtokens': tokens + tokens.mean(1, keepdim=True)}


def tiny_model():
    return FrozenDinoJEPA(ToyBackbone(), image_size=32, predictor_width=16,
                          predictor_depth=1, predictor_heads=4)


def create_splits(tmp_path, splits):
    root = tmp_path / 'images'
    for frames in splits.values():
        for frame in frames:
            path = root / frame.path
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((32, 32, 3), 100 + len(frame.path), np.uint8)).save(path)
    output = tmp_path / 'splits'
    write_splits(splits, output, {})
    return root, output


def test_dev_groups_preserve_base_train_and_fixed_test(tmp_path):
    splits = {
        'train': [Frame('train/live_train.png', 0, 'training')],
        'validation': [Frame(f'train/live_{g}_{i}.png', 0, f'live{g}') for g in range(4) for i in range(2)]
                      + [Frame('train/spoof.png', 1, 'spoof')],
        'test': [Frame('val/live.png', 0, 'test_live'), Frame('val/spoof.png', 1, 'test_spoof')],
    }
    root, source = create_splits(tmp_path, splits)
    first, metadata = make_dev_splits(source, root, seed=42)
    second, _ = make_dev_splits(source, root, seed=42)
    assert first == second
    assert first['train'] == splits['train'] and first['test'] == splits['test']
    assert all(f.label == 0 for name in ['train', 'validation_live', 'calibration_live'] for f in first[name])
    assert {f.path for f in first['validation_live'] + first['calibration_live']} == {f.path for f in splits['validation'] if f.label == 0}
    assert metadata['ignored_validation_spoof_frames'] == 1
    assert_disjoint(*first.values())


def test_raw_preprocessing_preserves_constant_color_and_face_crop(tmp_path):
    root, splits = create_splits(tmp_path, {'train': [Frame('train/live.png', 0, 'live')]})
    path = root / 'train/live.png'
    image = np.zeros((32, 32, 3), np.uint8)
    image[:, 16:, :] = 255
    Image.fromarray(image).save(path)
    boxes = tmp_path / 'boxes.csv'
    boxes.write_text('path,x0,y0,x1,y1\ntrain/live.png,0.5,0,1,1\n')
    dataset = DinoFrameDataset(splits / 'train.csv', root, 32, boxes)
    tensor, label, _path = dataset[0]
    expected = (torch.ones(3) - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
    torch.testing.assert_close(tensor[:, 0, 0], expected)
    assert label == 0 and tensor.shape == (3, 32, 32)
    boxes.write_text('path,x0,y0,x1,y1\ntrain/other.png,0,0,1,1\n')
    with pytest.raises(ValueError, match='Missing face box'):
        DinoFrameDataset(splits / 'train.csv', root, 32, boxes)


def test_target_pixels_cannot_leak_into_context_encoder():
    model = tiny_model()
    images = torch.randn(1, 3, 32, 32)
    mask = torch.tensor([[True, False, False, False]])
    modified = images.clone()
    modified[:, :, :16, :16] += 10
    prediction, target = model(images, mask)
    modified_prediction, modified_target = model(modified, mask)
    torch.testing.assert_close(prediction, modified_prediction)
    assert not torch.allclose(target, modified_target)
    assert model.backbone.calls[0] is None
    assert torch.equal(model.backbone.calls[1], mask)
    with pytest.raises(ValueError, match='some, but not all'):
        model(images, torch.ones_like(mask))


def test_optimizer_updates_predictor_only_and_loss_uses_hidden_patches():
    model = tiny_model().train()
    assert not model.backbone.training
    before_backbone = {name: value.clone() for name, value in model.backbone.state_dict().items()}
    before_predictor = {name: value.clone() for name, value in model.predictor.state_dict().items()}
    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=1e-3)
    batch = (torch.randn(2, 3, 32, 32), torch.zeros(2, dtype=torch.long), ['a', 'b'])
    loss, _ = jepa_train.train_step(model, batch, optimizer, 'cpu', torch.Generator().manual_seed(42))
    assert np.isfinite(loss)
    assert all(not p.requires_grad and p.grad is None for p in model.backbone.parameters())
    for name, value in model.backbone.state_dict().items():
        torch.testing.assert_close(value, before_backbone[name], rtol=0, atol=0)
    assert any(not torch.equal(value, before_predictor[name]) for name, value in model.predictor.state_dict().items())
    mask = torch.tensor([[True, False, False, False]]).expand(2, -1)
    prediction, target = model(batch[0], mask)
    expected = (prediction - target).square().mean(-1)[mask].mean()
    torch.testing.assert_close(model.prediction_loss(batch[0], mask), expected)


def test_masks_cover_all_patches_once_and_topk_is_correct():
    masks = torch.stack(tiled_masks(5, 2))
    assert torch.equal(masks.sum(0), torch.ones(25, dtype=torch.long))
    first = random_block_masks(3, 5, generator=torch.Generator().manual_seed(7))
    second = random_block_masks(3, 5, generator=torch.Generator().manual_seed(7))
    assert torch.equal(first, second) and torch.all(first.sum(1) == 9)
    torch.testing.assert_close(topk_energy(torch.tensor([[[1., 2.], [3., 8.]]]), .5), torch.tensor([5.5]))
    with pytest.raises(ValueError):
        topk_energy(torch.ones(1, 2, 2), 0)


def test_energy_map_is_deterministic_and_independent_of_batch_partition():
    model = tiny_model()
    images = torch.randn(3, 3, 32, 32)
    together = model.energy_map(images)
    separate = torch.cat([model.energy_map(image.unsqueeze(0)) for image in images])
    torch.testing.assert_close(together, separate, atol=1e-6, rtol=1e-5)
    assert torch.isfinite(together).all() and (together >= 0).all()


def test_live_quantile_handles_ties_and_rejects_spoof_calibration():
    threshold, cutoff = jepa_eval.live_quantile_threshold([0] * 100, np.arange(100), .01)
    assert cutoff == 99 and np.mean(np.arange(100) >= threshold) <= .01
    threshold, cutoff = jepa_eval.live_quantile_threshold([0] * 5, [.3] * 5)
    assert threshold > cutoff and not np.any(np.array([.3] * 5) >= threshold)
    with pytest.raises(ValueError, match='live'):
        jepa_eval.live_quantile_threshold([0, 1], [.1, .2])
    with pytest.raises(ValueError):
        jepa_eval.live_quantile_threshold([0], [float('nan')])


def eval_args(root, splits, output, checkpoint):
    return argparse.Namespace(
        data_root=root, train_manifest=splits / 'train.csv', validation_manifest=splits / 'validation_live.csv',
        calibration_manifest=splits / 'calibration_live.csv', test_manifest=splits / 'test.csv',
        calibration=None, checkpoint=checkpoint, output_dir=output, mode='all', alpha=.01,
        seed=42, batch_size=2, workers=0, device='cpu', face_boxes=None,
        backbone_source=None, backbone_weights=None, allow_partial_checkpoint=False,
    )


def test_pipeline_calibrates_only_live_and_freezes_threshold_before_test(tmp_path, monkeypatch):
    splits = {
        'train': [Frame('train/training.png', 0, 'training')],
        'validation_live': [Frame('train/monitor.png', 0, 'monitor')],
        'calibration_live': [Frame(f'train/cal_{i}.png', 0, f'cal{i}') for i in range(3)],
        'test': [Frame('val/live.png', 0, 'test_live'), Frame('val/spoof.png', 1, 'test_spoof')],
    }
    root, split_dir = create_splits(tmp_path, splits)
    checkpoint_path = tmp_path / 'last.pth'
    checkpoint_path.write_bytes(b'fixed checkpoint')
    preprocessing = preprocessing_config(32, None)
    checkpoint = {
        'model_config': {'image_size': 32}, 'scoring': {'topk_fraction': .1},
        'backbone': {'architecture': 'test'}, 'preprocessing': preprocessing, 'completed_schedule': True,
        'manifest_sha256': {name: file_digest(split_dir / f'{name}.csv') for name in ['train', 'validation_live']},
        'training': {'selection': 'fixed epoch'},
    }
    monkeypatch.setattr(jepa_eval, 'load_model', lambda *_args: (None, checkpoint))
    calls = []
    def score(_model, loader, _device, _fraction):
        frames = loader.dataset.frames
        is_test = frames[0].path.startswith('val/')
        calls.append('test' if is_test else 'calibration_live')
        scores = [.9, .1] if is_test else [.1, .2, .3]
        return np.array([f.label for f in frames]), np.array(scores), [f.path for f in frames]
    monkeypatch.setattr(jepa_eval, 'score_frames', score)
    args = eval_args(root, split_dir, tmp_path / 'results', checkpoint_path)
    jepa_eval.evaluate(args)
    calibration = json.loads((args.output_dir / 'calibration.json').read_text())
    metrics = json.loads((args.output_dir / 'test_metrics.json').read_text())['metrics']
    assert calls == ['calibration_live', 'test']
    assert calibration['live_quantile_cutoff'] == .3
    assert calibration['threshold'] == metrics['threshold']
    assert metrics['ACER'] == 1.0  # Deliberately bad test scores never alter threshold.
    assert calibration['empirical_calibration_BPCER'] == 0
    with pytest.raises(FileExistsError):
        jepa_eval.evaluate(args)
    args.mode, args.calibration = 'test', args.output_dir / 'calibration.json'
    args.output_dir = tmp_path / 'separate_test'
    jepa_eval.evaluate(args)
    assert calls == ['calibration_live', 'test', 'test']
    checkpoint_path.write_bytes(b'modified')
    args.output_dir = tmp_path / 'changed_checkpoint'
    with pytest.raises(ValueError, match='checkpoint has changed'):
        jepa_eval.evaluate(args)


@pytest.mark.parametrize('max_steps', [0, 1])
def test_training_saves_two_predictor_only_checkpoints_and_marks_partial(tmp_path, monkeypatch, max_steps):
    root, splits = create_splits(tmp_path, {
        'train': [Frame(f'train/live{i}.png', 0, f'train{i}') for i in range(2)],
        'validation_live': [Frame('train/monitor.png', 0, 'monitor')],
    })
    monkeypatch.setattr(jepa_train, 'load_backbone', lambda *_args: (ToyBackbone(), {'architecture': 'toy'}))
    args = argparse.Namespace(
        data_root=root, train_manifest=splits / 'train.csv', validation_manifest=splits / 'validation_live.csv',
        face_boxes=None, backbone_source=None, backbone_weights=None, output_dir=tmp_path / 'run',
        device='cpu', epochs=2, batch_size=2, workers=0, learning_rate=1e-3, image_size=32,
        predictor_width=16, predictor_depth=1, predictor_heads=4, mask_blocks=2, topk_fraction=.1,
        seed=42, max_grad_norm=1., save_every_steps=1, max_steps=max_steps,
    )
    jepa_train.train(args)
    assert sorted(p.name for p in args.output_dir.glob('*.pth')) == ['best.pth', 'last.pth']
    last = load_torch(args.output_dir / 'last.pth')
    assert 'model' not in last and 'backbone' not in last['predictor']
    assert last['completed_schedule'] == (max_steps == 0)
    assert len(json.loads((args.output_dir / 'history.json').read_text())) == (2 if not max_steps else 1)
    with pytest.raises(FileExistsError):
        jepa_train.train(args)


def test_partial_checkpoint_rejected_before_loading_backbone(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'last.pth'
    torch.save({'format': 'dino-jepa-v1', 'completed_schedule': False}, checkpoint)
    monkeypatch.setattr(jepa_eval, 'load_backbone', lambda *_args: pytest.fail('must reject first'))
    with pytest.raises(ValueError, match='completed fixed schedule'):
        jepa_eval.load_model(checkpoint, argparse.Namespace(allow_partial_checkpoint=False))


def test_nonfinite_dev_loss_stops_before_optimizer_update(monkeypatch):
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=1e-3)
    monkeypatch.setattr(model, 'prediction_loss', lambda *_args: next(model.predictor.parameters()).sum() * float('nan'))
    calls = []
    monkeypatch.setattr(optimizer, 'step', lambda: calls.append('step'))
    batch = (torch.ones(1, 3, 32, 32), torch.zeros(1, dtype=torch.long), ['frame.png'])
    with pytest.raises(FloatingPointError, match='prediction loss'):
        jepa_train.train_step(model, batch, optimizer, 'cpu', torch.Generator().manual_seed(1))
    assert not calls and not optimizer.state


def test_dino_setup_rejects_wrong_weights_and_never_installs_them(tmp_path):
    from scripts.download_dinov3 import COMMIT, WEIGHT_NAME, setup
    from jepa_model import DINOV3_COMMIT, DINO_WEIGHTS, load_backbone
    assert (COMMIT, WEIGHT_NAME) == (DINOV3_COMMIT, DINO_WEIGHTS)
    output = tmp_path / 'assets'
    source = output / 'source'
    source.mkdir(parents=True)
    (source / 'SOURCE_COMMIT').write_text(COMMIT)
    wrong = tmp_path / 'wrong.pth'
    wrong.write_bytes(b'wrong/corrupt/not a DINOv3 weight file')
    args = argparse.Namespace(output_dir=output, weights_file=wrong, weights_url=None)
    with pytest.raises(ValueError, match='Wrong/corrupt'):
        setup(args)
    assert not (output / WEIGHT_NAME).exists()
    assert not list(output.glob('.weights-*'))
    with pytest.raises(FileNotFoundError, match='assets missing'):
        load_backbone(source, output / WEIGHT_NAME)


def test_checkpoint_refuses_a_different_frozen_backbone(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'last.pth'
    torch.save({'format': 'dino-jepa-v1', 'completed_schedule': True,
                'backbone': {'weights_sha256': 'original'}}, checkpoint)
    monkeypatch.setattr(jepa_eval, 'load_backbone', lambda *_args: (ToyBackbone(), {'weights_sha256': 'different'}))
    args = argparse.Namespace(allow_partial_checkpoint=False, backbone_source=None, backbone_weights=None)
    with pytest.raises(ValueError, match='assets differ'):
        jepa_eval.load_model(checkpoint, args)
