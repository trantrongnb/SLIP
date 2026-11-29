import copy
import csv
import json

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

import cue_jepa_eval
import cue_jepa_io
import cue_jepa_train
from cue_jepa_data import CueFrameDataset
from cue_jepa_io import extend_model, protect_splits
from cue_jepa_losses import predictive_terms
from cue_jepa_model import CueJEPA, relative_energy, signed_topk
from frame_manifest import Frame
from experiment_utils import load_torch
from prepare_data import write_splits
from prepare_cue_data import source_index


class ToyBlockBackbone(nn.Module):
    """Contextual toy encoder with masks applied before token mixing."""
    patch_size = 16
    embed_dim = 8

    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, self.embed_dim, self.patch_size, stride=self.patch_size)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(8, 8), nn.GELU()) for _ in range(3)])

    def forward_features(self, images, masks=None):
        tokens = self.patch(images).flatten(2).transpose(1, 2)
        if masks is not None:
            tokens = tokens.masked_fill(masks.unsqueeze(-1), 0)
        tokens = tokens + tokens.mean(1, keepdim=True)
        for block in self.blocks:
            tokens = tokens + block(tokens + tokens.mean(1, keepdim=True))
        return {'x_norm_patchtokens': tokens}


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


CUES = [dict(id='live', label=0, description='a real person'),
        dict(id='print', label=1, description='a paper print')]
NEW_CUE = dict(id='replay', label=1, description='a video replay')
LOSS = dict(topk_fraction=.5, margin=.1, cue_margin_weight=.25, separation_weight=1.,
            invariance_weight=1., variance_weight=1., covariance_weight=.01,
            variance_target=.1, distillation_weight=1.)


def model(mode='frozen'):
    return CueJEPA(ToyBlockBackbone(), copy.deepcopy(CUES), image_size=32,
                   adapter_dim=4, predictor_width=16, predictor_depth=1,
                   predictor_heads=4, projector_dim=8, backbone_mode=mode)


def batch(cue_ids=(0, 1)):
    return torch.randn(len(cue_ids), 2, 3, 32, 32), torch.tensor([int(i > 0) for i in cue_ids]), ['x'] * len(cue_ids), torch.tensor(cue_ids)


def test_energy_sign_normalized_softmin_and_topk():
    errors = torch.tensor([[[1., 3., 0.], [2., 2., 1.], [2., 2., 1.]]])
    live, attack, energy = relative_energy(errors, .01)
    torch.testing.assert_close(attack, errors[:, 1])
    torch.testing.assert_close(energy, torch.tensor([[-1., 1., -1.]]))
    assert signed_topk(energy, 1 / 3).item() == 1
    assert signed_topk(-torch.ones(2, 2, 2), .25).tolist() == [-1., -1.]
    # Stable logsumexp even at very low temperature, without exp overflow.
    assert torch.isfinite(relative_energy(errors * 1000, 1e-4)[2]).all()
    assert torch.equal(live, errors[:, 0])


def test_signed_calibration_handles_negative_values_and_ties():
    threshold, cutoff = cue_jepa_eval.live_threshold(np.zeros(4), [-2., -1., -1., -1.], .25)
    assert cutoff == -1. and threshold > cutoff
    assert not (np.array([-2., -1., -1., -1.]) >= threshold).any()
    with pytest.raises(ValueError, match='live-only'):
        cue_jepa_eval.live_threshold([0, 1], [-1., 1.], .01)
    with pytest.raises(ValueError):
        cue_jepa_eval.live_threshold([0], [np.nan], .01)


def test_predictive_loss_rewards_correct_cues_and_energy_direction():
    target = torch.tensor([[[1., 0.], [1., 0.]], [[1., 0.], [1., 0.]]])
    prediction = torch.stack([torch.stack([target[0], -target[0]]),
                              torch.stack([-target[1], target[1]])])
    mask = torch.tensor([[True, False], [True, False]])
    values = predictive_terms(prediction, target, mask, torch.tensor([0, 1]), .1, .5, .1)
    assert all(value.item() == 0 for value in values.values())
    bad = predictive_terms(prediction.flip(1), target, mask, torch.tensor([0, 1]), .1, .5, .1)
    assert all(value.item() > 0 for value in bad.values())


@pytest.mark.parametrize('mode', ['frozen', 'last2'])
def test_teacher_stopgrad_exact_ema_and_masked_pixel_isolation(mode):
    network = model(mode).train()
    images = torch.randn(2, 3, 32, 32)
    mask = torch.tensor([[True, False, False, False]]).expand(2, -1)
    prediction, target, _ = network(images, mask)
    changed = images.clone()
    changed[:, :, :16, :16] += 100
    second, second_target, _ = network(changed, mask)
    torch.testing.assert_close(prediction, second)
    assert not torch.allclose(target, second_target)
    assert not target.requires_grad
    assert not torch.allclose(prediction[:, 0], prediction[:, 1])
    before = {k: p.detach().clone() for k, p in network.target_adapter.named_parameters()}
    with torch.no_grad():
        for parameter in network.adapter.parameters():
            parameter.add_(.01)
    network.update_teacher(.8)
    for (key, teacher), student in zip(network.target_adapter.named_parameters(), network.adapter.parameters()):
        torch.testing.assert_close(teacher, before[key] * .8 + student * .2)
    assert all(not p.requires_grad for p in network.target_adapter.parameters())
    if mode == 'last2':
        assert all(not p.requires_grad for p in network.target_backbone.parameters())
    assert not network.backbone.training


@pytest.mark.parametrize('mode', ['frozen', 'last2'])
def test_training_updates_prompts_adapter_and_ema_not_teacher_gradients(mode):
    network = model(mode).train()
    before = {k: v.clone() for k, v in network.state_dict().items()}
    optimizer = torch.optim.AdamW([p for p in network.parameters() if p.requires_grad], lr=.001)
    stats = cue_jepa_train.step(network, batch(), optimizer, 'cpu', torch.Generator().manual_seed(1), LOSS)
    assert np.isfinite(list(stats.values())).all()
    for index, parameter in enumerate(network.predictor.prompts):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0
        assert not torch.equal(parameter, before[f'predictor.prompts.{index}'])
    assert not torch.equal(network.adapter.net[-1].weight, before['adapter.net.3.weight'])
    assert not torch.equal(network.target_adapter.net[-1].weight, before['target_adapter.net.3.weight'])
    assert all(p.grad is None for p in network.target_adapter.parameters())
    if mode == 'frozen':
        for name, value in network.backbone.state_dict().items():
            torch.testing.assert_close(value, before['backbone.' + name], atol=0, rtol=0)
    else:
        assert all(p.grad is None for p in network.target_backbone.parameters())
        assert any(p.grad is not None for p in network.backbone.blocks[-1].parameters())


def test_tiled_energy_scores_each_patch_without_batch_dependence():
    network = model().eval()
    images = torch.randn(2, 3, 32, 32)
    errors = network.error_maps(images)
    expected = relative_energy(errors, network.config['temperature'])[2].reshape(2, 2, 2)
    torch.testing.assert_close(network.energy_map(images), expected)
    torch.testing.assert_close(network.energy_map(images[:1]), expected[:1], atol=1e-6, rtol=1e-5)
    assert errors.shape == (2, 2, 4) and torch.isfinite(errors).all()


def test_prompt_only_adaptation_keeps_old_cues_shared_weights_and_teacher_fixed():
    parent = model()
    child = extend_model(parent, CUES + [NEW_CUE], 'prompt-only').train()
    before = {k: v.clone() for k, v in child.state_dict().items()}
    optimizer = torch.optim.AdamW([p for p in child.parameters() if p.requires_grad], lr=.001, weight_decay=.1)
    cue_jepa_train.step(child, batch((2, 2)), optimizer, 'cpu', torch.Generator().manual_seed(1), LOSS,
                        update_teacher=False)
    for name, value in child.state_dict().items():
        if name != 'predictor.prompts.2':
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
    assert not torch.equal(child.predictor.prompts[2], before['predictor.prompts.2'])
    images = torch.randn(2, 3, 32, 32)
    torch.testing.assert_close(child.error_maps(images)[:, :2], parent.error_maps(images), atol=1e-6, rtol=1e-5)


def test_replay_adaptation_has_distillation_and_locked_old_cues():
    parent = model().requires_grad_(False).eval()
    child = extend_model(parent, CUES + [NEW_CUE], 'replay').train()
    optimizer = torch.optim.AdamW([p for p in child.parameters() if p.requires_grad], lr=.001)
    before = child.predictor.prompts[0].clone()
    stats = cue_jepa_train.step(child, batch((0, 1, 2)), optimizer, 'cpu', torch.Generator().manual_seed(1), LOSS, reference=parent)
    assert 'distillation' in stats and np.isfinite(stats['distillation'])
    torch.testing.assert_close(child.predictor.prompts[0], before, rtol=0, atol=0)
    assert all(p.grad is None for p in parent.parameters())
    with pytest.raises(ValueError, match='append only'):
        extend_model(parent, [CUES[0], NEW_CUE, CUES[1]], 'replay')


def test_historical_data_cannot_enter_future_holdouts_or_training():
    trained, held = Frame('train/a.jpg', 0, 'a'), Frame('val/b.jpg', 1, 'b')
    previous = protect_splits([trained], [held])
    with pytest.raises(ValueError, match='overlap'):
        protect_splits([held], [], previous)
    with pytest.raises(ValueError, match='overlap'):
        protect_splits([], [trained], previous)
    with pytest.raises(ValueError, match='overlap'):
        protect_splits([Frame('new.jpg', 1, 'b')], [], previous)


def make_cue_splits(tmp_path):
    root, splits = create_splits(tmp_path, {
        'train': [Frame('train/live.png', 0, 'train_live'), Frame('train/attack.png', 1, 'train_attack')],
        'validation_live': [Frame('train/monitor.png', 0, 'monitor')],
        'calibration_live': [Frame('train/cal.png', 0, 'cal')],
        'test': [Frame('val/live.png', 0, 'test_live'), Frame('val/attack.png', 1, 'test_attack')],
        'reserved': [Frame('train/reserved.png', 1, 'reserved')],
    })
    with (splits / 'train.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['path', 'label', 'group', 'cue_id', 'domain'])
        writer.writerows([['train/live.png', 0, 'train_live', 'live', 'd1'],
                          ['train/attack.png', 1, 'train_attack', 'print', 'd1']])
    (splits / 'cues.json').write_text(json.dumps(CUES))
    return root, splits


def test_dataset_checks_cue_binary_labels(tmp_path):
    root, splits = make_cue_splits(tmp_path)
    dataset = CueFrameDataset(splits / 'train.csv', root, CUES, 32)
    assert dataset[0][0].shape == (2, 3, 32, 32)
    bad = (splits / 'train.csv').read_text().replace(',print,', ',live,')
    (splits / 'train.csv').write_text(bad)
    with pytest.raises(ValueError, match='label mismatch'):
        CueFrameDataset(splits / 'train.csv', root, CUES, 32)


def test_train_calibrate_separate_test_roundtrip_and_binding(tmp_path, monkeypatch):
    root, splits = make_cue_splits(tmp_path)
    def backbone(*args, **kwargs):
        return ToyBlockBackbone(), {'architecture': 'toy-test-only'}
    monkeypatch.setattr(cue_jepa_train, 'load_backbone', backbone)
    monkeypatch.setattr(cue_jepa_io, 'load_backbone', backbone)
    run = tmp_path / 'run'
    args = cue_jepa_train.parser().parse_args([
        '--data-root', str(root), '--split-dir', str(splits), '--output-dir', str(run),
        '--image-size', '32', '--epochs', '1', '--batch-size', '2', '--device', 'cpu'])
    checkpoint = cue_jepa_train.train(args)
    payload = load_torch(checkpoint)
    assert payload['completed_schedule'] and payload['training']['phase'] == 'A'
    assert sorted(p.name for p in run.glob('*.pth')) == ['best.pth', 'last.pth']
    result = tmp_path / 'result'
    args = cue_jepa_eval.parser().parse_args([
        '--data-root', str(root), '--split-dir', str(splits), '--output-dir', str(result),
        '--checkpoint', str(checkpoint), '--device', 'cpu', '--mode', 'calibrate'])
    cue_jepa_eval.evaluate(args)
    assert not (result / 'test_metrics.json').exists()
    args.mode = 'test'
    cue_jepa_eval.evaluate(args)
    metrics = json.loads((result / 'test_metrics.json').read_text())['metrics']
    assert metrics['samples'] == 2 and np.isfinite(metrics['AUC'])
    # The calibrated checkpoint cannot silently change after a cue/domain update.
    args.output_dir = tmp_path / 'different_results'
    args.calibration = result / 'calibration.json'
    with checkpoint.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='checkpoint changed'):
        cue_jepa_eval.evaluate(args)


def test_partial_checkpoint_is_not_a_reportable_result(tmp_path, monkeypatch):
    root, splits = make_cue_splits(tmp_path)
    monkeypatch.setattr(cue_jepa_train, 'load_backbone', lambda *a, **k: (ToyBlockBackbone(), {}))
    args = cue_jepa_train.parser().parse_args([
        '--data-root', str(root), '--split-dir', str(splits), '--output-dir', str(tmp_path / 'smoke'),
        '--image-size', '32', '--epochs', '50', '--batch-size', '2', '--device', 'cpu', '--max-steps', '1'])
    checkpoint = cue_jepa_train.train(args)
    assert not load_torch(checkpoint)['completed_schedule']
    with pytest.raises(ValueError, match='Incomplete'):
        cue_jepa_io.load_model(checkpoint, 'unused', 'unused')


def test_auxiliary_labels_are_inverted_and_ambiguity_is_retained(tmp_path):
    (tmp_path / 'photo').mkdir()
    (tmp_path / 'replay_clear').mkdir()
    (tmp_path / 'photo/list.csv').write_text('filename,label\nnot_live/a.jpg,0\nlive/l.jpg,1\n')
    (tmp_path / 'replay_clear/list.csv').write_text('a.jpg,0\nb.jpg,0\n')
    lookup, hashes = source_index(tmp_path)
    assert lookup['l.jpg'] == {(0, 'live')}
    assert lookup['b.jpg'] == {(1, 'replay')}
    assert lookup['a.jpg'] == {(1, 'print'), (1, 'replay')}
    assert set(hashes) == {'photo', 'replay_clear'}


def test_phase_b_cli_replay_checkpoint_can_be_evaluated(tmp_path, monkeypatch):
    root, splits = make_cue_splits(tmp_path)
    def backbone(*args, **kwargs):
        return ToyBlockBackbone(), {'architecture': 'toy-test-only'}
    monkeypatch.setattr(cue_jepa_train, 'load_backbone', backbone)
    monkeypatch.setattr(cue_jepa_io, 'load_backbone', backbone)
    common = ['--data-root', str(root), '--split-dir', str(splits), '--epochs', '1',
              '--batch-size', '2', '--device', 'cpu', '--image-size', '32']
    parent_path = cue_jepa_train.train(cue_jepa_train.parser().parse_args(common + ['--output-dir', str(tmp_path / 'phase_a')]))
    new_cues = tmp_path / 'domain2_cues.json'
    new_cues.write_text(json.dumps(CUES + [NEW_CUE]))
    for name in ['new_live.png', 'new_attack.png']:
        Image.fromarray(np.full((32, 32, 3), 130, dtype=np.uint8)).save(root / name)
    incoming = tmp_path / 'incoming.csv'
    incoming.write_text('path,label,group,cue_id,domain\nnew_live.png,0,new_live,live,d2\nnew_attack.png,1,new_attack,replay,d2\n')
    args = cue_jepa_train.parser().parse_args(common + [
        '--output-dir', str(tmp_path / 'phase_b'), '--init-checkpoint', str(parent_path),
        '--train-manifest', str(incoming), '--replay-manifest', str(splits / 'train.csv'),
        '--cues', str(new_cues), '--adaptation', 'replay'])
    child_path = cue_jepa_train.train(args)
    parent, child = load_torch(parent_path), load_torch(child_path)
    assert child['training']['phase'] == 'B' and child['completed_schedule']
    assert len(child['training_frames']) == 4 and len(child['model_config']['cues']) == 3
    assert child['cue_assignments']['new_attack.png'] == 'replay'
    for index in [0, 1]:
        key = f'predictor.prompts.{index}'
        torch.testing.assert_close(parent['model'][key], child['model'][key], atol=0, rtol=0)
    eval_args = cue_jepa_eval.parser().parse_args([
        '--data-root', str(root), '--split-dir', str(splits), '--checkpoint', str(child_path),
        '--output-dir', str(tmp_path / 'phase_b_results'), '--device', 'cpu'])
    cue_jepa_eval.evaluate(eval_args)
    assert (eval_args.output_dir / 'test_metrics.json').is_file()
    args.output_dir = tmp_path / 'invalid'
    args.replay_manifest = None
    with pytest.raises(ValueError, match='requires replay'):
        cue_jepa_train.train(args)
