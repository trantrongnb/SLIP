"""Train supervised cue-JEPA, or adapt with replay while locking old prompts."""

import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from cue_jepa_data import CueFrameDataset, read_cues
from cue_jepa_io import FORMAT, extend_model, historical_frames, load_model, protect_splits, union_records
from cue_jepa_losses import training_loss
from cue_jepa_model import CueJEPA
from frame_manifest import DEFAULT_DATA_ROOT, DEFAULT_SPLIT_DIR, REPO_ROOT, assert_disjoint, read_manifest, require_both_classes
from dino_data import DinoFrameDataset, preprocessing_config
from dino_backbone import DEFAULT_DINO_DIR, TINY_WEIGHTS, load_backbone
from patch_masks import random_block_masks
from experiment_utils import file_digest, require_live, save_torch, write_json
from slip_runtime import make_loader, seed_everything, seed_worker


def step(model, batch, optimizer, device, generator, loss_config, ema=.996, reg_scale=1., reference=None,
         update_teacher=True):
    views, labels, _, cue_ids = batch
    views, cue_ids = views.to(device), cue_ids.to(device)
    if not torch.equal(labels.to(device), (cue_ids > 0).long()):
        raise ValueError('Cue and binary label disagree')
    mask = random_block_masks(1, model.grid_size, model.config['mask_blocks'], generator).to(device).expand(len(views), -1)
    optimizer.zero_grad(set_to_none=True)
    loss, terms = training_loss(model, views, mask, cue_ids, loss_config, reg_scale, reference)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite cue-JEPA loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
    optimizer.step()
    if update_teacher:
        model.update_teacher(ema)
    return {'loss': loss.item(), 'grad_norm': float(norm), **{k: v.detach().item() for k, v in terms.items()}}


@torch.no_grad()
def monitor(model, loader, device):
    total, count = 0., 0
    for images, labels, _ in loader:
        if labels.any():
            raise ValueError('Monitoring requires live only')
        errors = model.error_maps(images.to(device))[:, 0]
        total += errors.sum().item()
        count += errors.numel()
    if not count or not math.isfinite(total):
        raise ValueError('Invalid live monitoring loss')
    return total / count


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument('--split-dir', type=Path, default=DEFAULT_SPLIT_DIR / 'cue')
    p.add_argument('--train-manifest', type=Path)
    p.add_argument('--cues', type=Path)
    p.add_argument('--calibration-manifest', type=Path, help='Optional held-out live calibration for a new domain')
    p.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'checkpoints' / 'dev_cue_jepa')
    p.add_argument('--init-checkpoint', type=Path, help='Phase B: initialize from a completed cue-JEPA run')
    p.add_argument('--adaptation', choices=['prompt-only', 'replay'], default='replay')
    p.add_argument('--replay-manifest', type=Path, help='Phase B replay: subset of historical training, covering every old cue')
    p.add_argument('--backbone-source', type=Path, default=DEFAULT_DINO_DIR / 'source')
    p.add_argument('--backbone-weights', type=Path, default=DEFAULT_DINO_DIR / TINY_WEIGHTS)
    p.add_argument('--backbone-mode', choices=['frozen', 'last2'], default='frozen', help='Phase A only; Phase B inherits parent')
    p.add_argument('--image-size', type=int, default=224)
    p.add_argument('--adapter-dim', type=int, default=64)
    p.add_argument('--prompt-tokens', type=int, default=4)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--backbone-learning-rate', type=float, default=1e-6)
    p.add_argument('--ema', type=float, default=.996)
    p.add_argument('--temperature', type=float, default=.1, help='Phase A only; Phase B inherits parent')
    p.add_argument('--topk-fraction', type=float, default=.1)
    p.add_argument('--margin', type=float, default=.1)
    p.add_argument('--cue-margin-weight', type=float, default=.25)
    p.add_argument('--separation-weight', type=float, default=1.)
    p.add_argument('--invariance-weight', type=float, default=1.)
    p.add_argument('--variance-weight', type=float, default=1.)
    p.add_argument('--covariance-weight', type=float, default=.01)
    p.add_argument('--variance-target', type=float, default=.1)
    p.add_argument('--distillation-weight', type=float, default=1.)
    p.add_argument('--warmup-epochs', type=int, default=5)
    p.add_argument('--max-steps', type=int, default=0, help='Smoke/debug only: checkpoints marked incomplete')
    p.add_argument('--save-every-steps', type=int, default=200, help='Overwrite last.pth only; 0 disables intra-epoch saves')
    return p


def train(args):
    if args.batch_size < 2 or args.workers < 0 or args.epochs < 1 or min(args.max_steps, args.warmup_epochs, args.save_every_steps) < 0:
        raise ValueError('Invalid batch size, epochs, workers or step limits')
    positive = ['learning_rate', 'backbone_learning_rate', 'temperature', 'margin', 'variance_target']
    nonnegative = ['cue_margin_weight', 'separation_weight', 'invariance_weight', 'variance_weight', 'covariance_weight', 'distillation_weight']
    if any(not math.isfinite(getattr(args, k)) or getattr(args, k) <= 0 for k in positive):
        raise ValueError('Learning rates, temperature, margin and variance target must be positive finite')
    if any(not math.isfinite(getattr(args, k)) or getattr(args, k) < 0 for k in nonnegative):
        raise ValueError('Loss weights must be nonnegative finite')
    if not 0 <= args.ema < 1 or not 0 < args.topk_fraction <= 1:
        raise ValueError('Invalid EMA or top-k fraction')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'Use a new output directory: {args.output_dir}')
    if args.replay_manifest and not args.init_checkpoint:
        raise ValueError('Replay requires --init-checkpoint')
    if args.init_checkpoint and args.adaptation == 'replay' and (not args.replay_manifest or args.distillation_weight <= 0):
        raise ValueError('Shared incremental adaptation requires replay and positive distillation weight')
    if args.init_checkpoint and args.adaptation == 'prompt-only' and args.replay_manifest:
        raise ValueError('Use replay adaptation when supplying a replay manifest')
    seed_everything(args.seed)
    cues_path = args.cues or args.split_dir / 'cues.json'
    cues = read_cues(cues_path)
    train_path = args.train_manifest or args.split_dir / 'train.csv'
    protocol = {name: args.split_dir / f'{name}.csv' for name in ['validation_live', 'calibration_live', 'test', 'reserved']}
    if args.calibration_manifest:
        protocol['calibration_live'] = args.calibration_manifest
    held = {k: read_manifest(v, args.data_root) for k, v in protocol.items()}
    for name in ['validation_live', 'calibration_live']:
        require_live(held[name], name)
    require_both_classes(held['test'], 'test')
    assert_disjoint(held['validation_live'], held['calibration_live'], held['test'])
    previous, reference = None, None
    print('Loading DINOv3 Tiny and cue model...', flush=True)
    if args.init_checkpoint:
        reference, previous = load_model(args.init_checkpoint, args.backbone_source, args.backbone_weights)
        if previous['protocol_sha256']['test'] != file_digest(protocol['test']):
            raise ValueError('Fixed test manifest must not change between domains')
        model = extend_model(reference, cues, args.adaptation).to(args.device)
        reference = reference.requires_grad_(False).eval().to(args.device) if args.adaptation == 'replay' else None
        backbone_info = previous['backbone']
    else:
        backbone, backbone_info = load_backbone(args.backbone_source, args.backbone_weights, 'dinov3_vitt16')
        model = CueJEPA(backbone, cues, image_size=args.image_size, adapter_dim=args.adapter_dim,
                        prompt_tokens=args.prompt_tokens, backbone_mode=args.backbone_mode, temperature=args.temperature).to(args.device)
    image_size = model.config['image_size']
    training = CueFrameDataset(train_path, args.data_root, cues, image_size)
    datasets = [training]
    if args.replay_manifest:
        replay = CueFrameDataset(args.replay_manifest, args.data_root, cues, image_size)
        known = set(historical_frames(previous, 'training_frames'))
        if not set(replay.frames).issubset(known):
            raise ValueError('Replay must be a subset of historical training frames with identical groups/labels')
        if set(replay.cue_indices) != set(range(len(previous['model_config']['cues']))):
            raise ValueError('Replay must cover every old cue, without new cue labels')
        assert_disjoint(training.frames, replay.frames)
        datasets.append(replay)
    indices = [index for dataset in datasets for index in dataset.cue_indices]
    cue_assignments = dict(previous.get('cue_assignments', {})) if previous else {}
    for dataset in datasets:
        for frame, index in zip(dataset.frames, dataset.cue_indices):
            cue_id = cues[index]['id']
            if frame.path in cue_assignments and cue_assignments[frame.path] != cue_id:
                raise ValueError(f'Historical cue label changed: {frame.path}')
            cue_assignments[frame.path] = cue_id
    if len(indices) < args.batch_size:
        raise ValueError('Training data must fill at least one batch')
    old_count = len(previous['model_config']['cues']) if previous else 0
    required = set(range(old_count, len(cues))) if previous and args.adaptation == 'prompt-only' else set(range(len(cues)))
    if not required.issubset(set(indices)):
        raise ValueError('Every trainable cue requires labeled examples; no text-only zero-shot cue creation')
    lineage = protect_splits(union_records(*(d.frames for d in datasets)), union_records(*held.values()), previous)
    # Balance live vs attack, then attack subtypes equally. This oversamples rare attacks.
    counts = {index: indices.count(index) for index in set(indices)}
    attack_count = len(set(indices) - {0})
    weights = [(1. if index == 0 else 1. / max(1, attack_count)) / counts[index] for index in indices]
    generator = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(weights, len(indices), replacement=True, generator=generator)
    loader = DataLoader(ConcatDataset(datasets), batch_size=args.batch_size, sampler=sampler, drop_last=True,
                        num_workers=args.workers, worker_init_fn=seed_worker,
                        generator=torch.Generator().manual_seed(args.seed), pin_memory=args.device.startswith('cuda'),
                        multiprocessing_context='spawn' if args.workers else None)
    validation = DinoFrameDataset(protocol['validation_live'], args.data_root, image_size)
    validation_loader = make_loader(validation, args.batch_size, args.workers, args.device, args.seed)
    backbone_parameters, other_parameters = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone_parameters if name.startswith('backbone.') else other_parameters).append(parameter)
    groups = [{'params': other_parameters, 'lr': args.learning_rate}]
    if backbone_parameters:
        groups.append({'params': backbone_parameters, 'lr': args.backbone_learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    loss_config = {k: getattr(args, k) for k in nonnegative + ['variance_target', 'margin', 'topk_fraction']}
    inputs = {'train': train_path, 'cues': cues_path, **protocol}
    if args.replay_manifest:
        inputs['replay'] = args.replay_manifest
    provenance = {k: {'path': str(v.resolve()), 'sha256': file_digest(v)} for k, v in inputs.items()}
    train_config = {
        'protocol': 'supervised live + spoof; held-out live-only calibration',
        'phase': 'B' if previous else 'A', 'adaptation': args.adaptation if previous else None,
        'parent_checkpoint_sha256': file_digest(args.init_checkpoint) if previous else None,
        'planned_epochs': args.epochs, 'seed': args.seed, 'batch_size': args.batch_size,
        'learning_rate': args.learning_rate, 'backbone_learning_rate': args.backbone_learning_rate,
        'ema': args.ema, 'warmup_epochs': args.warmup_epochs, 'loss': loss_config,
        'cue_counts': {cues[i]['id']: n for i, n in counts.items()},
        'domains': sorted({domain for dataset in datasets for domain in dataset.domains}),
        'sampler': 'replacement; equal live/attack mass when both exist; equal mass per observed attack subtype',
        'prompt_semantics': 'learned categorical cue embeddings; descriptions are metadata; no text encoder',
        'selection': 'last.pth after fixed schedule; best.pth by live reconstruction is diagnostic only',
        'teacher_updates': not (previous and args.adaptation == 'prompt-only'),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'run.json', dict(training=train_config, model=model.config, inputs=provenance,
               backbone=backbone_info, trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    global_step, best, history = 0, math.inf, []

    def payload(epoch, completed, live_loss=None):
        return dict(format=FORMAT, model=model.state_dict(), model_config=model.config,
                    backbone=backbone_info, training=train_config, epoch=epoch, step=global_step,
                    completed_schedule=completed, live_validation_loss=live_loss,
                    protocol_sha256={k: provenance[k]['sha256'] for k in protocol},
                    inputs=provenance, cue_assignments=cue_assignments, **lineage,
                    preprocessing=preprocessing_config(image_size, None),
                    scoring={'topk_fraction': args.topk_fraction, 'temperature': model.config['temperature'],
                             'error': 'squared L2 sum of unit-normalized patch features',
                             'energy': 'live minus normalized softmin attack; signed', 'masking': 'tiled hidden patches'})

    print(f'Phase {train_config["phase"]}: {len(indices)} frames, {len(cues)} cues, '
          f'backbone={model.config["backbone_mode"]}, device={args.device}', flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals, batches = {}, 0
        for batch in loader:
            scale = min(1., (global_step + 1) / max(1, args.warmup_epochs * len(loader))) if args.warmup_epochs else 1.
            stats = step(model, batch, optimizer, args.device, generator, loss_config, args.ema, scale,
                         reference, train_config['teacher_updates'])
            global_step += 1
            batches += 1
            for name, value in stats.items():
                totals[name] = totals.get(name, 0.) + value
            if batches == 1 or global_step % 20 == 0:
                print(f'Epoch {epoch}/{args.epochs} step {global_step} ' + ' '.join(f'{k}={v:.5f}' for k, v in stats.items()), flush=True)
            if args.save_every_steps and global_step % args.save_every_steps == 0:
                save_torch(args.output_dir / 'last.pth', payload(epoch, False))
            if args.max_steps and global_step >= args.max_steps:
                break
        save_torch(args.output_dir / 'last.pth', payload(epoch, False))
        live_loss = monitor(model, validation_loader, args.device)
        state = payload(epoch, epoch == args.epochs and not args.max_steps, live_loss)
        save_torch(args.output_dir / 'last.pth', state)
        if live_loss < best:
            best = live_loss
            save_torch(args.output_dir / 'best.pth', state)
        history.append(dict(epoch=epoch, step=global_step, live_validation_loss=live_loss,
                            **{k: v / batches for k, v in totals.items()}))
        write_json(args.output_dir / 'history.json', history)
        print(f'Epoch {epoch}: live reconstruction={live_loss:.6f}; saved last.pth and rolling best.pth', flush=True)
        if args.max_steps and global_step >= args.max_steps:
            break
    return args.output_dir / 'last.pth'


if __name__ == '__main__':
    train(parser().parse_args())
