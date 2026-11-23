"""Dev: train a frozen DINOv3 masked predictor on live frames only."""

import argparse
from pathlib import Path

import numpy as np
import torch

from frame_manifest import DEFAULT_DATA_ROOT, DEFAULT_SPLIT_DIR, REPO_ROOT, assert_disjoint
from jepa_data import DinoFrameDataset, preprocessing_config
from jepa_model import DEFAULT_DINO_DIR, DINO_WEIGHTS, FrozenDinoJEPA, load_backbone, random_block_masks, tiled_masks
from jepa_utils import file_digest, require_live, save_torch, write_json
from slip_runtime import make_loader, seed_everything


@torch.no_grad()
def live_validation_loss(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    # Exact same masks for every image, epoch, and batch size.
    for images, labels, _paths in loader:
        if labels.any():
            raise ValueError('Monitoring loader must contain live frames only')
        images = images.to(device, non_blocking=True)
        target = model.encode(images)
        for patch_mask in tiled_masks(model.grid_size, model.mask_blocks):
            mask = patch_mask.to(device).unsqueeze(0).expand(len(images), -1)
            prediction = model.predictor(model.encode(images, mask), mask)
            residual = (prediction.float() - target).square().mean(-1)
            total += residual[mask].sum().item()
            count += mask.sum().item()
    result = total / count
    if not np.isfinite(result):
        raise FloatingPointError('Non-finite live validation loss')
    return result


def train_step(model, batch, optimizer, device, generator, max_grad_norm=1.0):
    images, labels, _paths = batch
    if labels.any():
        raise ValueError('Training batches must contain live frames only')
    images = images.to(device, non_blocking=True)
    if not torch.isfinite(images).all():
        raise FloatingPointError('Non-finite input images')
    mask = random_block_masks(len(images), model.grid_size, model.mask_blocks, generator).to(device)
    optimizer.zero_grad(set_to_none=True)
    loss = model.prediction_loss(images, mask)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite prediction loss')
    loss.backward()
    try:
        norm = torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), max_grad_norm, error_if_nonfinite=True)
    except RuntimeError as error:
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError('Non-finite predictor gradient') from error
    optimizer.step()
    return loss.item(), float(norm)


def checkpoint_payload(model, args, backbone_info, epoch, step, completed, live_loss=None):
    # Frozen pretrained weights stay outside checkpoints; only the small predictor is saved.
    return {
        'format': 'dino-jepa-v1', 'predictor': model.predictor.state_dict(),
        'model_config': model.config, 'backbone': backbone_info,
        'epoch': epoch, 'step': step, 'completed_schedule': completed,
        'live_validation_loss': live_loss,
        'training': {'planned_epochs': args.epochs, 'seed': args.seed,
                     'selection': 'last checkpoint after fixed schedule; best.pth is live-loss diagnostic only'},
        'scoring': {'topk_fraction': args.topk_fraction, 'masking': 'deterministic tiled blocks'},
        'preprocessing': preprocessing_config(args.image_size, args.face_boxes),
        'manifest_sha256': {name: file_digest(path) for name, path in
                            [('train', args.train_manifest), ('validation_live', args.validation_manifest)]},
    }


def train(args):
    if args.epochs < 1 or args.max_steps < 0 or args.save_every_steps < 0:
        raise ValueError('epochs must be positive; step limits must be nonnegative')
    if args.learning_rate <= 0 or args.max_grad_norm <= 0 or not 0 < args.topk_fraction <= 1:
        raise ValueError('Invalid learning rate, max gradient norm, or top-k fraction')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {args.output_dir}; choose a new run directory')
    seed_everything(args.seed)
    training = DinoFrameDataset(args.train_manifest, args.data_root, args.image_size, args.face_boxes)
    validation = DinoFrameDataset(args.validation_manifest, args.data_root, args.image_size, args.face_boxes)
    require_live(training.frames, 'training')
    require_live(validation.frames, 'validation_live')
    assert_disjoint(training.frames, validation.frames)
    backbone, backbone_info = load_backbone(args.backbone_source, args.backbone_weights)
    model = FrozenDinoJEPA(backbone, args.image_size, args.predictor_width, args.predictor_depth,
                          args.predictor_heads, args.mask_blocks).to(args.device)
    loader = make_loader(training, args.batch_size, args.workers, args.device, args.seed, shuffle=True)
    validation_loader = make_loader(validation, args.batch_size, args.workers, args.device, args.seed)
    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=args.learning_rate, weight_decay=0.01)
    generator = torch.Generator().manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'run.json', {
        'args': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'backbone': backbone_info, 'train_frames': len(training), 'validation_live_frames': len(validation),
        'preprocessing': preprocessing_config(args.image_size, args.face_boxes),
        'checkpoint_policy': 'rolling last.pth; best.pth by live loss for diagnostics; no spoof model selection',
    })
    global_step, best_loss, history = 0, float('inf'), []
    print(f'Dev training: {len(training)} live frames, frozen DINOv3, FP32, device={args.device}', flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, batches = 0.0, 0
        for batch in loader:
            try:
                loss, grad_norm = train_step(model, batch, optimizer, args.device, generator, args.max_grad_norm)
            except FloatingPointError as error:
                write_json(args.output_dir / 'failure.json', {
                    'failed_step': global_step + 1, 'last_completed_step': global_step,
                    'frames': list(batch[2]), 'error': str(error),
                    'last_checkpoint': str(args.output_dir / 'last.pth') if (args.output_dir / 'last.pth').exists() else None,
                })
                raise
            global_step += 1
            total += loss
            batches += 1
            if batches == 1 or global_step % 20 == 0:
                print(f'Epoch {epoch}/{args.epochs} step {global_step} prediction_loss={loss:.6f} grad_norm={grad_norm:.4f}', flush=True)
            if args.save_every_steps and global_step % args.save_every_steps == 0:
                save_torch(args.output_dir / 'last.pth', checkpoint_payload(model, args, backbone_info, epoch, global_step, False))
            if args.max_steps and global_step >= args.max_steps:
                break
        # Always preserve completed updates even if subsequent monitoring fails.
        payload = checkpoint_payload(model, args, backbone_info, epoch, global_step, False)
        save_torch(args.output_dir / 'last.pth', payload)
        live_loss = live_validation_loss(model, validation_loader, args.device)
        completed = epoch == args.epochs and not args.max_steps
        payload['completed_schedule'] = completed
        payload['live_validation_loss'] = live_loss
        save_torch(args.output_dir / 'last.pth', payload)
        improved = live_loss < best_loss
        if improved:
            save_torch(args.output_dir / 'best.pth', payload)
            best_loss = live_loss
        history.append({'epoch': epoch, 'step': global_step, 'train_loss': total / batches,
                        'live_validation_loss': live_loss, 'updated_best_live': improved})
        write_json(args.output_dir / 'history.json', history)
        print(f'Epoch {epoch}: train={total / batches:.6f} live_validation={live_loss:.6f}; best_live_updated={improved}', flush=True)
        if args.max_steps and global_step >= args.max_steps:
            break
    print(f'Saved {args.output_dir / "last.pth"}; completed_schedule={payload["completed_schedule"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--train-manifest', type=Path, default=DEFAULT_SPLIT_DIR / 'dev' / 'train.csv')
    parser.add_argument('--validation-manifest', type=Path, default=DEFAULT_SPLIT_DIR / 'dev' / 'validation_live.csv')
    parser.add_argument('--face-boxes', type=Path, help='Optional normalized face-box CSV covering all train/monitor/calibration/test frames')
    parser.add_argument('--backbone-source', type=Path, default=DEFAULT_DINO_DIR / 'source')
    parser.add_argument('--backbone-weights', type=Path, default=DEFAULT_DINO_DIR / DINO_WEIGHTS)
    parser.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'checkpoints' / 'dev')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--predictor-width', type=int, default=192)
    parser.add_argument('--predictor-depth', type=int, default=2)
    parser.add_argument('--predictor-heads', type=int, default=6)
    parser.add_argument('--mask-blocks', type=int, default=2)
    parser.add_argument('--topk-fraction', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-grad-norm', type=float, default=1.0)
    parser.add_argument('--save-every-steps', type=int, default=100)
    parser.add_argument('--max-steps', type=int, default=0, help='Debug only; resulting checkpoint is marked partial')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
