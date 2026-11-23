"""Calibrate dev JEPA on held-out live only; test once with the frozen threshold."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from frame_manifest import DEFAULT_DATA_ROOT, DEFAULT_SPLIT_DIR, REPO_ROOT, assert_disjoint, read_manifest, require_both_classes
from jepa_data import DinoFrameDataset, preprocessing_config
from jepa_model import DEFAULT_DINO_DIR, DINO_WEIGHTS, FrozenDinoJEPA, load_backbone, topk_energy
from jepa_utils import file_digest, load_torch, require_live, write_json
from slip_metrics import compute_metrics
from slip_runtime import make_loader, seed_everything


def live_quantile_threshold(labels, scores, alpha=0.01):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape or not len(scores):
        raise ValueError('Calibration requires equal nonempty one-dimensional labels/scores')
    if np.any(labels != 0):
        raise ValueError('Calibration must contain live samples only')
    if not 0 < alpha < 1 or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError('Invalid alpha or calibration scores')
    cutoff = float(np.quantile(scores, 1 - alpha, method='higher'))
    # Existing metrics predict spoof at >= threshold; implement scores > cutoff, including ties.
    threshold = float(np.nextafter(cutoff, np.inf))
    if not np.isfinite(threshold):
        raise ValueError('Calibration score too large to form a finite threshold')
    return threshold, cutoff


@torch.no_grad()
def score_frames(model, loader, device, topk_fraction):
    model.eval()
    labels, scores, paths = [], [], []
    for images, batch_labels, batch_paths in loader:
        energy = model.energy_map(images.to(device, non_blocking=True))
        values = topk_energy(energy, topk_fraction)
        labels.extend(batch_labels.tolist())
        scores.extend(values.cpu().tolist())
        paths.extend(batch_paths)
    return np.asarray(labels), np.asarray(scores), paths


def load_model(checkpoint_path, args):
    checkpoint = load_torch(checkpoint_path)
    if checkpoint.get('format') != 'dino-jepa-v1':
        raise ValueError('Expected a dev DINO-JEPA predictor checkpoint')
    if not checkpoint.get('completed_schedule') and not args.allow_partial_checkpoint:
        raise ValueError('Checkpoint is not from a completed fixed schedule; --allow-partial-checkpoint is for debugging only')
    backbone, info = load_backbone(args.backbone_source, args.backbone_weights)
    if info != checkpoint['backbone']:
        raise ValueError('Frozen DINOv3 assets differ from the training checkpoint')
    config = checkpoint['model_config']
    if preprocessing_config(config['image_size'], args.face_boxes) != checkpoint['preprocessing']:
        raise ValueError('Preprocessing or face boxes differ from training')
    model = FrozenDinoJEPA(backbone, **config).to(args.device)
    model.predictor.load_state_dict(checkpoint['predictor'], strict=True)
    return model.eval(), checkpoint


def write_scores(path, labels, scores, paths, threshold):
    temporary = path.with_suffix('.tmp')
    try:
        with temporary.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['path', 'label', 'spoof_score', 'prediction'])
            writer.writerows((path, int(label), float(score), int(score >= threshold))
                             for path, label, score in zip(paths, labels, scores))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def evaluate(args):
    manifests = {'train': args.train_manifest, 'validation_live': args.validation_manifest,
                 'calibration_live': args.calibration_manifest, 'test': args.test_manifest}
    frames = {name: read_manifest(path, args.data_root) for name, path in manifests.items()}
    for name in ['train', 'validation_live', 'calibration_live']:
        require_live(frames[name], name)
    require_both_classes(frames['test'], 'test')
    assert_disjoint(*frames.values())
    digests = {name: file_digest(path) for name, path in manifests.items()}
    calibration_path = args.calibration or args.output_dir / 'calibration.json'
    if args.mode in {'calibrate', 'all'}:
        if calibration_path.exists() or (args.output_dir / 'calibration_scores.csv').exists():
            raise FileExistsError('Calibration already exists; use a new results directory')
        checkpoint_path = args.checkpoint or REPO_ROOT / 'checkpoints' / 'dev' / 'last.pth'
    else:
        selection = json.loads(calibration_path.read_text())
        if selection['manifest_sha256'] != digests:
            raise ValueError('Manifests differ from the saved live calibration')
        checkpoint_path = Path(selection['checkpoint'])
        if args.checkpoint and args.checkpoint.resolve() != checkpoint_path.resolve():
            raise ValueError('--checkpoint differs from the saved live calibration')
        if file_digest(checkpoint_path) != selection['checkpoint_sha256']:
            raise ValueError('Calibrated checkpoint has changed')
    if args.mode in {'test', 'all'} and any((args.output_dir / name).exists() for name in ['test_metrics.json', 'test_predictions.csv']):
        raise FileExistsError('Test results already exist; use a new results directory')
    seed_everything(args.seed)
    model, checkpoint = load_model(checkpoint_path, args)
    for name, digest in checkpoint['manifest_sha256'].items():
        if digests[name] != digest:
            raise ValueError(f'{name} manifest differs from training')
    fraction = checkpoint['scoring']['topk_fraction']
    def loader(manifest):
        dataset = DinoFrameDataset(manifest, args.data_root, checkpoint['model_config']['image_size'], args.face_boxes)
        return make_loader(dataset, args.batch_size, args.workers, args.device, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in {'calibrate', 'all'}:
        labels, scores, paths = score_frames(model, loader(args.calibration_manifest), args.device, fraction)
        threshold, cutoff = live_quantile_threshold(labels, scores, args.alpha)
        selection = {
            'format': 'dino-jepa-calibration-v1', 'checkpoint': str(checkpoint_path.resolve()),
            'checkpoint_sha256': file_digest(checkpoint_path), 'backbone': checkpoint['backbone'],
            'manifest_sha256': digests, 'preprocessing': checkpoint['preprocessing'],
            'scoring': checkpoint['scoring'], 'threshold': threshold, 'live_quantile_cutoff': cutoff,
            'alpha': args.alpha, 'quantile_method': 'higher; spoof if score > cutoff',
            'calibration_samples': len(scores), 'calibration_groups': len({f.group for f in frames['calibration_live']}),
            'empirical_calibration_BPCER': float(np.mean(scores >= threshold)),
            'seed': args.seed, 'completed_schedule': checkpoint['completed_schedule'],
            'checkpoint_selection': checkpoint['training']['selection'],
            'note': 'Empirical frame quantile, not a domain-shift or independent-sample coverage guarantee.',
        }
        calibration_path.parent.mkdir(parents=True, exist_ok=True)
        write_scores(args.output_dir / 'calibration_scores.csv', labels, scores, paths, threshold)
        write_json(calibration_path, selection)
        print(f'Live-only calibration: n={len(scores)} threshold={threshold:.8f} empirical BPCER={selection["empirical_calibration_BPCER"]:.2%}', flush=True)

    if args.mode in {'test', 'all'}:
        if file_digest(checkpoint_path) != selection['checkpoint_sha256']:
            raise ValueError('Calibrated checkpoint has changed')
        if checkpoint['preprocessing'] != selection['preprocessing'] or checkpoint['scoring'] != selection['scoring']:
            raise ValueError('Calibrated preprocessing or score configuration has changed')
        labels, scores, paths = score_frames(model, loader(args.test_manifest), args.device, fraction)
        metrics = compute_metrics(labels, scores, selection['threshold'])
        write_scores(args.output_dir / 'test_predictions.csv', labels, scores, paths, selection['threshold'])
        write_json(args.output_dir / 'test_metrics.json', {
            'checkpoint': selection['checkpoint'], 'checkpoint_sha256': selection['checkpoint_sha256'],
            'test_manifest_sha256': digests['test'], 'calibration_sha256': file_digest(calibration_path),
            'metrics': metrics, 'completed_schedule': selection['completed_schedule'],
        })
        print('Test: ' + ' '.join(f'{key}={metrics[key]:.2%}' for key in ['APCER', 'BPCER', 'ACER', 'AUC']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--train-manifest', type=Path, default=DEFAULT_SPLIT_DIR / 'dev' / 'train.csv')
    parser.add_argument('--validation-manifest', type=Path, default=DEFAULT_SPLIT_DIR / 'dev' / 'validation_live.csv')
    parser.add_argument('--calibration-manifest', type=Path, default=DEFAULT_SPLIT_DIR / 'dev' / 'calibration_live.csv')
    parser.add_argument('--test-manifest', type=Path, default=DEFAULT_SPLIT_DIR / 'dev' / 'test.csv')
    parser.add_argument('--face-boxes', type=Path)
    parser.add_argument('--backbone-source', type=Path, default=DEFAULT_DINO_DIR / 'source')
    parser.add_argument('--backbone-weights', type=Path, default=DEFAULT_DINO_DIR / DINO_WEIGHTS)
    parser.add_argument('--checkpoint', type=Path, help='Defaults to the fixed-schedule checkpoints/dev/last.pth')
    parser.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'results' / 'dev')
    parser.add_argument('--calibration', type=Path, help='Saved calibration.json for separate test mode')
    parser.add_argument('--mode', choices=['calibrate', 'test', 'all'], default='all')
    parser.add_argument('--alpha', type=float, default=0.01, help='Target live rejection fraction; calibration only')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--allow-partial-checkpoint', action='store_true', help='Debug only: permit early/smoke checkpoints')
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
