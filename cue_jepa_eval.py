"""Live-only signed-energy calibration and fixed-threshold evaluation for cue-JEPA."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from cue_jepa_io import historical_frames, load_model
from cue_jepa_model import signed_topk
from frame_manifest import DEFAULT_DATA_ROOT, DEFAULT_SPLIT_DIR, REPO_ROOT, assert_disjoint, read_manifest, require_both_classes
from dino_data import DinoFrameDataset, preprocessing_config
from dino_backbone import DEFAULT_DINO_DIR, TINY_WEIGHTS
from experiment_utils import file_digest, require_live, write_json
from slip_metrics import compute_metrics
from slip_runtime import make_loader, seed_everything


def write_scores(path, labels, scores, paths, threshold):
    temporary = path.with_suffix('.tmp')
    try:
        with temporary.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['path', 'label', 'spoof_score', 'prediction'])
            writer.writerows((frame, int(label), float(score), int(score >= threshold))
                             for frame, label, score in zip(paths, labels, scores))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def live_threshold(labels, scores, alpha):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape or not len(scores) or np.any(labels != 0):
        raise ValueError('Calibration requires equal-length nonempty live-only labels and scores')
    if not 0 < alpha < 1 or not np.isfinite(scores).all():
        raise ValueError('Invalid alpha or signed scores')
    cutoff = float(np.quantile(scores, 1 - alpha, method='higher'))
    threshold = float(np.nextafter(cutoff, np.inf))
    if not np.isfinite(threshold):
        raise ValueError('Invalid threshold')
    return threshold, cutoff


@torch.no_grad()
def score_frames(model, loader, device, fraction):
    labels, scores, paths = [], [], []
    model.eval()
    for images, batch_labels, batch_paths in loader:
        values = signed_topk(model.energy_map(images.to(device)), fraction)
        labels.extend(batch_labels.tolist())
        scores.extend(values.cpu().tolist())
        paths.extend(batch_paths)
    return np.asarray(labels), np.asarray(scores), paths


def evaluate(args):
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError('Invalid batch size or workers')
    manifests = {name: args.split_dir / f'{name}.csv' for name in ['validation_live', 'calibration_live', 'test', 'reserved']}
    if args.calibration_manifest:
        manifests['calibration_live'] = args.calibration_manifest
    frames = {k: read_manifest(path, args.data_root) for k, path in manifests.items()}
    for name in ['validation_live', 'calibration_live']:
        require_live(frames[name], name)
    require_both_classes(frames['test'], 'test')
    assert_disjoint(frames['validation_live'], frames['calibration_live'], frames['test'])
    digests = {k: file_digest(path) for k, path in manifests.items()}
    calibration_path = args.calibration or args.output_dir / 'calibration.json'
    if args.mode == 'test':
        selection = json.loads(calibration_path.read_text())
        if selection.get('format') != 'cue-jepa-calibration-v1' or selection['protocol_sha256'] != digests:
            raise ValueError('Calibration format or manifests differ')
        checkpoint_path = Path(selection['checkpoint'])
        if args.checkpoint and args.checkpoint.resolve() != checkpoint_path.resolve():
            raise ValueError('Checkpoint differs from saved calibration')
        if file_digest(checkpoint_path) != selection['checkpoint_sha256']:
            raise ValueError('Calibrated checkpoint changed: recalibrate after adaptation or adding cues')
    else:
        if calibration_path.exists() or (args.output_dir / 'calibration_scores.csv').exists():
            raise FileExistsError('Calibration already exists; use a new output directory')
        checkpoint_path = args.checkpoint or REPO_ROOT / 'checkpoints' / 'dev_cue_jepa' / 'last.pth'
    if args.mode != 'calibrate' and any((args.output_dir / name).exists() for name in ['test_metrics.json', 'test_predictions.csv']):
        raise FileExistsError('Test results already exist; use a new output directory')
    seed_everything(args.seed)
    model, checkpoint = load_model(checkpoint_path, args.backbone_source, args.backbone_weights,
                                    args.device, args.allow_partial_checkpoint)
    if checkpoint['protocol_sha256'] != digests:
        raise ValueError('Protocol manifests differ from training')
    for value in checkpoint['inputs'].values():
        if file_digest(value['path']) != value['sha256']:
            raise ValueError(f'Training input changed: {value["path"]}')
    for name in ['validation_live', 'calibration_live', 'test', 'reserved']:
        assert_disjoint(historical_frames(checkpoint, 'training_frames'), frames[name])
    if preprocessing_config(model.config['image_size'], None) != checkpoint['preprocessing']:
        raise ValueError('Preprocessing differs from training')
    if checkpoint['scoring']['temperature'] != model.config['temperature']:
        raise ValueError('Model and scoring temperatures differ')
    fraction = checkpoint['scoring']['topk_fraction']
    def loader(name):
        dataset = DinoFrameDataset(manifests[name], args.data_root, model.config['image_size'])
        return make_loader(dataset, args.batch_size, args.workers, args.device, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode != 'test':
        labels, scores, paths = score_frames(model, loader('calibration_live'), args.device, fraction)
        threshold, cutoff = live_threshold(labels, scores, args.alpha)
        selection = dict(
            format='cue-jepa-calibration-v1', checkpoint=str(checkpoint_path.resolve()),
            checkpoint_sha256=file_digest(checkpoint_path), protocol_sha256=digests,
            scoring=checkpoint['scoring'], preprocessing=checkpoint['preprocessing'],
            cues=model.cues, threshold=threshold, live_quantile_cutoff=cutoff, alpha=args.alpha,
            quantile_method='higher; spoof if score > cutoff (>= nextafter cutoff)',
            calibration_samples=len(scores), empirical_calibration_BPCER=float(np.mean(scores >= threshold)),
            completed_schedule=checkpoint['completed_schedule'],
            note='Empirical frame quantile; no guarantee under domain shift. Recalibrate after each adaptation/cue addition.')
        calibration_path.parent.mkdir(parents=True, exist_ok=True)
        write_scores(args.output_dir / 'calibration_scores.csv', labels, scores, paths, threshold)
        write_json(calibration_path, selection)
        print(f'Live-only calibration: n={len(scores)} threshold={threshold:.8f} '
              f'empirical BPCER={selection["empirical_calibration_BPCER"]:.2%}', flush=True)
    if args.mode != 'calibrate':
        if (selection['checkpoint_sha256'] != file_digest(checkpoint_path) or
                selection['scoring'] != checkpoint['scoring'] or selection['preprocessing'] != checkpoint['preprocessing']
                or selection['cues'] != model.cues):
            raise ValueError('Calibrated model, cues or scoring changed')
        labels, scores, paths = score_frames(model, loader('test'), args.device, fraction)
        metrics = compute_metrics(labels, scores, selection['threshold'])
        write_scores(args.output_dir / 'test_predictions.csv', labels, scores, paths, selection['threshold'])
        write_json(args.output_dir / 'test_metrics.json', dict(metrics=metrics,
                   checkpoint_sha256=selection['checkpoint_sha256'], calibration_sha256=file_digest(calibration_path),
                   test_manifest_sha256=digests['test'], completed_schedule=checkpoint['completed_schedule'],
                   training_protocol=checkpoint['training']['protocol']))
        print('Test: ' + ' '.join(f'{key}={metrics[key]:.2%}' for key in ['APCER', 'BPCER', 'ACER', 'AUC']), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument('--split-dir', type=Path, default=DEFAULT_SPLIT_DIR / 'cue')
    p.add_argument('--calibration-manifest', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'results' / 'dev_cue_jepa')
    p.add_argument('--mode', choices=['calibrate', 'test', 'all'], default='all')
    p.add_argument('--calibration', type=Path)
    p.add_argument('--alpha', type=float, default=.01)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--backbone-source', type=Path, default=DEFAULT_DINO_DIR / 'source')
    p.add_argument('--backbone-weights', type=Path, default=DEFAULT_DINO_DIR / TINY_WEIGHTS)
    p.add_argument('--allow-partial-checkpoint', action='store_true', help='Smoke/debug only; never report as a completed experiment')
    return p


if __name__ == '__main__':
    evaluate(parser().parse_args())
