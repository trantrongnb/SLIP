"""Reuse base train/test; divide held-out validation live groups into monitor/calibration."""

import argparse
import random
from pathlib import Path

from frame_manifest import DEFAULT_DATA_ROOT, DEFAULT_SPLIT_DIR, assert_disjoint, read_manifest
from jepa_utils import file_digest, require_live
from prepare_data import write_splits


def make_dev_splits(source_dir, data_root, calibration_fraction=0.5, seed=42):
    if not 0 < calibration_fraction < 1:
        raise ValueError('calibration_fraction must be between 0 and 1')
    train, validation, test = [read_manifest(source_dir / f'{name}.csv', data_root)
                               for name in ['train', 'validation', 'test']]
    require_live(train, 'train')
    assert_disjoint(train, validation, test)
    live = [frame for frame in validation if frame.label == 0]
    groups = sorted({frame.group for frame in live})
    if len(groups) < 2:
        raise ValueError('Need at least two held-out live groups for monitor and calibration')
    random.Random(seed).shuffle(groups)
    count = max(1, min(len(groups) - 1, round(len(groups) * calibration_fraction)))
    calibration_groups = set(groups[:count])
    splits = {
        'train': train,
        'validation_live': [frame for frame in live if frame.group not in calibration_groups],
        'calibration_live': [frame for frame in live if frame.group in calibration_groups],
        'test': test,
    }
    assert_disjoint(*splits.values())
    metadata = {
        'seed': seed, 'calibration_group_fraction': calibration_fraction,
        'test_source': 'unchanged base test.csv (original val/)',
        'source_manifest_sha256': {name: file_digest(source_dir / f'{name}.csv')
                                   for name in ['train', 'validation', 'test']},
        'ignored_validation_spoof_frames': sum(frame.label == 1 for frame in validation),
        'group_disjoint_verified': True, 'subject_disjoint_verified': False,
        'note': 'Filename-derived groups do not prove person-disjointness or absence of duplicates.',
        'counts': {name: {'frames': len(frames), 'groups': len({f.group for f in frames}),
                          'live': sum(f.label == 0 for f in frames),
                          'spoof': sum(f.label == 1 for f in frames)} for name, frames in splits.items()},
    }
    return splits, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--source-splits', type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_SPLIT_DIR / 'dev')
    parser.add_argument('--calibration-fraction', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    splits, metadata = make_dev_splits(args.source_splits, args.data_root, args.calibration_fraction, args.seed)
    write_splits(splits, args.output_dir, metadata, args.overwrite)
    for name, count in metadata['counts'].items():
        print(f'{name}: {count}', flush=True)


if __name__ == '__main__':
    main()
