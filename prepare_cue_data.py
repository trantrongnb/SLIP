"""Add supervised training spoofs, preserving every existing held-out split."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import shutil

from frame_manifest import DEFAULT_DATA_ROOT, DEFAULT_SPLIT_DIR, REPO_ROOT, assert_disjoint, read_manifest
from experiment_utils import file_digest, write_json
from prepare_data import scan_frames


DEFAULT_CUES = [
    {'id': 'live', 'label': 0, 'description': 'a real person on camera'},
    {'id': 'print', 'label': 1, 'description': 'a paper print held up'},
    {'id': 'replay', 'label': 1, 'description': 'a video replayed on a screen'},
    {'id': 'attack_unspecified', 'label': 1, 'description': 'an attack with unspecified presentation medium'},
]


def source_index(source_dir):
    """Auxiliary SSAN lists use inverse labels; basename matches are weak metadata."""
    found, digests = defaultdict(set), {}
    for name in ['photo', 'replay_clear', 'replay_notclear']:
        path = source_dir / name / 'list.csv'
        if not path.is_file():
            continue
        digests[name] = file_digest(path)
        with path.open(newline='', encoding='utf-8-sig') as stream:
            for row in csv.reader(stream):
                if len(row) < 2 or row[1].strip() not in {'0', '1'}:
                    continue
                label = 1 - int(row[1].strip())
                cue = 'live' if label == 0 else 'print' if name == 'photo' else 'replay'
                found[Path(row[0].replace('\\', '/')).name].add((label, cue))
    return found, digests


def prepare(args):
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'Use an empty output directory: {args.output_dir}')
    base_train = read_manifest(args.base_splits / 'train.csv', args.data_root)
    reserved = read_manifest(args.base_splits / 'validation.csv', args.data_root)
    held = {name: read_manifest(args.holdout_splits / f'{name}.csv', args.data_root)
            for name in ['validation_live', 'calibration_live', 'test']}
    assert_disjoint(base_train, reserved, held['test'])
    assert_disjoint(*held.values())
    if {f.path for f in reserved if f.label == 0} != {f.path for name in ['validation_live', 'calibration_live'] for f in held[name]}:
        raise ValueError('Dev live holdouts do not partition base live validation')
    raw = scan_frames(args.data_root, 'train')
    blocked_paths = {f.path for f in reserved + held['test']}
    blocked_groups = {f.group for f in reserved + held['test']}
    spoofs = [f for f in raw if f.label == 1 and f.path not in blocked_paths and f.group not in blocked_groups]
    training = base_train + spoofs
    assert_disjoint(training, reserved, held['test'])
    lookup, hashes = source_index(args.attack_sources)
    basename_counts = Counter(Path(f.path).name for f in raw)
    rows, conflicts = [], []
    for frame in training:
        cue, origin = ('live', 'binary label') if frame.label == 0 else ('attack_unspecified', 'binary label only')
        entries = lookup.get(Path(frame.path).name, set())
        if frame.label == 1 and entries:
            if len(entries) == 1 and basename_counts[Path(frame.path).name] == 1 and next(iter(entries))[0] == 1:
                cue, origin = next(iter(entries))[1], 'auxiliary basename match; not manually verified'
            else:
                conflicts.append(frame.path)
        rows.append((frame.path, frame.label, frame.group, cue, args.domain, origin))
    used = {row[3] for row in rows}
    cues = [cue for cue in DEFAULT_CUES if cue['id'] in used]
    if len(cues) < 2:
        raise ValueError('No attack training data')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'train.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['path', 'label', 'group', 'cue_id', 'domain', 'cue_source'])
        writer.writerows(rows)
    for name in held:
        shutil.copyfile(args.holdout_splits / f'{name}.csv', args.output_dir / f'{name}.csv')
    shutil.copyfile(args.base_splits / 'validation.csv', args.output_dir / 'reserved.csv')
    write_json(args.output_dir / 'cues.json', cues)
    metadata = {
        'training_protocol': 'supervised live + spoof; live-only calibration',
        'counts': dict(Counter(row[3] for row in rows)), 'domain': args.domain,
        'auxiliary_source_sha256': hashes, 'ambiguous_matches_kept_unspecified': conflicts,
        'source_manifests_sha256': {str(path): file_digest(path) for path in
            [args.base_splits / 'train.csv', args.base_splits / 'validation.csv'] +
            [args.holdout_splits / f'{name}.csv' for name in held]},
        'note': 'Attack subtypes use auxiliary basename matches, not verified semantic annotations. '
                'Domain is a dataset identifier, not an inferred camera/person ID. '
                'Filename groups do not guarantee subject-disjoint data. Descriptions are metadata, not text-encoded embeddings.',
    }
    write_json(args.output_dir / 'metadata.json', metadata)
    print(metadata['counts'], flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--base-splits', type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument('--holdout-splits', '--dev-splits', dest='holdout_splits', type=Path,
                        default=DEFAULT_SPLIT_DIR / 'cue',
                        help='Existing fixed holdouts to preserve (default: splits/cue)')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_SPLIT_DIR / 'cue')
    parser.add_argument('--attack-sources', type=Path, default=REPO_ROOT.parent / 'Drive-projects' / 'SSAN_edited' / 'data_for_training_SSAN')
    parser.add_argument('--domain', default='dataset_15_12_2022')
    args = parser.parse_args()
    if not args.domain.strip():
        parser.error('domain must be nonempty')
    prepare(args)


if __name__ == '__main__':
    main()
