"""Create reproducible frame manifests; the existing val/ is the fixed test set."""

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from frame_manifest import (
    DEFAULT_DATA_ROOT, DEFAULT_SPLIT_DIR, IMAGE_EXTENSIONS, Frame,
    assert_disjoint, require_both_classes,
)


def infer_group(relative):
    path = Path(relative)
    # Multiple extracted frames from a Zalo source video must stay together.
    match = re.fullmatch(r"((?:real|spoof)_zalo\d+)_\d+", path.stem)
    if match:
        return f"{path.parent.as_posix()}/{match.group(1)}"
    match = re.fullmatch(r"((?:real|spoof)_\d+)_train\d+", path.stem)
    if match:
        return f"{path.parent.as_posix()}/{match.group(1)}_train"
    return path.with_suffix("").as_posix()


def read_groups(path):
    if path is None:
        return None
    groups = {}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "group"}.issubset(reader.fieldnames or []):
            raise ValueError("Group CSV must have path,group columns")
        for row in reader:
            key = Path(row["path"]).as_posix()
            group = row["group"].strip()
            if key in groups or not group:
                raise ValueError(f"Duplicate path or empty group: {key}")
            groups[key] = group
    return groups


def scan_frames(root, folder, groups=None):
    source = root / folder
    if not source.is_dir():
        raise FileNotFoundError(source)
    frames = []
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.name.startswith("real_"):
            label = 0
        elif path.name.startswith("spoof_"):
            label = 1
        else:
            raise ValueError(f"Cannot infer real/spoof label: {path}")
        relative = path.relative_to(root).as_posix()
        if groups is not None and relative not in groups:
            raise ValueError(f"Missing group metadata for {relative}")
        group = groups[relative] if groups is not None else infer_group(relative)
        frames.append(Frame(relative, label, group))
    require_both_classes(frames, folder)
    return frames


def make_splits(root, validation_fraction=0.2, seed=42, groups=None):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    root = Path(root).resolve()
    source = scan_frames(root, "train", groups)
    test = scan_frames(root, "val", groups)
    assert_disjoint(source, test)
    by_group = defaultdict(list)
    for frame in source:
        by_group[frame.group].append(frame)
    # Stratify groups by their class composition, including mixed-label subjects.
    strata = defaultdict(list)
    for group, frames in by_group.items():
        strata[tuple(sorted({frame.label for frame in frames}))].append(group)
    rng = random.Random(seed)
    validation_groups = set()
    for key in sorted(strata):
        names = sorted(strata[key])
        if len(names) < 2:
            raise ValueError(f"Need at least two source groups for class stratum {key}")
        rng.shuffle(names)
        count = max(1, min(len(names) - 1, round(len(names) * validation_fraction)))
        validation_groups.update(names[:count])
    validation = [frame for frame in source if frame.group in validation_groups]
    remainder = [frame for frame in source if frame.group not in validation_groups]
    train = [frame for frame in remainder if frame.label == 0]
    if not train:
        raise ValueError("No live frames remain for training")
    require_both_classes(validation, "validation")
    assert_disjoint(train, validation, test)
    return {"train": train, "validation": validation, "test": test}, sum(
        frame.label == 1 for frame in remainder
    )


def write_splits(splits, output_dir, metadata, overwrite=False):
    output = Path(output_dir)
    targets = [output / f"{name}.csv" for name in splits] + [output / "metadata.json"]
    if not overwrite and any(path.exists() for path in targets):
        raise FileExistsError(f"Manifests already exist in {output}; use --overwrite explicitly")
    output.mkdir(parents=True, exist_ok=True)
    for name, frames in splits.items():
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "label", "group"])
            writer.writerows((frame.path, frame.label, frame.group) for frame in frames)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--groups-csv", type=Path, help="Optional path,group metadata covering every frame")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    splits, unused = make_splits(
        args.data_root, args.validation_fraction, args.seed, read_groups(args.groups_csv)
    )
    metadata = {
        "seed": args.seed,
        "validation_group_fraction": args.validation_fraction,
        "labels": {"live": 0, "spoof": 1},
        "test_source": "val/ (fixed)",
        "grouping": "explicit metadata" if args.groups_csv else "filename-derived source groups",
        "group_disjoint_verified": True,
        "subject_disjoint_verified": False,
        "note": "Without subject metadata, different filenames may still depict the same person or duplicate image.",
        "unused_training_spoof_frames": unused,
        "counts": {
            name: {
                "live": sum(frame.label == 0 for frame in frames),
                "spoof": sum(frame.label == 1 for frame in frames),
                "groups": len({frame.group for frame in frames}),
            }
            for name, frames in splits.items()
        },
    }
    write_splits(splits, args.output_dir, metadata, args.overwrite)
    print(json.dumps(metadata, indent=2))
    print(f"Manifests written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
