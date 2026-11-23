"""Portable CSV manifests: label 0 = live, label 1 = spoof."""

import csv
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = REPO_ROOT.parent / "Drive-projects" / "dataset_15_12_2022"
DEFAULT_SPLIT_DIR = REPO_ROOT / "splits"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Frame:
    path: str
    label: int
    group: str


def read_manifest(manifest, data_root):
    root = Path(data_root).resolve()
    frames = []
    seen = set()
    with Path(manifest).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "label", "group"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{manifest}: expected CSV columns path,label,group")
        for line, row in enumerate(reader, 2):
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"{manifest}:{line}: image must be inside data root")
            relative = path.relative_to(root).as_posix()
            if relative in seen:
                raise ValueError(f"{manifest}:{line}: duplicate image {relative}")
            if row["label"] not in {"0", "1"} or not row["group"].strip():
                raise ValueError(f"{manifest}:{line}: invalid label or empty group")
            if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
                raise FileNotFoundError(f"{manifest}:{line}: missing image {path}")
            seen.add(relative)
            frames.append(Frame(relative, int(row["label"]), row["group"].strip()))
    if not frames:
        raise ValueError(f"Empty manifest: {manifest}")
    return frames


def assert_disjoint(*splits):
    """Reject shared paths and known source/subject groups between splits."""
    for index, left in enumerate(splits):
        for right in splits[index + 1:]:
            paths = {item.path for item in left} & {item.path for item in right}
            groups = {item.group for item in left} & {item.group for item in right}
            if paths or groups:
                example = sorted(paths or groups)[0]
                raise ValueError(f"Splits overlap by image or group: {example}")


def require_both_classes(frames, name):
    if {frame.label for frame in frames} != {0, 1}:
        raise ValueError(f"{name} must contain both live (0) and spoof (1) frames")
