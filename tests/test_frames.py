import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor

from frame_manifest import Frame, assert_disjoint, read_manifest
from prepare_data import make_splits, write_splits
from slip_data import FrameDataset, LiveFrameDataset, load_frame, normalize_array
from slip_metrics import compute_metrics, select_threshold
from slip_runtime import make_loader


def fixture_data(root):
    for folder in ["train", "val"]:
        (root / folder).mkdir(parents=True)
        for label in ["real", "spoof"]:
            for group in range(5):
                for frame in range(2 if folder == "train" else 1):
                    name = f"{label}_zalo{group}_{frame}.png" if folder == "train" else f"{label}_{group}_val.png"
                    array = np.arange((8 + group) * 9 * 3, dtype=np.uint8).reshape(8 + group, 9, 3)
                    Image.fromarray(array).save(root / folder / name)
    return root


def manifest(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "label", "group"])
        writer.writerows(rows)
    return path


def test_grouped_split_reproducible_and_test_fixed(tmp_path):
    root = fixture_data(tmp_path / "images")
    first, unused = make_splits(root, 0.2, 42)
    second, _ = make_splits(root, 0.2, 42)
    assert first == second
    assert {frame.label for frame in first["train"]} == {0}
    assert unused == 8
    assert {frame.path for frame in first["test"]} == {p.relative_to(root).as_posix() for p in (root / "val").iterdir()}
    assert_disjoint(*first.values())
    assert len(first["validation"]) == 4
    write_splits(first, tmp_path / "splits", {})
    assert read_manifest(tmp_path / "splits/train.csv", root) == first["train"]
    with pytest.raises(FileExistsError):
        write_splits(first, tmp_path / "splits", {})


def test_explicit_groups_reject_test_leakage(tmp_path):
    root = fixture_data(tmp_path / "images")
    groups = {p.relative_to(root).as_posix(): p.stem for p in root.rglob("*.png")}
    groups["train/real_zalo0_0.png"] = "same-person"
    groups["val/real_0_val.png"] = "same-person"
    with pytest.raises(ValueError, match="overlap"):
        make_splits(root, groups=groups)


def test_overlap_and_manifest_validation(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint([Frame("a.png", 0, "video")], [Frame("b.png", 0, "video")])
    root = fixture_data(tmp_path / "images")
    bad = manifest(tmp_path / "bad.csv", [("train/real_zalo0_0.png", 0, "a")] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        read_manifest(bad, root)
    bad = manifest(tmp_path / "bad.csv", [("../escape.png", 0, "a")])
    with pytest.raises(ValueError, match="inside data root"):
        read_manifest(bad, root)


def test_normalization_matches_baseline_and_handles_constant_rgba(tmp_path):
    array = np.array([[[10, 20, 30], [40, 50, 90]]], dtype=np.uint8)
    expected = ((array - array.min()) / (array.max() - array.min()) * 255).astype(np.uint8)
    np.testing.assert_array_equal(normalize_array(array), expected)
    assert not normalize_array(np.full((4, 3, 3), 80, dtype=np.uint8)).any()
    image = np.dstack([np.tile(array, (5, 2, 1)), np.full((5, 4), 200, dtype=np.uint8)])
    path = tmp_path / "rgba.png"
    Image.fromarray(image).save(path)
    decoded = load_frame(path)
    assert decoded.mode == "RGB"
    np.testing.assert_array_equal(np.asarray(decoded), normalize_array(image[:, :, :3]))


def test_lazy_loader_training_batch_and_live_only(tmp_path):
    root = fixture_data(tmp_path / "images")
    splits, _ = make_splits(root)
    write_splits(splits, tmp_path / "splits", {})
    transform = Compose([Resize((224, 224)), ToTensor()])
    with patch("slip_data.load_frame", side_effect=AssertionError("eager image load")):
        training = LiveFrameDataset(tmp_path / "splits/train.csv", root, transform)
    loader = make_loader(training, 2, 0, "cpu", 42)
    images, *prompts, maps = next(iter(loader))
    assert images.shape == (2, 3, 224, 224)
    assert maps.shape == (2, 32, 32)
    assert torch.isfinite(images).all() and torch.isfinite(maps).all()
    assert len(prompts) == 4
    with pytest.raises(ValueError, match="only live"):
        LiveFrameDataset(tmp_path / "splits/validation.csv", root, transform)
    evaluation = FrameDataset(tmp_path / "splits/test.csv", root, transform)
    batch = next(iter(make_loader(evaluation, 3, 2, "cpu", 42)))
    assert batch[0].shape == (3, 3, 224, 224)
    assert len(batch[2]) == 3


def test_apcer_bpcer_are_not_swapped():
    metrics = compute_metrics([0, 0, 0, 0, 1, 1], [0.1, 0.2, 0.3, 0.8, 0.4, 0.9], 0.5)
    assert metrics["APCER"] == 0.5
    assert metrics["BPCER"] == 0.25
    assert metrics["ACER"] == 0.375
    assert [metrics[k] for k in ["TN", "FP", "FN", "TP"]] == [3, 1, 1, 1]


def test_validation_threshold_and_invalid_scores():
    labels, scores = [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]
    threshold = select_threshold(labels, scores)
    assert compute_metrics(labels, scores, threshold)["ACER"] == 0
    assert np.isfinite(select_threshold(labels, [0.5] * 4))
    with pytest.raises(ValueError, match="non-finite"):
        select_threshold(labels, [0.1, 0.2, np.nan, 0.9])
    with pytest.raises(ValueError, match="live"):
        compute_metrics([0, 0], [0.1, 0.2], 0.5)
