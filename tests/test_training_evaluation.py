import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

import SLIP_test
from SLIP_train import train_batch
from frame_manifest import Frame
from prepare_data import write_splits


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.clipModel = nn.Linear(1, 1, bias=False)
        nn.init.constant_(self.clipModel.weight, 0.2)

    def forward(self, images, *_args):
        value = self.clipModel.weight.reshape(1, 1, 1, 1)
        maps = value.expand(len(images), 1, 32, 32)
        features = value.expand(len(images), 4, 7, 7)
        return maps, maps * 2, maps * 3, features, features + 1, features + 2, features + 3, features + 4, features + 5, maps * 4


def test_training_updates_twice_per_batch():
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    before = model.clipModel.weight.detach().clone()
    batch = (torch.ones(2, 3, 224, 224), *(["This is a face."] * 2 for _ in range(4)), torch.ones(2, 32, 32))
    with patch.object(optimizer, "step", wraps=optimizer.step) as step:
        loss = train_batch(model, batch, optimizer, "cpu")
    assert step.call_count == 2
    assert np.isfinite(loss)
    assert not torch.equal(before, model.clipModel.weight)


def test_checkpoint_selection_uses_validation_and_test_only_once(tmp_path, monkeypatch):
    root = tmp_path / "images"
    splits = {
        "train": [Frame("train/real_train.png", 0, "training")],
        "validation": [Frame("train/real_validation.png", 0, "v0"), Frame("train/spoof_validation.png", 1, "v1")],
        "test": [Frame("val/real_test.png", 0, "t0"), Frame("val/spoof_test.png", 1, "t1")],
    }
    for frames in splits.values():
        for frame in frames:
            path = root / frame.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"Only manifest validation is needed in this test")
    split_dir = tmp_path / "splits"
    write_splits(splits, split_dir, {})
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    for name in ["bad", "good"]:
        (checkpoints / f"{name}.pth").write_bytes(name.encode())

    class Model:
        preprocess = None
        def __init__(self, **_kwargs):
            self.checkpoint = None
        def to(self, _device):
            return self

    calls = []
    def load(model, path, _device):
        model.checkpoint = Path(path).stem

    def score(model, loader, _device, seed):
        frames = loader.dataset.frames
        is_test = frames[0].path.startswith("val/")
        calls.append((model.checkpoint, is_test, seed))
        # The good validation model is deliberately bad on test.
        scores = [0.1, 0.9] if model.checkpoint == "good" and not is_test else [0.9, 0.1]
        return np.array([frame.label for frame in frames]), np.array(scores), [frame.path for frame in frames]

    monkeypatch.setattr(SLIP_test, "SLIP", Model)
    monkeypatch.setattr(SLIP_test, "load_checkpoint", load)
    monkeypatch.setattr(SLIP_test, "score_frames", score)
    args = argparse.Namespace(
        data_root=root, train_manifest=split_dir / "train.csv",
        validation_manifest=split_dir / "validation.csv", test_manifest=split_dir / "test.csv",
        selection=None, output_dir=tmp_path / "results", checkpoint=None, checkpoint_dir=checkpoints,
        mode="all", device="cpu", clip_cache=tmp_path / "cache", seed=42, workers=0, batch_size=2,
    )
    SLIP_test.evaluate(args)
    selection = json.loads((args.output_dir / "selection.json").read_text())
    metrics = json.loads((args.output_dir / "test_metrics.json").read_text())["metrics"]
    assert Path(selection["checkpoint"]).name == "good.pth"
    assert selection["threshold"] == 0.9
    assert metrics["threshold"] == selection["threshold"]
    assert metrics["ACER"] == 1.0
    assert [call for call in calls if call[1]] == [("good", True, 42)]
    with (args.output_dir / "test_predictions.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 2
    with pytest.raises(FileExistsError):
        SLIP_test.evaluate(args)
    args.mode = "test"
    args.selection = args.output_dir / "selection.json"
    args.output_dir = tmp_path / "separate_test"
    args.seed = 123
    SLIP_test.evaluate(args)
    assert calls[-1] == ("good", True, 42)
    (checkpoints / "good.pth").write_bytes(b"changed checkpoint")
    args.output_dir = tmp_path / "modified_checkpoint_test"
    with pytest.raises(ValueError, match="checkpoint has changed"):
        SLIP_test.evaluate(args)


def test_nonfinite_loss_does_not_update_weights():
    from SLIP_train import NonFiniteTrainingError

    class BadLoss(TinyModel):
        def forward(self, images, *args):
            outputs = list(super().forward(images, *args))
            outputs[0] = outputs[0] * float('nan')
            return tuple(outputs)

    model = BadLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    before = model.clipModel.weight.detach().clone()
    batch = (torch.ones(2, 3, 224, 224), *(["This is a face."] * 2 for _ in range(4)), torch.ones(2, 32, 32))
    with patch.object(optimizer, "step", wraps=optimizer.step) as step:
        with pytest.raises(NonFiniteTrainingError, match="phase I"):
            train_batch(model, batch, optimizer, "cpu")
    assert step.call_count == 0
    assert torch.equal(before, model.clipModel.weight)


def test_finite_loss_with_infinite_gradient_is_rejected():
    from SLIP_train import NonFiniteTrainingError

    class BadGradient(TinyModel):
        def forward(self, images, *_args):
            # sqrt(0) is finite, but its derivative is infinite.
            value = self.clipModel.weight.sqrt().reshape(1, 1, 1, 1)
            maps = value.expand(len(images), 1, 32, 32)
            features = (value + 1).expand(len(images), 4, 7, 7)
            return maps, maps, maps, features, features, features, features, features, features, maps

    model = BadGradient()
    nn.init.zeros_(model.clipModel.weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    batch = (torch.ones(2, 3, 224, 224), *(["This is a face."] * 2 for _ in range(4)), torch.ones(2, 32, 32))
    with patch.object(optimizer, "step", wraps=optimizer.step) as step:
        with pytest.raises(NonFiniteTrainingError, match="gradient"):
            train_batch(model, batch, optimizer, "cpu")
    assert step.call_count == 0
    assert model.clipModel.weight.item() == 0
    assert not optimizer.state


def test_each_optimizer_step_has_clipped_finite_gradients():
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    original_step = optimizer.step
    norms = []
    def checked_step(*args, **kwargs):
        norm = torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]).norm()
        norms.append(float(norm))
        assert torch.isfinite(norm) and norm <= 0.010001
        return original_step(*args, **kwargs)
    optimizer.step = checked_step
    batch = (torch.ones(2, 3, 224, 224), *(["This is a face."] * 2 for _ in range(4)), torch.ones(2, 32, 32))
    diagnostics = {}
    train_batch(model, batch, optimizer, "cpu", max_grad_norm=0.01, diagnostics=diagnostics)
    assert len(norms) == 2
    assert diagnostics['I']['grad_norm_before_clip'] > 0.01


def test_phase_freezing_changes_parameters_not_module_attributes():
    from SLIP_models import SLIP
    model = SLIP.__new__(SLIP)
    nn.Module.__init__(model)
    model.clipModel = nn.Module()
    model.clipModel.visual = nn.Linear(2, 2)
    model.clipModel.transformer = nn.Linear(2, 2)
    model.clipModel.token_embedding = nn.Embedding(3, 2)
    model.clipModel.text_projection = nn.Parameter(torch.ones(2, 2))
    model.clipModel.logit_scale = nn.Parameter(torch.ones(()))
    model.decoder, model.entangle = nn.Linear(2, 2), nn.Linear(2, 2)
    model.set_phase('I')
    assert all(p.requires_grad for p in model.clipModel.visual.parameters())
    assert all(p.requires_grad for p in model.decoder.parameters())
    assert not any(p.requires_grad for p in model.clipModel.transformer.parameters())
    assert not model.clipModel.text_projection.requires_grad
    assert not any(p.requires_grad for p in model.entangle.parameters())
    model.set_phase('T')
    assert not any(p.requires_grad for p in model.clipModel.visual.parameters())
    assert not any(p.requires_grad for p in model.decoder.parameters())
    assert all(p.requires_grad for p in model.clipModel.transformer.parameters())
    assert model.clipModel.text_projection.requires_grad
    assert all(p.requires_grad for p in model.entangle.parameters())
    assert not model.clipModel.logit_scale.requires_grad


def test_half_features_normalize_in_fp32_even_when_zero_or_large():
    from SLIP_models import normalize_features
    for value in [0.0, 65504.0]:
        result = normalize_features(torch.full((2, 512, 7, 7), value, dtype=torch.float16))
        assert result.dtype == torch.float32
        assert torch.isfinite(result).all()
    assert normalize_features(torch.full((2, 512, 7, 7), 65504., dtype=torch.float16)).norm(dim=1).mean().item() == pytest.approx(1.0)


def test_main_writes_failure_context_without_bad_checkpoint(tmp_path, monkeypatch):
    import SLIP_train

    class BadLoss(TinyModel):
        preprocess = None
        def forward(self, images, *args):
            outputs = list(super().forward(images, *args))
            outputs[0] = outputs[0] * float('nan')
            return tuple(outputs)

    class Dataset:
        preprocess = None
        frames = [Frame("train/frame_a.png", 0, "training")]
        def __len__(self):
            return 2

    model = BadLoss()
    frames = ['train/frame_a.png', 'train/frame_b.png']
    batch = (torch.ones(2, 3, 224, 224), *(["This is a face."] * 2 for _ in range(4)), torch.ones(2, 32, 32), frames)
    monkeypatch.setattr(SLIP_train, 'SLIP', lambda **_kwargs: model)
    monkeypatch.setattr(SLIP_train, 'LiveFrameDataset', lambda *_args, **_kwargs: Dataset())
    validation = argparse.Namespace(frames=[Frame('train/live_val.png', 0, 'v0'), Frame('train/spoof_val.png', 1, 'v1')])
    class ValidationDataset:
        frames = validation.frames
        def __len__(self):
            return len(self.frames)
    monkeypatch.setattr(SLIP_train, 'FrameDataset', lambda *_args: ValidationDataset())
    monkeypatch.setattr(SLIP_train, 'make_loader', lambda *_args, **_kwargs: [batch])
    output = tmp_path / 'failed_run'
    monkeypatch.setattr('sys.argv', ['SLIP_train.py', '--device', 'cpu', '--epochs', '1', '--output-dir', str(output)])
    with pytest.raises(SLIP_train.NonFiniteTrainingError):
        SLIP_train.main()
    failure = json.loads((output / 'failure.json').read_text())
    assert failure['phase'] == 'I'
    assert failure['failed_step'] == 1 and failure['last_completed_step'] == 0
    assert failure['frames'] == frames
    assert failure['last_checkpoint'] is None
    assert not list(output.glob('*.pth'))


@pytest.mark.parametrize("save_interval", [0, 1])
def test_training_retains_last_and_validation_best(tmp_path, monkeypatch, save_interval):
    import SLIP_train

    class Dataset:
        preprocess = None
        def __init__(self, frames):
            self.frames = frames
        def __len__(self):
            return len(self.frames)

    train = Dataset([Frame("train/live.png", 0, "train")])
    validation = Dataset([Frame(f"train/validation_{i}.png", int(i >= 3), f"v{i}") for i in range(6)])
    model = TinyModel()
    model.preprocess = None
    monkeypatch.setattr(SLIP_train, "SLIP", lambda **_kwargs: model)
    monkeypatch.setattr(SLIP_train, "LiveFrameDataset", lambda *_args, **_kwargs: train)
    monkeypatch.setattr(SLIP_train, "FrameDataset", lambda *_args: validation)
    monkeypatch.setattr(SLIP_train, "make_loader", lambda dataset, *_args, **_kwargs: [None, None] if dataset is train else validation)
    steps = []
    def train_step(model, *_args):
        assert model.training  # Validation must not leave the next epoch in eval mode.
        steps.append(len(steps) + 1)
        with torch.no_grad():
            model.clipModel.weight.fill_(steps[-1])
        return 1.0

    scores_by_epoch = [
        [0, 1, 2, 0.5, 2.5, 3],  # ACER 1/6, AUC 7/9
        [3, 4, 5, 0, 1, 2],      # Worse ACER
        [0, 1, 2, 1.5, 2.5, 3],  # Same ACER as epoch 1, better AUC 8/9
        [0, 1, 2, 1.5, 2.5, 3],  # Exact tie keeps epoch 3
    ]
    validation_calls = []
    def score(model, loader, device, seed):
        assert loader is validation
        assert device == "cpu" and seed == 42
        model.eval()
        epoch = len(validation_calls)
        validation_calls.append(epoch + 1)
        return np.array([f.label for f in validation.frames]), np.array(scores_by_epoch[epoch]), []

    monkeypatch.setattr(SLIP_train, "train_batch", train_step)
    monkeypatch.setattr(SLIP_train, "score_frames", score)
    output = tmp_path / "run"
    monkeypatch.setattr("sys.argv", ["SLIP_train.py", "--device", "cpu", "--epochs", "4",
                                    "--save-every-steps", str(save_interval), "--output-dir", str(output)])
    SLIP_train.main()
    assert sorted(p.name for p in output.glob("*.pth")) == ["best.pth", "last.pth"]
    assert not list(output.glob("*.tmp"))
    last = torch.load(output / "last.pth", weights_only=True)
    best = torch.load(output / "best.pth", weights_only=True)
    assert (last["epoch"], last["step"]) == (4, 8)
    assert (best["epoch"], best["step"]) == (3, 6)
    assert last["model"]["clipModel.weight"].item() == 8
    assert best["model"]["clipModel.weight"].item() == 6
    assert best["validation_metrics"]["ACER"] == pytest.approx(1 / 6)
    assert best["validation_metrics"]["AUC"] == pytest.approx(8 / 9)
    history = json.loads((output / "validation_history.json").read_text())
    assert [row["updated_best"] for row in history] == [True, False, True, False]
    assert validation_calls == [1, 2, 3, 4]


def test_failed_checkpoint_write_preserves_previous_last(tmp_path, monkeypatch):
    import SLIP_train
    model = TinyModel()
    args = argparse.Namespace()
    SLIP_train.save_checkpoint(model, tmp_path, 1, 1, args)
    previous = (tmp_path / "last.pth").read_bytes()
    def fail_write(_payload, target):
        target.write_bytes(b"partial checkpoint")
        raise OSError("simulated disk failure")
    monkeypatch.setattr(torch, "save", fail_write)
    with pytest.raises(OSError, match="disk failure"):
        SLIP_train.save_checkpoint(model, tmp_path, 2, 2, args)
    assert (tmp_path / "last.pth").read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))


def test_training_rejects_validation_group_overlap_before_model_init(tmp_path, monkeypatch):
    import SLIP_train
    class Dataset:
        frames = [Frame("train/a.png", 0, "shared")]
    monkeypatch.setattr(SLIP_train, "LiveFrameDataset", lambda *_args, **_kwargs: Dataset())
    monkeypatch.setattr(SLIP_train, "FrameDataset", lambda *_args: argparse.Namespace(frames=[
        Frame("train/b.png", 0, "shared"), Frame("train/c.png", 1, "spoof"),
    ]))
    def unexpected_model(**_kwargs):
        pytest.fail("Should reject overlapping groups before loading CLIP")
    monkeypatch.setattr(SLIP_train, "SLIP", unexpected_model)
    monkeypatch.setattr("sys.argv", ["SLIP_train.py", "--device", "cpu", "--output-dir", str(tmp_path / "run")])
    with pytest.raises(ValueError, match="Splits overlap"):
        SLIP_train.main()
