"""Select a checkpoint/threshold on validation, then evaluate the fixed test set."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from SLIP_models import SLIP
from frame_manifest import (
    DEFAULT_DATA_ROOT, DEFAULT_SPLIT_DIR, REPO_ROOT, assert_disjoint,
    read_manifest, require_both_classes,
)
from slip_data import FrameDataset
from slip_metrics import compute_metrics, select_threshold
from slip_runtime import load_checkpoint, make_loader, score_frames, seed_everything


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def report(name, metrics):
    values = " ".join(f"{key}={metrics[key] * 100:.2f}%" for key in ["APCER", "BPCER", "ACER", "AUC"])
    print(f"{name}: {values} threshold={metrics['threshold']:.8f}", flush=True)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def evaluate(args):
    train = read_manifest(args.train_manifest, args.data_root)
    validation = read_manifest(args.validation_manifest, args.data_root)
    test = read_manifest(args.test_manifest, args.data_root)
    if any(frame.label != 0 for frame in train):
        raise ValueError("Training manifest must contain only live frames")
    require_both_classes(validation, "validation")
    require_both_classes(test, "test")
    assert_disjoint(train, validation, test)
    selection_path = args.selection or args.output_dir / "selection.json"
    candidates = []
    if args.mode in {"select", "all"}:
        if selection_path.exists():
            raise FileExistsError(f"Selection already exists: {selection_path}; use a new output directory")
        candidates = [args.checkpoint] if args.checkpoint else sorted(args.checkpoint_dir.glob("*.pth"))
        if not candidates or any(not path.is_file() for path in candidates):
            raise FileNotFoundError("No checkpoint files found")
    else:
        selection = json.loads(selection_path.read_text())
        if selection["validation_manifest_sha256"] != file_digest(args.validation_manifest):
            raise ValueError("Validation manifest differs from the saved selection")
    test_result_path = args.output_dir / "test_metrics.json"
    if args.mode in {"test", "all"} and test_result_path.exists():
        raise FileExistsError(f"Test report already exists: {test_result_path}; use a new output directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    model = SLIP(device=args.device, download_root=str(args.clip_cache)).to(args.device)

    def loader(manifest):
        dataset = FrameDataset(manifest, args.data_root, model.preprocess)
        return make_loader(dataset, args.batch_size, args.workers, args.device, args.seed)

    if args.mode in {"select", "all"}:
        validation_loader = loader(args.validation_manifest)
        results = []
        best = None
        for checkpoint in candidates:
            load_checkpoint(model, checkpoint, args.device)
            labels, scores, _ = score_frames(model, validation_loader, args.device, args.seed)
            metrics = compute_metrics(labels, scores, select_threshold(labels, scores))
            report(f"Validation {checkpoint.name}", metrics)
            item = {"checkpoint": str(checkpoint.resolve()), "metrics": metrics}
            results.append(item)
            if best is None or (metrics["ACER"], -metrics["AUC"]) < (best["metrics"]["ACER"], -best["metrics"]["AUC"]):
                best = item
        selection = {
            "checkpoint": best["checkpoint"],
            "checkpoint_sha256": file_digest(best["checkpoint"]),
            "threshold": best["metrics"]["threshold"],
            "validation_metrics": best["metrics"],
            "validation_manifest_sha256": file_digest(args.validation_manifest),
            "seed": args.seed,
            "labels": {"live": 0, "spoof": 1},
            "preprocessing": "RGB -> baseline per-image min-max -> CLIP preprocessing",
        }
        del validation_loader
        write_json(args.output_dir / "validation_results.json", results)
        write_json(selection_path, selection)
        print(f"Frozen checkpoint and threshold: {selection_path}", flush=True)

    if args.mode in {"test", "all"}:
        if file_digest(selection["checkpoint"]) != selection["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint has changed")
        load_checkpoint(model, selection["checkpoint"], args.device)
        labels, scores, paths = score_frames(model, loader(args.test_manifest), args.device, selection["seed"])
        metrics = compute_metrics(labels, scores, selection["threshold"])
        report("Test (fixed checkpoint and threshold)", metrics)
        write_json(test_result_path, {
            "checkpoint": selection["checkpoint"], "checkpoint_sha256": selection["checkpoint_sha256"],
            "test_manifest_sha256": file_digest(args.test_manifest), "metrics": metrics,
        })
        with (args.output_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "label", "spoof_score", "prediction"])
            writer.writerows((path, int(label), float(score), int(score >= selection["threshold"])) for path, label, score in zip(paths, labels, scores))
        print(f"Test results written to {args.output_dir.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--train-manifest", type=Path, default=DEFAULT_SPLIT_DIR / "train.csv")
    parser.add_argument("--validation-manifest", type=Path, default=DEFAULT_SPLIT_DIR / "validation.csv")
    parser.add_argument("--test-manifest", type=Path, default=DEFAULT_SPLIT_DIR / "test.csv")
    parser.add_argument("--checkpoint-dir", type=Path, default=REPO_ROOT / "checkpoints" / "base")
    parser.add_argument("--checkpoint", type=Path, help="Select/evaluate one checkpoint instead of a directory")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "base")
    parser.add_argument("--selection", type=Path, help="Saved selection.json path for separate select/test runs")
    parser.add_argument("--mode", choices=["select", "test", "all"], default="all")
    parser.add_argument("--clip-cache", type=Path, default=REPO_ROOT / "pretrained" / "clip", help="Directory containing pretrained CLIP ViT-B/32 weights")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
