"""Train SLIP on live frames listed in a CSV manifest."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import clip
import torch
from torch import nn

from SLIP_models import SLIP
from frame_manifest import (
    DEFAULT_DATA_ROOT, DEFAULT_SPLIT_DIR, REPO_ROOT, assert_disjoint, require_both_classes,
)
from slip_data import FrameDataset, LiveFrameDataset
from slip_metrics import compute_metrics, select_threshold
from slip_runtime import load_checkpoint, make_loader, score_frames, seed_everything


class NonFiniteTrainingError(FloatingPointError):
    def __init__(self, phase, kind, details):
        self.phase, self.kind, self.details = phase, kind, details
        super().__init__(f"Non-finite {kind} in phase {phase}: {details}")


def phase_losses(outputs, spoof_map, phase):
    # All reductions and loss math stay FP32, including under BF16 autocast.
    image_map, text_map1, text_map2, image_f, text_f1, text_f2, text_f3, text_f4, text_f_ent, image_map_ent = [value.float() for value in outputs]
    live_map = spoof_map * 0.0
    cosine, mse = nn.CosineSimilarity(), nn.MSELoss()
    loss_live = mse(text_map1, live_map)
    if phase == "I":
        loss_live = loss_live + mse(image_map, live_map)
    loss_spoof = mse(text_map2, spoof_map)
    loss_align = -torch.mean(cosine(image_f, text_f1)) + torch.mean(cosine(image_f, text_f2))
    loss_disentangle = loss_align * 0.0
    loss_augment = mse(image_map_ent, spoof_map)
    if phase == "T":
        loss_disentangle = (
            torch.mean(cosine(text_f1, text_f2)) + torch.mean(cosine(text_f1, text_f3))
            + torch.mean(cosine(text_f2, text_f3))
        )
        loss_augment = loss_augment + torch.mean(cosine(text_f4, text_f_ent))
    total = loss_live + loss_spoof + loss_augment + 0.8 * (loss_disentangle + loss_align)
    return {"live": loss_live, "spoof": loss_spoof, "align": loss_align,
            "disentangle": loss_disentangle, "augment": loss_augment, "total": total}


def train_batch(model, batch, optimizer, device, max_grad_norm=1.0, precision="fp32", diagnostics=None):
    """Two guarded optimizer steps; reject bad losses/gradients before updating."""
    images, sentences1, sentences2, sentences3, sentences4, spoof_map = batch[:6]
    images = images.to(device, non_blocking=True)
    spoof_map = spoof_map.unsqueeze(1).to(device=device, dtype=torch.float32)
    if not torch.isfinite(images).all() or not torch.isfinite(spoof_map).all():
        raise NonFiniteTrainingError("input", "input", "image or pseudo-map contains NaN/Inf")
    sentences = [clip.tokenize(text).to(device) for text in [sentences1, sentences2, sentences3, sentences4]]
    total_loss = 0.0
    for phase in ["I", "T"]:
        optimizer.zero_grad(set_to_none=True)
        context = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
        with context:
            outputs = model(images, *sentences, phase)
        components = phase_losses(outputs, spoof_map, phase)
        bad = [name for name, value in components.items() if not torch.isfinite(value).all()]
        if bad:
            raise NonFiniteTrainingError(phase, "loss", ", ".join(bad))
        if diagnostics is not None:
            diagnostics[phase] = {name: value.detach().item() for name, value in components.items()}
        components["total"].backward()
        parameters = [parameter for parameter in model.parameters() if parameter.grad is not None]
        try:
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
        except RuntimeError as error:
            bad_parameters = [name for name, parameter in model.named_parameters()
                              if parameter.grad is not None and not torch.isfinite(parameter.grad).all()]
            optimizer.zero_grad(set_to_none=True)
            raise NonFiniteTrainingError(phase, "gradient", ", ".join(bad_parameters[:8]) or "gradient norm overflow") from error
        if diagnostics is not None:
            diagnostics[phase]["grad_norm_before_clip"] = float(grad_norm)
        optimizer.step()
        total_loss += components["total"].detach().item()
    return total_loss


def save_checkpoint(model, output, epoch, step, args, name="last.pth", validation_metrics=None):
    target = output / name
    temporary = target.with_suffix(".tmp")
    try:
        torch.save({
            "model": model.state_dict(), "epoch": epoch, "step": step,
            "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "validation_metrics": validation_metrics,
        }, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {target} (epoch={epoch}, step={step})", flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--train-manifest", type=Path, default=DEFAULT_SPLIT_DIR / "train.csv")
    parser.add_argument("--validation-manifest", type=Path, default=DEFAULT_SPLIT_DIR / "validation.csv")
    parser.add_argument("--validation-batch-size", type=int, default=10, help="Keep this equal to the evaluation batch size")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "checkpoints" / "base")
    parser.add_argument("--clip-cache", type=Path, default=REPO_ROOT / "pretrained" / "clip", help="Directory containing pretrained CLIP ViT-B/32 weights")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every-steps", type=int, default=100, help="Overwrite last.pth after this many completed batches; 0 updates it only at epoch end")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--init-checkpoint", type=Path, help="Warm start model weights in a new run; optimizer and step count restart")
    parser.add_argument("--max-steps", type=int, default=0, help="Optional total batch limit for a smoke run")
    args = parser.parse_args()
    if args.epochs < 1 or args.max_steps < 0 or args.save_every_steps < 0 or args.learning_rate <= 0 or args.max_grad_norm <= 0:
        parser.error("epochs/lr/max-grad-norm must be positive; step limits must be nonnegative")
    if args.validation_batch_size < 1:
        parser.error("validation-batch-size must be positive")
    if args.precision == "bf16" and (torch.device(args.device).type != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("bf16 requires a CUDA GPU with BF16 support")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"Output directory is not empty: {args.output_dir}; choose a new run directory")
    seed_everything(args.seed)
    dataset = LiveFrameDataset(args.train_manifest, args.data_root, None, args.seed, return_paths=True)
    validation_dataset = FrameDataset(args.validation_manifest, args.data_root, None)
    require_both_classes(validation_dataset.frames, "validation")
    assert_disjoint(dataset.frames, validation_dataset.frames)
    model = SLIP(device=args.device, download_root=str(args.clip_cache)).to(args.device)
    if args.init_checkpoint:
        load_checkpoint(model, args.init_checkpoint, args.device)
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise ValueError("Initialization checkpoint contains NaN/Inf weights")
    dataset.preprocess = model.preprocess
    validation_dataset.preprocess = model.preprocess
    loader = make_loader(dataset, args.batch_size, args.workers, args.device, args.seed, shuffle=True)
    validation_loader = make_loader(validation_dataset, args.validation_batch_size, args.workers, args.device, args.seed)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.2
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run.json").write_text(json.dumps({
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "training_live_frames": len(dataset),
        "validation_frames": len(validation_dataset),
        "checkpoint_policy": "rolling last.pth; best.pth by validation ACER then AUC",
        "preprocessing": "RGB -> baseline per-image min-max -> CLIP preprocessing",
    }, indent=2) + "\n")
    print(f"Training on {len(dataset)} live frames; device={args.device}; precision={args.precision}; max_grad_norm={args.max_grad_norm}", flush=True)
    global_step = 0
    last_checkpoint = None
    best_metrics = None
    validation_history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, batches = 0.0, 0
        saved_step = None
        for batch in loader:
            diagnostics = {}
            try:
                loss = train_batch(model, batch, optimizer, args.device, args.max_grad_norm, args.precision, diagnostics)
            except NonFiniteTrainingError as error:
                optimizer.zero_grad(set_to_none=True)
                failure = {"failed_step": global_step + 1, "last_completed_step": global_step,
                           "phase": error.phase, "kind": error.kind, "details": error.details,
                           "frames": list(batch[6]), "last_checkpoint": str(last_checkpoint) if last_checkpoint else None,
                           "diagnostics": diagnostics}
                (args.output_dir / "failure.json").write_text(json.dumps(failure, indent=2, allow_nan=False) + "\n")
                print(f"Stopped before the invalid optimizer update; see {args.output_dir / 'failure.json'}", flush=True)
                raise
            global_step += 1
            batches += 1
            total_loss += loss
            if batches == 1 or global_step % 20 == 0:
                print(f"Epoch {epoch}/{args.epochs} step {global_step} loss={loss:.6f}", flush=True)
            if args.save_every_steps and global_step % args.save_every_steps == 0:
                last_checkpoint = save_checkpoint(model, args.output_dir, epoch, global_step, args)
                saved_step = global_step
            if args.max_steps and global_step >= args.max_steps:
                break
        if saved_step != global_step:
            last_checkpoint = save_checkpoint(model, args.output_dir, epoch, global_step, args)
        print(f"Epoch {epoch}: mean loss={total_loss / batches:.6f}", flush=True)
        labels, scores, _ = score_frames(model, validation_loader, args.device, args.seed)
        metrics = compute_metrics(labels, scores, select_threshold(labels, scores))
        improved = best_metrics is None or (metrics["ACER"], -metrics["AUC"]) < (best_metrics["ACER"], -best_metrics["AUC"])
        if improved:
            save_checkpoint(model, args.output_dir, epoch, global_step, args, "best.pth", metrics)
            best_metrics = metrics
        validation_history.append({"epoch": epoch, "step": global_step, "metrics": metrics, "updated_best": improved})
        history_path = args.output_dir / "validation_history.json"
        temporary = history_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(validation_history, indent=2, allow_nan=False) + "\n")
        temporary.replace(history_path)
        print(f"Validation epoch {epoch}: ACER={metrics['ACER']:.2%} AUC={metrics['AUC']:.2%} best_updated={improved}", flush=True)
        if args.max_steps and global_step >= args.max_steps:
            break


if __name__ == "__main__":
    main()
