"""Shared deterministic loading and inference helpers."""

import inspect
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loader(dataset, batch_size, workers, device, seed, shuffle=False):
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and workers nonnegative")
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=torch.device(device).type == "cuda", worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        multiprocessing_context="spawn" if workers else None,
        persistent_workers=workers > 0,
    )


def load_checkpoint(model, path, device):
    kwargs = {"map_location": device}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    checkpoint = torch.load(Path(path), **kwargs)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    model.load_state_dict(state)


@torch.no_grad()
def score_frames(model, loader, device, seed=42):
    import clip
    from slip_data import LIVE_PROMPTS, PRINT_PROMPTS, REPLAY_PROMPTS, MASK_PROMPTS

    model.eval()
    rng = random.Random(seed)
    labels, scores, paths = [], [], []
    for images, batch_labels, batch_paths in loader:
        images = images.to(device, non_blocking=True)
        prompts = [
            clip.tokenize(rng.choice(options)).to(device).repeat(len(images), 1)
            for options in [LIVE_PROMPTS, PRINT_PROMPTS, REPLAY_PROMPTS, MASK_PROMPTS]
        ]
        image_map = model(images, *prompts)[0]
        batch_scores = image_map.mean(dim=(1, 2, 3)).float() / 255.0
        labels.extend(batch_labels.tolist())
        scores.extend(batch_scores.cpu().tolist())
        paths.extend(batch_paths)
    return np.asarray(labels), np.asarray(scores), paths
