"""Integrity checks and atomic artifacts shared by training and evaluation commands."""

import hashlib
import json
from pathlib import Path

import torch


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_torch(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def require_live(frames, name):
    if not frames or any(frame.label != 0 for frame in frames):
        raise ValueError(f'{name} must contain live frames only (label 0)')
