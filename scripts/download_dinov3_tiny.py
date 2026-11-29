"""Install checksum-pinned Lightly DINOv3 ViT-T/16 distilled weights."""

import argparse
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dino_backbone import DEFAULT_DINO_DIR, TINY_SHA256, TINY_WEIGHTS, LIGHTLY_REVISION
from experiment_utils import file_digest
from scripts.download_dinov3 import download, setup

URL = 'https://lightly-train-checkpoints.s3.us-east-1.amazonaws.com/dinov3/' + TINY_WEIGHTS


def install(output_dir, weights_file=None):
    setup(argparse.Namespace(output_dir=output_dir))
    target = output_dir / TINY_WEIGHTS
    if target.exists():
        if file_digest(target) != TINY_SHA256:
            raise ValueError('Existing tiny weights fail SHA256 verification')
        return target
    with tempfile.TemporaryDirectory(prefix='.weights-tiny-', dir=output_dir) as temporary:
        candidate = Path(temporary) / TINY_WEIGHTS
        if weights_file:
            shutil.copyfile(weights_file, candidate)
        else:
            download(URL, candidate)
        if file_digest(candidate) != TINY_SHA256:
            raise ValueError('Tiny weights fail SHA256 verification; refusing installation')
        candidate.replace(target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_DINO_DIR)
    parser.add_argument('--weights-file', type=Path)
    args = parser.parse_args()
    print(f'Verified Lightly ViT-T/16: {install(args.output_dir, args.weights_file)}')
    print(f'SHA256={TINY_SHA256}; Lightly registry revision={LIGHTLY_REVISION}')
