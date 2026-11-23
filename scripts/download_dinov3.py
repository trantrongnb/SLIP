"""Install pinned official DINOv3 source and an authorized ViT-S/16 .pth file."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request
from urllib.error import HTTPError

COMMIT = '6876159a11b4df116f30f667f8c9888617df0751'
WEIGHT_NAME = 'dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
DEFAULT_DIR = Path(__file__).resolve().parents[1] / 'pretrained' / 'dinov3'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def download(url, destination):
    try:
        with urllib.request.urlopen(url, timeout=60) as response, destination.open('wb') as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
    except HTTPError as error:
        # Do not expose a private/signed download URL in errors or metadata.
        raise RuntimeError(f'Download denied (HTTP {error.code}); use a URL granted by Meta or a local .pth file') from None


def setup(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = args.output_dir / 'source'
    if source.exists():
        marker = source / 'SOURCE_COMMIT'
        if not marker.is_file() or marker.read_text().strip() != COMMIT:
            raise ValueError('Existing source is not the pinned revision; choose another output directory')
    else:
        with tempfile.TemporaryDirectory(prefix='.source-', dir=args.output_dir) as temporary:
            temporary = Path(temporary)
            archive = temporary / 'source.tar.gz'
            download(f'https://codeload.github.com/facebookresearch/dinov3/tar.gz/{COMMIT}', archive)
            with tarfile.open(archive) as bundle:
                # No links or special files; all archive paths must stay inside the extraction root.
                for member in bundle.getmembers():
                    target = (temporary / member.name).resolve()
                    if not target.is_relative_to(temporary.resolve()) or not (member.isfile() or member.isdir()):
                        raise ValueError('Unsafe source archive member')
                bundle.extractall(temporary, filter='data')
            extracted = temporary / f'dinov3-{COMMIT}'
            (extracted / 'SOURCE_COMMIT').write_text(COMMIT + '\n')
            extracted.replace(source)
            (args.output_dir / 'source_archive.sha256').write_text(digest(archive) + '\n')
    weights = args.output_dir / WEIGHT_NAME
    if not weights.exists() and (args.weights_file or args.weights_url):
        with tempfile.TemporaryDirectory(prefix='.weights-', dir=args.output_dir) as temporary:
            candidate = Path(temporary) / WEIGHT_NAME
            if args.weights_file:
                shutil.copyfile(args.weights_file, candidate)
            else:
                download(args.weights_url, candidate)
            if not digest(candidate).startswith('08c60483'):
                raise ValueError('Wrong/corrupt weights: expected SHA256 prefix 08c60483 for official ViT-S/16')
            candidate.replace(weights)
    metadata = {'architecture': 'dinov3_vits16', 'source_commit': COMMIT}
    if weights.exists():
        metadata['weights_sha256'] = digest(weights)
        if not metadata['weights_sha256'].startswith('08c60483'):
            raise ValueError('Existing weights have an invalid checksum')
    target = args.output_dir / 'assets.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(metadata, indent=2) + '\n')
    temporary.replace(target)
    print(f'Pinned source ready: {source}', flush=True)
    if weights.exists():
        print(f'Verified weights: {weights}', flush=True)
    else:
        print('Pretrained weights are missing. Get access from https://github.com/facebookresearch/dinov3\n'
              'Then rerun with --weights-file /path/to/official.pth or --weights-url "$DINOV3_WEIGHTS_URL".', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_DIR)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--weights-file', type=Path)
    group.add_argument('--weights-url', help='Authorized URL; not written to logs or metadata')
    args = parser.parse_args()
    if not args.weights_file and not args.weights_url:
        args.weights_url = os.environ.get('DINOV3_WEIGHTS_URL')
    setup(args)


if __name__ == '__main__':
    main()
