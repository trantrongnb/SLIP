"""Install the pinned DINOv3 source required for the Lightly Tiny backbone."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request
from urllib.error import HTTPError

COMMIT = '6876159a11b4df116f30f667f8c9888617df0751'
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
    print(f'Pinned source ready: {source}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    setup(args)


if __name__ == '__main__':
    main()
