"""Download the vendored CLIP ViT-B/32 weights into this project, with SHA-256 verification."""

import argparse
import ast
import hashlib
import tempfile
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def model_url():
    # Read the exact URL expected by the bundled CLIP without importing torch.
    tree = ast.parse((ROOT / "clip" / "clip.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_MODELS" for target in node.targets
        ):
            return ast.literal_eval(node.value)["ViT-B/32"]
    raise RuntimeError("Cannot find ViT-B/32 in the bundled CLIP model registry")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(output_dir):
    url = model_url()
    expected = url.split("/")[-2]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / url.rsplit("/", 1)[-1]
    if target.is_file() and sha256(target) == expected:
        print(f"Verified existing pretrained weights: {target}", flush=True)
        return target
    temporary = None
    try:
        with urllib.request.urlopen(url, timeout=60) as response, tempfile.NamedTemporaryFile(
            mode="wb", dir=output_dir, prefix=".clip-", suffix=".part", delete=False
        ) as stream:
            temporary = Path(stream.name)
            digest = hashlib.sha256()
            downloaded = 0
            next_report = 64 * 1024 * 1024
            total = response.headers.get("Content-Length", "unknown")
            print(f"Downloading ViT-B/32 ({total} bytes) to {target}", flush=True)
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(chunk)
                digest.update(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    print(f"Downloaded {downloaded / 1024 ** 2:.0f} MiB", flush=True)
                    next_report += 64 * 1024 * 1024
        if digest.hexdigest() != expected:
            raise RuntimeError("CLIP SHA-256 mismatch; incomplete/corrupt weights were not installed")
        temporary.replace(target)
        print(f"Verified SHA-256: {expected}\nInstalled: {target}", flush=True)
        return target
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "pretrained" / "clip")
    args = parser.parse_args()
    download(args.output_dir)


if __name__ == "__main__":
    main()
