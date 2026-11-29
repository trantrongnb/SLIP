"""Raw RGB frames, optional face boxes, and deterministic DINO preprocessing."""

import csv
from pathlib import Path

from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from frame_manifest import read_manifest
from experiment_utils import file_digest


class DinoFrameDataset:
    """Boxes are normalized x0,y0,x1,y1 in original images; no detector is implied."""
    def __init__(self, manifest, data_root, image_size=224, face_boxes=None, paired_views=False):
        self.root = Path(data_root).resolve()
        self.paired_views = paired_views
        # Photometric views preserve patch correspondence; no random geometry.
        self.view_transform = transforms.ColorJitter(brightness=.1, contrast=.1, saturation=.05)
        self.frames = read_manifest(manifest, self.root)
        self.boxes = None
        if face_boxes is not None:
            self.boxes = {}
            with Path(face_boxes).open(newline='', encoding='utf-8') as stream:
                reader = csv.DictReader(stream)
                if not {'path', 'x0', 'y0', 'x1', 'y1'}.issubset(reader.fieldnames or []):
                    raise ValueError('Face boxes CSV requires path,x0,y0,x1,y1')
                for row in reader:
                    key = Path(row['path']).as_posix()
                    box = tuple(float(row[name]) for name in ['x0', 'y0', 'x1', 'y1'])
                    x0, y0, x1, y1 = box
                    if key in self.boxes or not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                        raise ValueError(f'Invalid or duplicate face box: {key}')
                    self.boxes[key] = box
            missing = [frame.path for frame in self.frames if frame.path not in self.boxes]
            if missing:
                raise ValueError(f'Missing face box: {missing[0]}')
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame = self.frames[index]
        with Image.open(self.root / frame.path) as raw:
            image = raw.convert('RGB')
        if self.boxes is not None:
            width, height = image.size
            x0, y0, x1, y1 = self.boxes[frame.path]
            image = image.crop((int(x0 * width), int(y0 * height),
                                max(int(x0 * width) + 1, round(x1 * width)),
                                max(int(y0 * height) + 1, round(y1 * height))))
        if self.paired_views:
            views = torch.stack([self.transform(self.view_transform(image)) for _ in range(2)])
            return views, frame.label, frame.path
        return self.transform(image), frame.label, frame.path


def preprocessing_config(image_size, face_boxes):
    return {
        'image_size': image_size, 'rgb': True, 'resize': 'square bicubic',
        'normalization': 'ImageNet mean/std; no per-image min-max',
        'roi': 'face-box crop' if face_boxes else 'full frame (no face localization)',
        'face_boxes_sha256': file_digest(face_boxes) if face_boxes else None,
    }
