"""Lazy RGB frame loading with the baseline pixel normalization and prompts."""

import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

from frame_manifest import read_manifest


LIVE_PROMPTS = ["Here's a genuine human face.", "This is a live face.", "This represents a real human face."]
CONTENT_PROMPTS = ["This image shows a human face.", "This is the visage of a human.", "This is a man.", "This is a women."]
POSITIONS = ["upper", "lower", "left", "right", "upper left", "upper right", "lower left", "lower right"]
OBJECTS = ["fish", "flower", "airplane", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "paper", "screen", "mask", "monitor"]
PRINT_PROMPTS = ["Here's a photo of a face on paper.", "This paper features a sketched face.", "This is a face depicted on paper.", "A face is illustrated on this paper.", "This paper displays a face."]
REPLAY_PROMPTS = ["This screen displays a face.", "A face appears on this screen.", "Here's a face presented on a screen.", "This screen features a facial image.", "A face is visible on this monitor."]
MASK_PROMPTS = ["Here's a face covered with a mask.", "This is a masked face.", "A face is concealed by a mask here.", "This face is adorned with a mask.", "This depicts a face with a mask on."]


def normalize_array(array):
    minimum, maximum = array.min(), array.max()
    if maximum == minimum:
        return np.zeros_like(array, dtype=np.uint8)
    return ((array - minimum) / (maximum - minimum) * 255).astype(np.uint8)


def load_frame(path):
    # Decode only the requested frame. CLIP subsequently resizes and crops it.
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"))
    return Image.fromarray(normalize_array(array))


def generate_map(region, map_size=32, t=9):
    centers = {
        1: (0.25, 0.5), 2: (0.75, 0.5), 3: (0.5, 0.25), 4: (0.5, 0.75),
        5: (0.25, 0.25), 6: (0.25, 0.75), 7: (0.75, 0.25), 8: (0.75, 0.75),
        9: (0.5, 0.5),
    }
    response = np.zeros((map_size, map_size))
    if region not in centers:
        return response
    y, x = centers[region]
    y = np.clip(y * map_size + np.random.randint(-2, 3), 0, map_size - 1)
    x = np.clip(x * map_size + np.random.randint(-2, 3), 0, map_size - 1)
    response[int(y), int(x)] = 1
    if t in {0, 1, 2}:
        low = {0: 6, 1: 4, 2: 2}[t]
        sigma = (np.random.randint(low, low + 1), np.random.randint(low, low + 1))
    else:
        sigma = (np.random.randint(3, 7), np.random.randint(3, 7))
    response = gaussian_filter(response, sigma=sigma)
    return np.interp(response, (response.min(), response.max()), (0, 255))


class FrameDataset(Dataset):
    def __init__(self, manifest, data_root, preprocess):
        self.root = Path(data_root).resolve()
        self.frames = read_manifest(manifest, self.root)
        self.preprocess = preprocess

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame = self.frames[index]
        return self.preprocess(load_frame(self.root / frame.path)), frame.label, frame.path


class LiveFrameDataset(FrameDataset):
    def __init__(self, manifest, data_root, preprocess, seed=42, return_paths=False):
        super().__init__(manifest, data_root, preprocess)
        self.return_paths = return_paths
        if any(frame.label != 0 for frame in self.frames):
            raise ValueError("Training manifest must contain only live frames (label 0)")
        rng = random.Random(seed)
        self.prompts = []
        for _ in self.frames:
            region, scale = rng.randint(0, 7), rng.randint(0, 2)
            live = rng.choice(LIVE_PROMPTS)
            rng.choice(OBJECTS)  # Preserve the baseline prompt sampling sequence.
            spoof = f"This image illustrates the {POSITIONS[region]} part of the face being occluded by a {rng.choice(OBJECTS)}."
            content = rng.choice(CONTENT_PROMPTS)
            self.prompts.append((live, spoof, content, live + " " + spoof, region, scale))

    def __getitem__(self, index):
        image, _, _ = super().__getitem__(index)
        live, spoof, content, hybrid, region, scale = self.prompts[index]
        sample = (image, live, spoof, content, hybrid, generate_map(region + 1, t=scale))
        return sample + (self.frames[index].path,) if self.return_paths else sample
