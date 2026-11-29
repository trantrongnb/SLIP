"""Explicit attack cue labels and replay data; never infer a cue from test scores."""

import csv
import json
from pathlib import Path

from dino_data import DinoFrameDataset
from cue_jepa_model import validate_cues


def read_cues(path):
    cues = json.loads(Path(path).read_text())
    validate_cues(cues)
    return cues


class CueFrameDataset(DinoFrameDataset):
    def __init__(self, manifest, data_root, cues, image_size=224, paired_views=True):
        super().__init__(manifest, data_root, image_size, paired_views=paired_views)
        validate_cues(cues)
        indices = {cue['id']: index for index, cue in enumerate(cues)}
        with Path(manifest).open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        self.cue_indices = []
        for row, frame in zip(rows, self.frames):
            cue_id = row.get('cue_id', '')
            if cue_id not in indices or cues[indices[cue_id]]['label'] != frame.label:
                raise ValueError(f'Unknown cue or label mismatch: {frame.path}: {cue_id}')
            if not row.get('domain', '').strip():
                raise ValueError('Cue training manifests require a nonempty domain column')
            self.cue_indices.append(indices[cue_id])
        self.domains = sorted({row['domain'].strip() for row in rows})

    def __getitem__(self, index):
        images, label, path = super().__getitem__(index)
        return images, label, path, self.cue_indices[index]
