from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts'
SPLITS = ('train', 'val', 'test')


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def manifest():
    return read_json(ART / 'manifest.json')


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def iou(a, b):
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    aa = max(0., a[2] - a[0]) * max(0., a[3] - a[1])
    bb = max(0., b[2] - b[0]) * max(0., b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-12)


def match_predictions(preds, targets, threshold=.5):
    """Score-ordered, one-to-one geometric matching; labels never affect matching."""
    used = set()
    matches = []
    for p in sorted(preds, key=lambda p: p['score'], reverse=True):
        candidates = [(iou(p['box'], g['box']), j) for j, g in enumerate(targets) if j not in used]
        score, j = max(candidates, default=(0., -1))
        if score >= threshold:
            used.add(j)
            matches.append((p, targets[j]))
        else:
            matches.append((p, None))
    return matches, [g for j, g in enumerate(targets) if j not in used]
