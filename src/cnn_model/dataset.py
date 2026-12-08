"""Eye-image dataset handling: scanning, leakage-free splitting, summaries.

Folder layout (processed data, NOT committed to GitHub):
    data/processed/eyes/open/<group>__<anything>.png
    data/processed/eyes/closed/<group>__<anything>.png

``<group>`` identifies the ORIGINAL source (video / participant / recording session). All images
of one group always land in the same split, so adjacent video frames can never leak from the
training set into the test set. If a file name has no ``__`` the text before the first ``_`` is
used (MRL files such as ``s0001_00012_...png`` therefore group by subject s0001).
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.cnn_model.model import CLASS_NAMES
from src.cnn_model.preprocessing import preprocess_for_cnn

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def group_of(path: Path) -> str:
    stem = Path(path).stem
    if "__" in stem:
        return stem.split("__", 1)[0]
    return stem.split("_", 1)[0]


def scan_eye_dataset(root) -> list[dict]:
    root = Path(root)
    samples = []
    for label in CLASS_NAMES:
        d = root / label
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in IMAGE_EXT:
                samples.append({"path": str(p.relative_to(root)).replace("\\", "/"),
                                "label": label, "group": group_of(p)})
    return samples


def split_by_group(samples: list[dict], ratios=(0.7, 0.15, 0.15), seed: int = 42) -> dict[str, list[dict]]:
    """Assign whole groups to train/val/test, trying to match the requested sample ratios."""
    groups: dict[str, list[dict]] = {}
    for s in samples:
        groups.setdefault(s["group"], []).append(s)
    if len(groups) < 3:
        raise ValueError(f"Need at least 3 distinct groups (videos/participants/sessions) to make "
                         f"train/val/test splits without leakage; found {len(groups)}.")
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    total = len(samples)
    targets = {"train": ratios[0] * total, "val": ratios[1] * total, "test": ratios[2] * total}
    split = {"train": [], "val": [], "test": []}
    # first make sure every split gets one group, then fill by remaining deficit
    for name, key in zip(names[:3], ["test", "val", "train"]):
        split[key] += groups[name]
    for name in names[3:]:
        key = max(targets, key=lambda k: targets[k] - len(split[k]))
        split[key] += groups[name]
    return split


def save_split(split: dict[str, list[dict]], path) -> None:
    out = {k: v for k, v in split.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=1), encoding="utf-8")


def load_split(path) -> dict[str, list[dict]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_no_leakage(split: dict[str, list[dict]]) -> bool:
    seen = {}
    for key, items in split.items():
        for s in items:
            if seen.setdefault(s["group"], key) != key:
                return False
    return True


def summarize(samples: list[dict]) -> dict:
    return {"total": len(samples),
            "per_class": dict(Counter(s["label"] for s in samples)),
            "groups": len({s["group"] for s in samples})}


def summarize_split(split: dict[str, list[dict]]) -> dict:
    return {k: summarize(v) for k, v in split.items()}


def load_arrays(root, samples: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Load + preprocess images -> X (N,64,64,3) float32, y (N,) int (0=closed, 1=open)."""
    xs, ys = [], []
    for s in samples:
        img = cv2.imread(str(Path(root) / s["path"]), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        xs.append(preprocess_for_cnn(img))
        ys.append(CLASS_NAMES.index(s["label"]))
    if not xs:
        return np.zeros((0, 64, 64, 3), np.float32), np.zeros((0,), int)
    return np.stack(xs), np.array(ys)
