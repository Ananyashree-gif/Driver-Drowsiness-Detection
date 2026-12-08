"""Organise the MRL Eye Dataset into data/processed/eyes/{open,closed}.

    python tools/prepare_mrl.py --src data/raw/mrl_eye_dataset

MRL file names: <subject>_<image>_<gender>_<glasses>_<eyeState>_<reflections>_<lighting>_<sensor>.png
eyeState: 0 = closed, 1 = open. Files are copied (raw data untouched) as ``<subject>__<name>.png``
so the subject becomes the split group (no leakage across subjects).
"""
import argparse, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import project_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", default="data/processed/eyes")
    ap.add_argument("--limit-per-class", type=int, default=0, help="0 = no limit")
    a = ap.parse_args()
    src, dst = project_path(a.src), project_path(a.dst)
    if not src.exists():
        print(f"MRL dataset not found at {src}. Download it first and place it under data/raw/."); return 1
    counts = {"open": 0, "closed": 0}
    for p in sorted(src.rglob("*.png")):
        parts = p.stem.split("_")
        if len(parts) < 5 or parts[4] not in ("0", "1"):
            continue
        label = "open" if parts[4] == "1" else "closed"
        if a.limit_per_class and counts[label] >= a.limit_per_class:
            continue
        (dst / label).mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst / label / f"{parts[0]}__{p.name}")
        counts[label] += 1
    print("Copied:", counts)
    return 0 if sum(counts.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
