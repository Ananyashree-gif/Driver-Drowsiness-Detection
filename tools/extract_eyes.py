"""Cut eye ROIs out of full-face frames using MediaPipe Face Mesh (paper-style ROI extraction).

    python tools/extract_eyes.py --frames data/processed/frames/clip01 --label closed
    python tools/extract_eyes.py --frames data/processed/frames/clip01          # unlabeled

With --label the crops go straight to data/processed/eyes/<label>/; without it they go to
data/processed/eyes_unlabeled/ for the manual labelling tool.
"""
import argparse, sys
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baseline_ear.face_landmarks import FaceMeshDetector
from src.cnn_model.preprocessing import extract_both_eyes
from src.utils.config import CnnConfig, project_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--label", choices=["open", "closed"])
    ap.add_argument("--group", help="override group name (default: taken from file name)")
    a = ap.parse_args()
    src = project_path(a.frames)
    dst = project_path("data/processed/eyes") / a.label if a.label else project_path("data/processed/eyes_unlabeled")
    dst.mkdir(parents=True, exist_ok=True)
    det, cfg, n, skipped = FaceMeshDetector(), CnnConfig(), 0, 0
    for p in sorted(src.rglob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        img = cv2.imread(str(p))
        lm = det.process(img) if img is not None else None
        if lm is None:
            skipped += 1; continue
        group = a.group or (p.stem.split("__")[0] if "__" in p.stem else p.parent.name)
        for side, crop in extract_both_eyes(img, lm.px, cfg.roi_margin, cfg.mirror_left_eye).items():
            cv2.imwrite(str(dst / f"{group}__{p.stem}_{side}.png"), crop); n += 1
    print(f"Saved {n} eye crops to {dst}; {skipped} frames without a face.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
