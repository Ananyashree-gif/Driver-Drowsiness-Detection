"""Extract frames from videos (NITYMED, YawDD, UTA-RLDD, own recordings).

    python tools/extract_frames.py --video data/raw/nitymed/clip01.mp4 --every 5

Frames go to data/processed/frames/<video_stem>/ named <video_stem>__<frame>.jpg so the video
name is the split group.
"""
import argparse, sys
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import project_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="video file or folder of videos")
    ap.add_argument("--every", type=int, default=5, help="keep every Nth frame")
    ap.add_argument("--dst", default="data/processed/frames")
    a = ap.parse_args()
    src = project_path(a.video)
    vids = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})
    if not vids:
        print(f"No videos found at {src}"); return 1
    for v in vids:
        out = project_path(a.dst) / v.stem
        out.mkdir(parents=True, exist_ok=True)
        cap, i, n = cv2.VideoCapture(str(v)), 0, 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % a.every == 0:
                cv2.imwrite(str(out / f"{v.stem}__{i:06d}.jpg"), f); n += 1
            i += 1
        cap.release()
        print(f"{v.name}: {n} frames -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
