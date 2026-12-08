"""Simple manual labelling tool for eye crops.

    python tools/label_tool.py

Shows each image in data/processed/eyes_unlabeled/. Keys:  o = open   c = closed   s = skip   q = quit
Labelled images are MOVED into data/processed/eyes/open or /closed.
"""
import shutil, sys
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import project_path


def main():
    src, dst = project_path("data/processed/eyes_unlabeled"), project_path("data/processed/eyes")
    files = sorted(src.glob("*.png")) if src.exists() else []
    if not files:
        print(f"Nothing to label in {src}"); return 1
    for i, p in enumerate(files):
        img = cv2.resize(cv2.imread(str(p)), (256, 256), interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, f"{i+1}/{len(files)}  o=open c=closed s=skip q=quit", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.imshow("label", img)
        k = cv2.waitKey(0) & 0xFF
        if k == ord("q"):
            break
        if k in (ord("o"), ord("c")):
            label = "open" if k == ord("o") else "closed"
            (dst / label).mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dst / label / p.name))
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
