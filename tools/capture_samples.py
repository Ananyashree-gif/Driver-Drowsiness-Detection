"""Capture extra webcam eye samples for the team's own dataset.

    python tools/capture_samples.py --session alice_01

Keys: o = save OPEN-eye crops while held, c = save CLOSED-eye crops while held, q = quit.
Hold the key while the eyes are in that state. The session name is the split group - use a
different session name per person/recording so train/test never share a session.
"""
import argparse, sys, time
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baseline_ear.face_landmarks import FaceMeshDetector
from src.cnn_model.preprocessing import extract_both_eyes
from src.utils.config import CnnConfig, load_config, project_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    a = ap.parse_args()
    cfg = load_config()
    cap = cv2.VideoCapture(cfg.camera_index)
    if not cap.isOpened():
        print("Webcam not available"); return 1
    det, ccfg, n = FaceMeshDetector(), CnnConfig(), {"open": 0, "closed": 0}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k = cv2.waitKey(1) & 0xFF
        label = "open" if k == ord("o") else "closed" if k == ord("c") else None
        lm = det.process(frame)
        if label and lm is not None:
            d = project_path("data/processed/eyes") / label
            d.mkdir(parents=True, exist_ok=True)
            for side, crop in extract_both_eyes(frame, lm.px, ccfg.roi_margin, ccfg.mirror_left_eye).items():
                cv2.imwrite(str(d / f"{a.session}__{int(time.time()*1000)}_{side}.png"), crop); n[label] += 1
        cv2.putText(frame, f"open:{n['open']} closed:{n['closed']}  (hold o / c, q quits)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("capture", frame)
        if k == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()
    print("Saved:", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
