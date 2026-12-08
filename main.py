"""Entry point.  Run from the project root:

    python main.py            # dashboard (Tkinter)
    python main.py --cli      # minimal OpenCV window (quick EAR/webcam test, no Tkinter)
    python main.py --check    # hardware diagnostic
"""
import argparse
import sys

DISCLAIMER = ("This application is an academic driver-monitoring prototype for demonstration and "
              "research purposes only. It is not a certified vehicle safety system and must not be "
              "relied upon while driving.")


def run_cli() -> int:
    import time
    import cv2
    from src.engine import MonitorEngine
    from src.cnn_model.model_loader import load_cnn
    from src.cnn_model.predict import CnnDetector, CnnEyeClassifier
    from src.utils.config import load_config
    cfg = load_config()
    res = load_cnn(cfg.cnn)
    det = CnnDetector(CnnEyeClassifier(res.model) if res.ready else None, res.status, cfg.cnn, cfg.ear)
    eng = MonitorEngine(cfg, det)
    cap = cv2.VideoCapture(cfg.camera_index)
    if not cap.isOpened():
        print("Webcam not available"); return 1
    print(DISCLAIMER, "\nKeys: c = calibrate open-eye EAR, q = quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        o = eng.process_frame(frame, time.time())
        img = o.frame
        lines = [f"{o.level.name}  EAR {o.ear.ear:.2f}/{o.ear.threshold:.2f}  MAR {o.mar or 0:.2f}",
                 f"PERCLOS {o.ear.perclos:.0%}  blinks {o.ear.blink_count}  head {o.head.status}  FPS {o.fps:.0f}"
                 + ("  [calibrating]" if o.ear.calibrating else "")] + o.reasons[:2]
        for i, s in enumerate(lines):
            cv2.putText(img, s, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.imshow("Driver monitor (CLI)", img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            eng.start_calibration()
    cap.release(); cv2.destroyAllWindows()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        from tools.hardware_check import main as hc
        sys.argv = [sys.argv[0]]
        return hc()
    if a.cli:
        return run_cli()
    from src.dashboard.app import run
    return run()


if __name__ == "__main__":
    sys.exit(main())
