"""Compare MODEL 1 (EAR) and MODEL 2 (CNN) on the SAME labelled frames.

    python -m src.evaluation.compare_models --labels data/processed/eval_frames/labels.csv

labels.csv columns:  image_path,label,group[,split]      (label = open | closed)
 * image_path is relative to the CSV's folder; images are FULL-FACE frames.
 * If a ``split`` column exists only rows with split == test are used.
 * Frames where no face is found are excluded for BOTH models (and counted), so the comparison
   uses identical samples. Use frames from recordings that were NOT used to train the CNN.

This measures EYE-STATE classification only (positive class = closed). Whole-system drowsiness
detection is evaluated separately with ``--system-videos`` (clip-level, see docs/methodology.md).
Nothing is estimated: a missing model/dataset yields "Evaluation not available".
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.evaluation.metrics import classification_metrics, confusion_matrix, plot_confusion_matrix
from src.utils.config import load_config, project_path

NA = "Evaluation not available"


def compare_predictions(y_true, preds: dict[str, np.ndarray | None], times_ms: dict[str, float]) -> list[dict]:
    """One row per model; models with ``None`` predictions are reported as not available."""
    rows = []
    for name, yp in preds.items():
        if yp is None:
            rows.append({"model": name, "status": NA})
            continue
        m = classification_metrics(y_true, yp)
        ms = times_ms.get(name, float("nan"))
        rows.append({"model": name, "status": "ok", **m, "inference_ms": ms,
                     "fps": 1000.0 / ms if ms and ms == ms and ms > 0 else float("nan")})
    return rows


def write_reports(rows: list[dict], y_true, preds, out_dir: Path, notes: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["model", "status", "n", "accuracy", "precision", "recall", "f1", "tn", "fp", "fn", "tp",
            "inference_ms", "fps"]
    with open(out_dir / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", restval="")
        w.writeheader(); w.writerows(rows)
    lines = ["# Eye-state model comparison (positive class = closed)", "",
             "Measured on held-out labelled frames; values are real measurements, not estimates.", ""]
    lines += ["| Model | Status | N | Accuracy | Precision | Recall | F1 | ms/frame | FPS |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] != "ok":
            lines.append(f"| {r['model']} | {r['status']} | | | | | | | |")
        else:
            lines.append(f"| {r['model']} | ok | {r['n']} | {r['accuracy']:.3f} | {r['precision']:.3f} | "
                         f"{r['recall']:.3f} | {r['f1']:.3f} | {r['inference_ms']:.2f} | {r['fps']:.1f} |")
        if r["status"] == "ok":
            plot_confusion_matrix(confusion_matrix(y_true, preds[r["model"]]), ["open", "closed"],
                                  f"{r['model']} (n={r['n']})", out_dir / f"confusion_{r['model'].lower()}.png")
    lines += ["", "## Notes", *[f"- {n}" for n in notes]]
    text = "\n".join(lines) + "\n"
    (out_dir / "metrics_summary.md").write_text(text, encoding="utf-8")
    (out_dir / "model_comparison_report.md").write_text(
        text + "\nThis report compares EYE-STATE classification only. Training accuracy is never "
        "compared against test accuracy. Whole-system detection is reported separately.\n",
        encoding="utf-8")


def read_labels(csv_path: Path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    if rows and "split" in rows[0]:
        rows = [r for r in rows if r["split"].strip().lower() == "test"]
    return rows


def run_eye_state(labels_csv: Path, out_dir: Path) -> int:
    from src.baseline_ear.eye_aspect_ratio import both_eyes_ear
    from src.baseline_ear.face_landmarks import FaceMeshDetector
    from src.cnn_model.model_loader import load_cnn
    from src.cnn_model.predict import CnnEyeClassifier
    from src.cnn_model.preprocessing import extract_both_eyes

    cfg = load_config()
    if not labels_csv.exists():
        print(NA, f"(labels file not found: {labels_csv})"); return 1
    rows = read_labels(labels_csv)
    if not rows:
        print(NA, "(no labelled test rows)"); return 1
    cnn = load_cnn(cfg.cnn)
    clf = CnnEyeClassifier(cnn.model) if cnn.ready else None
    det = FaceMeshDetector()
    y, p_ear, p_cnn, t_ear, t_cnn, no_face = [], [], [], [], [], 0
    for r in rows:
        img = cv2.imread(str(labels_csv.parent / r["image_path"]))
        if img is None:
            continue
        t0 = time.perf_counter(); lm = det.process(img)
        t_lm = time.perf_counter() - t0
        if lm is None:
            no_face += 1; continue
        t0 = time.perf_counter()
        ear = both_eyes_ear(lm.px)[0]
        t_ear.append((time.perf_counter() - t0 + t_lm) * 1000)
        y.append(1 if r["label"].strip().lower() == "closed" else 0)
        p_ear.append(int(ear < cfg.ear.ear_threshold_default))
        if clf:
            t0 = time.perf_counter()
            crops = extract_both_eyes(img, lm.px, cfg.cnn.roi_margin, cfg.cnn.mirror_left_eye)
            pr = clf.predict_probs(list(crops.values())) if crops else None
            t_cnn.append((time.perf_counter() - t0 + t_lm) * 1000)
            p_cnn.append(int(pr[:, 0].mean() >= cfg.cnn.closed_probability_threshold) if pr is not None else 0)
    if not y:
        print(NA, "(no usable frames)"); return 1
    y = np.array(y)
    preds = {"EAR": np.array(p_ear), "CNN": np.array(p_cnn) if clf else None}
    times = {"EAR": float(np.mean(t_ear)), "CNN": float(np.mean(t_cnn)) if t_cnn else float("nan")}
    notes = [f"{len(y)} frames evaluated, {no_face} frames excluded (no face found) for both models.",
             f"EAR uses the FIXED default threshold {cfg.ear.ear_threshold_default} (no per-driver calibration).",
             "inference_ms includes Face Mesh landmark extraction for both models."]
    if not clf:
        notes.append(f"CNN: {cnn.status}. {NA}.")
    rows_out = compare_predictions(y, preds, times)
    write_reports(rows_out, y, preds, out_dir, notes)
    print(f"Reports written to {out_dir}")
    return 0


def run_system(videos_csv: Path, out_dir: Path) -> int:
    """Clip-level whole-system test. videos.csv: video_path,label (drowsy|alert). Eye-model levels only."""
    from src.cnn_model.model_loader import load_cnn
    from src.cnn_model.predict import CnnDetector, CnnEyeClassifier
    from src.engine import MonitorEngine
    from src.utils.levels import AlertLevel

    cfg = load_config()
    if not videos_csv.exists():
        print(NA, f"(not found: {videos_csv})"); return 1
    cnn = load_cnn(cfg.cnn)
    y, p_ear, p_cnn = [], [], []
    for r in csv.DictReader(open(videos_csv, encoding="utf-8")):
        cap = cv2.VideoCapture(str(videos_csv.parent / r["video_path"]))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        det = CnnDetector(CnnEyeClassifier(cnn.model) if cnn.ready else None, cnn.status, cfg.cnn, cfg.ear)
        eng = MonitorEngine(cfg, det)
        i, max_ear, max_cnn = 0, 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            o = eng.process_frame(frame, i / fps); i += 1
            max_ear = max(max_ear, int(o.ear.level)); max_cnn = max(max_cnn, int(o.cnn.level))
        cap.release()
        y.append(1 if r["label"].strip().lower() == "drowsy" else 0)
        p_ear.append(int(max_ear >= AlertLevel.DROWSY)); p_cnn.append(int(max_cnn >= AlertLevel.DROWSY))
    if not y:
        print(NA); return 1
    preds = {"EAR": np.array(p_ear), "CNN": np.array(p_cnn) if cnn.ready else None}
    rows = compare_predictions(np.array(y), preds, {})
    write_reports(rows, np.array(y), preds, out_dir / "system",
                  ["Clip-level: a clip is predicted drowsy if the model's eye-based level reached DROWSY.",
                   "Inference time/FPS not measured in this mode."])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="data/processed/eval_frames/labels.csv")
    ap.add_argument("--system-videos", default=None)
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)
    out = project_path(a.out)
    if a.system_videos:
        return run_system(project_path(a.system_videos), out)
    return run_eye_state(project_path(a.labels), out)


if __name__ == "__main__":
    sys.exit(main())
