# Methodology

## Pipeline
webcam frame -> MediaPipe Face Mesh landmarks (shared) -> two independent eye-state models ->
shared temporal rules -> fusion with yawn / head pose / face presence -> alert manager.

## Model 1 - EAR baseline (`src/baseline_ear`)
1. EAR from the six landmarks per eye (formula in `eye_aspect_ratio.py`), averaged over both eyes.
2. closed = EAR < threshold (default 0.20; or calibrated: 0.75 x 70th-percentile open-eye EAR, clamped 0.10-0.30).
3. Blink detector (closure 0.08-0.5 s = blink, >= 0.5 s = microsleep), PERCLOS over a sliding window
   (time-weighted, needs >= 5 s of data), blink-rate and long-blink counters.
4. `rules.py` maps closure length / PERCLOS / blink statistics to ALERT, WARNING, DROWSY, CRITICAL.
No CNN output is used anywhere in this package.

## Model 2 - CNN (`src/cnn_model`)
1. ROI: eye-corner midpoint, tilt-corrected, square window 1.6 x corner distance, 64x64, RGB, /255
   (our interpretation of the paper's ROI correction; left eye mirrored).
2. DD-AI-style CNN, assumptions listed in `model.py` / `ARCHITECTURE_ASSUMPTIONS`.
3. Training (`train.py`): group-wise split (video/participant/session), saved to
   `data/processed/eyes_split.json`; class-weighted Adam training, light augmentation, early stopping on the
   validation split; the test metrics written to `models/cnn_eye_meta.json` come from held-out groups.
4. Runtime: per-frame closed probability (mean of both eyes) -> the same blink/PERCLOS/rule code as Model 1.

## Alert system
Escalation is immediate; WARNING auto-recovers; DROWSY/CRITICAL are latched. Voice YES/NO or the
manual button = acknowledgement -> alarm silenced, 5 s camera verification (face visible >= 90 %,
eyes confirmed open >= 85 %, no closure > 1 s). Only a passed verification clears the alert. Unanswered
DROWSY -> CRITICAL after 20 s; unanswered CRITICAL -> simulated emergency message after 20 s.

## Evaluation (keep these separate)
* **Eye-state classification**: labelled full-face frames from held-out recordings, both models on the same
  frames (frames without a detected face are excluded for both). Accuracy, precision, recall, F1, confusion
  matrix, ms/frame and FPS (both include landmark extraction). Positive class = closed.
* **Whole-system detection**: clip-level (`--system-videos`), a clip is "drowsy" if the model's eye-based
  level reached DROWSY. Needs videos labelled drowsy/alert by the team.
* CNN training/validation accuracy is never compared with EAR test accuracy.
* EAR's accuracy depends on the threshold; the evaluation uses the fixed default 0.20 (document this, and
  consider also reporting a calibrated threshold if you collect per-subject calibration frames).
