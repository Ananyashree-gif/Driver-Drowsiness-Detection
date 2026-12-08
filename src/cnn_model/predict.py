"""Real-time CNN prediction + temporal analysis (MODEL 2 runtime)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.baseline_ear.blink_detection import BlinkDetector
from src.baseline_ear.perclos import Perclos
from src.baseline_ear.rules import classify_eye_drowsiness
from src.cnn_model.model import CLASS_NAMES
from src.cnn_model.model_loader import NOT_TRAINED
from src.cnn_model.preprocessing import extract_both_eyes, preprocess_for_cnn
from src.utils.config import CnnConfig, EarConfig
from src.utils.levels import AlertLevel


class CnnEyeClassifier:
    """Wraps a Keras-like model (anything with ``predict(x, verbose=0)``)."""

    def __init__(self, model):
        self.model = model

    def predict_probs(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """Return (N, 2) array of [p_closed, p_open]. Raises if no model is loaded."""
        if self.model is None:
            raise RuntimeError(NOT_TRAINED)
        if not crops_bgr:
            return np.zeros((0, 2), dtype=np.float32)
        x = np.stack([preprocess_for_cnn(c) for c in crops_bgr])
        probs = np.asarray(self.model.predict(x, verbose=0), dtype=np.float32)
        if probs.shape != (len(crops_bgr), len(CLASS_NAMES)):
            raise ValueError(f"unexpected model output shape {probs.shape}")
        return probs


@dataclass
class CnnResult:
    trained: bool = False
    status: str = NOT_TRAINED
    face_found: bool = False
    p_closed: float = 0.0
    p_open: float = 0.0
    eyes_closed: bool | None = None
    perclos: float = 0.0
    blink_count: int = 0
    closure_s: float = 0.0
    level: AlertLevel = AlertLevel.ALERT
    reasons: list = field(default_factory=list)


class CnnDetector:
    """Per-frame eye state from the CNN, then the SAME temporal rules as the baseline."""

    def __init__(self, classifier: CnnEyeClassifier | None, status: str = NOT_TRAINED,
                 cnn_cfg: CnnConfig | None = None, rule_cfg: EarConfig | None = None):
        self.classifier = classifier
        self.status = status if classifier is None else "READY"
        self.cnn_cfg = cnn_cfg or CnnConfig()
        self.rules = rule_cfg or EarConfig()
        self.blinks = BlinkDetector(self.rules.min_closure_s, self.rules.microsleep_s,
                                    self.rules.long_blink_s, self.rules.blink_window_s)
        self.perclos = Perclos(self.rules.perclos_window_s, self.rules.perclos_min_span_s)

    @property
    def ready(self) -> bool:
        return self.classifier is not None

    def reset_temporal(self):
        self.blinks.reset()
        self.perclos.reset()

    def process(self, frame_bgr, points_px, t: float) -> CnnResult:
        if not self.ready:          # never substitute another algorithm
            return CnnResult(trained=False, status=self.status)
        if points_px is None:
            self.blinks.reset_closure()
            self.perclos.break_sequence()
            return CnnResult(trained=True, status="READY", face_found=False,
                             blink_count=self.blinks.blink_count)
        crops = extract_both_eyes(frame_bgr, points_px, self.cnn_cfg.roi_margin,
                                  self.cnn_cfg.mirror_left_eye)
        if not crops:
            self.blinks.reset_closure()
            return CnnResult(trained=True, status="READY", face_found=True)
        probs = self.classifier.predict_probs(list(crops.values()))
        p_closed, p_open = float(probs[:, 0].mean()), float(probs[:, 1].mean())
        closed = p_closed >= self.cnn_cfg.closed_probability_threshold
        self.blinks.update(closed, t)
        perclos = self.perclos.update(closed, t)
        closure = self.blinks.closure_duration(t)
        level, reasons = classify_eye_drowsiness(
            closure, perclos, self.blinks.blinks_in_window(),
            self.blinks.long_blinks_in_window(), self.rules)
        return CnnResult(True, "READY", True, p_closed, p_open, closed, perclos,
                         self.blinks.blink_count, closure, level, reasons)
