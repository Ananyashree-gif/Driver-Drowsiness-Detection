"""MODEL 1 - traditional computer-vision baseline (EAR + PERCLOS + temporal rules).

No CNN output is used anywhere in this file.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.baseline_ear.blink_detection import BlinkDetector
from src.baseline_ear.eye_aspect_ratio import both_eyes_ear
from src.baseline_ear.perclos import Perclos
from src.baseline_ear.rules import classify_eye_drowsiness
from src.utils.config import EarConfig
from src.utils.levels import AlertLevel


@dataclass
class EarResult:
    face_found: bool = False
    ear: float = 0.0
    left_ear: float = 0.0
    right_ear: float = 0.0
    threshold: float = 0.20
    eyes_closed: bool | None = None     # None when no face
    perclos: float = 0.0
    blink_count: int = 0
    microsleep_count: int = 0
    closure_s: float = 0.0
    level: AlertLevel = AlertLevel.ALERT
    reasons: list = field(default_factory=list)
    calibrating: bool = False
    calibrated: bool = False


class EarDetector:
    def __init__(self, cfg: EarConfig | None = None):
        self.cfg = cfg or EarConfig()
        self.threshold = self.cfg.ear_threshold_default
        self.calibrated = False
        self._calib_start: float | None = None
        self._calib_samples: list[float] = []
        self.blinks = BlinkDetector(self.cfg.min_closure_s, self.cfg.microsleep_s,
                                    self.cfg.long_blink_s, self.cfg.blink_window_s)
        self.perclos = Perclos(self.cfg.perclos_window_s, self.cfg.perclos_min_span_s)

    # ---- calibration -------------------------------------------------------------
    def start_calibration(self):
        """Driver keeps eyes naturally open (blinking is fine) for calibration_seconds."""
        self._calib_start = None
        self._calib_samples = []
        self._calibrating = True

    @property
    def calibrating(self) -> bool:
        return getattr(self, "_calibrating", False)

    def _finish_calibration(self):
        self._calibrating = False
        if len(self._calib_samples) >= 10:
            # 70th percentile ignores the (low) EAR values recorded during blinks
            open_ear = float(np.percentile(self._calib_samples, 70))
            self.threshold = float(np.clip(open_ear * self.cfg.calibration_ratio, 0.10, 0.30))
            self.calibrated = True

    def reset_temporal(self):
        """Clear history (used after the alert system clears an alarm)."""
        self.blinks.reset()
        self.perclos.reset()

    # ---- per frame -----------------------------------------------------------------
    def process(self, points_px: np.ndarray | None, t: float) -> EarResult:
        if points_px is None:
            self.blinks.reset_closure()
            self.perclos.break_sequence()
            return EarResult(threshold=self.threshold, calibrating=self.calibrating,
                             calibrated=self.calibrated, blink_count=self.blinks.blink_count,
                             microsleep_count=self.blinks.microsleep_count)
        ear, left, right = both_eyes_ear(points_px)

        if self.calibrating:
            if self._calib_start is None:
                self._calib_start = t
            self._calib_samples.append(ear)
            if t - self._calib_start >= self.cfg.calibration_seconds:
                self._finish_calibration()

        closed = ear < self.threshold
        self.blinks.update(closed, t)
        perclos = self.perclos.update(closed, t)
        closure = self.blinks.closure_duration(t)
        level, reasons = classify_eye_drowsiness(
            closure, perclos, self.blinks.blinks_in_window(),
            self.blinks.long_blinks_in_window(), self.cfg)
        return EarResult(True, ear, left, right, self.threshold, closed, perclos,
                         self.blinks.blink_count, self.blinks.microsleep_count, closure,
                         level, reasons, self.calibrating, self.calibrated)
