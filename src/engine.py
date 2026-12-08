"""MonitorEngine: runs both eye models + extra features on each frame (no GUI code here).

Fusion rule: overall level = max(level of the ACTIVE eye model, yawn, head pose, face presence).
If the active model is the CNN but it is not trained, eye-based detection is reported as
UNAVAILABLE - we never quietly use EAR in its place.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.baseline_ear.ear_detector import EarDetector, EarResult
from src.baseline_ear.face_landmarks import (FaceLandmarks, FaceMeshDetector, LEFT_EYE_CONTOUR,
                                             RIGHT_EYE_CONTOUR)
from src.cnn_model.model_loader import NOT_TRAINED
from src.cnn_model.predict import CnnDetector, CnnResult
from src.features.face_presence import FacePresenceMonitor, PresenceResult
from src.features.head_pose import HeadPoseMonitor, HeadResult, estimate_pose
from src.features.yawn_detection import YawnDetector
from src.utils.config import AppConfig
from src.utils.levels import AlertLevel


@dataclass
class EngineOutput:
    t: float = 0.0
    frame: np.ndarray | None = None          # annotated BGR frame
    ear: EarResult = field(default_factory=EarResult)
    cnn: CnnResult = field(default_factory=CnnResult)
    mar: float | None = None
    yawning: bool = False
    yawn_count: int = 0
    head: HeadResult = field(default_factory=HeadResult)
    presence: PresenceResult = field(default_factory=PresenceResult)
    level: AlertLevel = AlertLevel.ALERT
    reasons: list = field(default_factory=list)
    eyes_closed: bool | None = None          # from the ACTIVE model (None = unknown)
    eye_model_available: bool = True
    fps: float = 0.0
    inference_ms: float = 0.0


class MonitorEngine:
    def __init__(self, cfg: AppConfig, cnn_detector: CnnDetector | None = None, face_detector=None):
        self.cfg = cfg
        self.face = face_detector
        self.ear = EarDetector(cfg.ear)
        self.cnn = cnn_detector or CnnDetector(None, NOT_TRAINED, cfg.cnn, cfg.ear)
        self.yawn = YawnDetector(cfg.yawn)
        self.head = HeadPoseMonitor(cfg.head)
        self.presence = FacePresenceMonitor(cfg.presence)
        self.head_enabled = cfg.head.enabled
        self.mar_enabled = cfg.mar_enabled
        self._fps, self._last_t = 0.0, None

    def start_calibration(self):
        self.ear.start_calibration()
        self.head.calibrate(None)       # neutral head pose is re-learned at the same time

    def reset_temporal(self):
        self.ear.reset_temporal()
        self.cnn.reset_temporal()

    def process_frame(self, frame_bgr: np.ndarray, t: float | None = None) -> EngineOutput:
        t = time.time() if t is None else t
        if self.face is None:
            self.face = FaceMeshDetector()
        t0 = time.perf_counter()
        lm = self.face.process(frame_bgr)
        out = self.process_landmarks(lm, t, frame_bgr)
        out.inference_ms = (time.perf_counter() - t0) * 1000
        if self._last_t is not None and t > self._last_t:
            inst = 1.0 / (t - self._last_t)
            self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
        self._last_t = t
        out.fps = self._fps
        if frame_bgr is not None:
            out.frame = self._annotate(frame_bgr.copy(), lm, out)
        return out

    def process_landmarks(self, lm: FaceLandmarks | None, t: float, frame_bgr=None) -> EngineOutput:
        pts = lm.px if lm is not None else None
        out = EngineOutput(t=t)
        out.ear = self.ear.process(pts, t)
        if frame_bgr is not None or pts is None:
            out.cnn = self.cnn.process(frame_bgr, pts, t)
        else:                                    # landmarks only (unit tests): no image to crop
            out.cnn = CnnResult(self.cnn.ready, self.cnn.status)
        out.presence = self.presence.update(lm, t)

        if pts is not None and self.mar_enabled:
            out.mar = self.yawn.compute_mar(pts)
        out.yawning, _ = self.yawn.update(out.mar, t)
        out.yawn_count = self.yawn.yawn_count

        if pts is not None and self.head_enabled:
            pose = estimate_pose(pts, lm.width, lm.height)
            out.head = self.head.update(pose, t)
        else:
            out.head = self.head.update(None, t)

        reasons: list[str] = []
        level = AlertLevel.ALERT
        if self.cfg.active_model == "cnn":
            out.eye_model_available = self.cnn.ready
            eye_level, eye_reasons = (out.cnn.level, out.cnn.reasons) if self.cnn.ready else (AlertLevel.ALERT, [])
            out.eyes_closed = out.cnn.eyes_closed if self.cnn.ready else None
            if not self.cnn.ready:
                reasons.append(self.cnn.status)
        else:
            eye_level, eye_reasons = out.ear.level, out.ear.reasons
            out.eyes_closed = out.ear.eyes_closed
        level = max(level, eye_level); reasons += eye_reasons
        if out.yawning:
            level = max(level, AlertLevel.WARNING); reasons.append("Yawning detected")
        level = max(level, out.head.level); reasons += out.head.reasons
        level = max(level, out.presence.level); reasons += out.presence.reasons
        out.level, out.reasons = level, reasons
        return out

    def _annotate(self, img, lm, out: EngineOutput):
        if lm is not None:
            for idx_list, colour in ((RIGHT_EYE_CONTOUR, (255, 255, 0)), (LEFT_EYE_CONTOUR, (255, 255, 0))):
                poly = lm.px[idx_list].astype(np.int32)
                cv2.polylines(img, [poly], True, colour, 1, cv2.LINE_AA)
            mouth = lm.px[[78, 82, 13, 312, 308, 317, 14, 87]].astype(np.int32)
            cv2.polylines(img, [mouth], True, (255, 0, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(img, "NO FACE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        if not self.cnn.ready:
            cv2.putText(img, "CNN MODEL NOT TRAINED" if self.cnn.status == NOT_TRAINED else self.cnn.status,
                        (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        return img
