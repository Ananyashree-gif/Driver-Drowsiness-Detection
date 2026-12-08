"""Face absence / partial-face detection. ADDITIONAL project feature."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.baseline_ear.face_landmarks import FaceLandmarks
from src.utils.config import PresenceConfig
from src.utils.levels import AlertLevel


@dataclass
class PresenceResult:
    present: bool = True          # a usable, fully visible face
    partial: bool = False
    absent_s: float = 0.0
    level: AlertLevel = AlertLevel.ALERT
    reasons: list = field(default_factory=list)


class FacePresenceMonitor:
    def __init__(self, cfg: PresenceConfig | None = None):
        self.cfg = cfg or PresenceConfig()
        self._bad_since: float | None = None

    def reset(self):
        self._bad_since = None

    def update(self, lm: FaceLandmarks | None, t: float) -> PresenceResult:
        partial = lm is not None and not lm.fully_inside(self.cfg.margin)
        bad = lm is None or partial
        if not bad:
            self._bad_since = None
            return PresenceResult(present=True)
        if self._bad_since is None:
            self._bad_since = t
        d = t - self._bad_since
        what = "Face not detected" if lm is None else "Face partly outside the frame"
        level = AlertLevel.ALERT
        if d >= self.cfg.critical_s:
            level = AlertLevel.CRITICAL
        elif d >= self.cfg.drowsy_s:
            level = AlertLevel.DROWSY
        elif d >= self.cfg.warning_s:
            level = AlertLevel.WARNING
        reasons = [f"{what} ({d:.1f}s)"] if level > AlertLevel.ALERT else []
        return PresenceResult(present=False, partial=partial, absent_s=d, level=level, reasons=reasons)
