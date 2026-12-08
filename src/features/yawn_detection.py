"""Yawning detection with Mouth Aspect Ratio (MAR). ADDITIONAL project feature.

Two clearly separated methods:

  "paper"      vertical / horizontal inner-lip ratio, threshold 0.55 held for >= 5 s.
               Florez et al. (2024) report an MAR threshold written as "55" for 5 s. The scale is
               not defined in the paper, so 0.55 on THIS ratio is only an assumption.
  "six_point"  the earlier prototype: mean of three vertical inner-lip distances over the mouth
               width, threshold 0.60 for 0.8 s.
"""
from __future__ import annotations

import numpy as np

from src.baseline_ear.face_landmarks import (MOUTH_CORNERS_INNER, MOUTH_LOWER_INNER,
                                             MOUTH_UPPER_INNER)
from src.utils.config import YawnConfig


def mar_paper(points_px: np.ndarray) -> float:
    """MAR = |upper-lip(13) - lower-lip(14)| / |left corner(78) - right corner(308)|."""
    p = points_px
    v = np.linalg.norm(p[MOUTH_UPPER_INNER] - p[MOUTH_LOWER_INNER])
    h = np.linalg.norm(p[MOUTH_CORNERS_INNER[0]] - p[MOUTH_CORNERS_INNER[1]])
    return float(v / h) if h > 1e-6 else 0.0


def mar_six_point(points_px: np.ndarray) -> float:
    """Earlier prototype: (|82-87| + |13-14| + |312-317|) / (3 * |78-308|)."""
    p = points_px
    v = (np.linalg.norm(p[82] - p[87]) + np.linalg.norm(p[13] - p[14])
         + np.linalg.norm(p[312] - p[317]))
    h = np.linalg.norm(p[78] - p[308])
    return float(v / (3.0 * h)) if h > 1e-6 else 0.0


class YawnDetector:
    def __init__(self, cfg: YawnConfig | None = None):
        self.cfg = cfg or YawnConfig()
        self._open_since: float | None = None
        self.yawn_count = 0
        self._counted = False

    @property
    def threshold(self):
        return (self.cfg.mar_threshold_paper if self.cfg.method == "paper"
                else self.cfg.mar_threshold_six_point)

    @property
    def duration(self):
        return (self.cfg.duration_paper_s if self.cfg.method == "paper"
                else self.cfg.duration_six_point_s)

    def compute_mar(self, points_px: np.ndarray) -> float:
        return mar_paper(points_px) if self.cfg.method == "paper" else mar_six_point(points_px)

    def update(self, mar: float | None, t: float) -> tuple[bool, float]:
        """Return (yawning_now, seconds the mouth has been open). ``mar=None`` = no face."""
        if mar is None or mar < self.threshold:
            self._open_since = None
            self._counted = False
            return False, 0.0
        if self._open_since is None:
            self._open_since = t
        dur = t - self._open_since
        yawning = dur >= self.duration
        if yawning and not self._counted:
            self.yawn_count += 1
            self._counted = True
        return yawning, dur
