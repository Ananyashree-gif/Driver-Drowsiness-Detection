"""Head pose from Face Mesh landmarks + OpenCV solvePnP. ADDITIONAL project feature.

NOT part of Florez et al.'s proposed model. A generic 3-D face model is fitted to six
landmarks; pose is therefore approximate (no per-person model, approximate camera matrix).

Convention returned by ``estimate_pose``:
    pitch  > 0  head tilted DOWN (nodding forward)
    yaw    > 0  head turned to the driver's left (image right)
    roll   > 0  head tilted clockwise in the image
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.utils.config import HeadConfig
from src.utils.levels import AlertLevel

# Generic 3-D model (mm) for: nose tip, chin, right-eye outer, left-eye outer, mouth right, mouth left
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -63.6, -12.5),
    (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0),
    (-28.9, -28.9, -24.1),
    (28.9, -28.9, -24.1),
], dtype=np.float64)
POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]


def camera_matrix(w: int, h: int) -> np.ndarray:
    f = float(w)  # common approximation: focal length ~ image width
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)


def _angles_from_rvec(rvec) -> tuple[float, float, float]:
    rot, _ = cv2.Rodrigues(rvec)
    proj = np.hstack((rot, np.zeros((3, 1))))
    euler = cv2.decomposeProjectionMatrix(proj)[6].flatten()
    pitch, yaw, roll = (float(a) for a in euler)
    # solvePnP gives the face looking "into" the camera, so pitch sits near +-180: wrap it
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    return pitch, yaw, roll


def estimate_pose(points_px: np.ndarray, w: int, h: int) -> tuple[float, float, float] | None:
    img_pts = np.ascontiguousarray(points_px[POSE_LANDMARKS], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(MODEL_POINTS, img_pts, camera_matrix(w, h), np.zeros((4, 1)),
                               flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    pitch, yaw, roll = _angles_from_rvec(rvec)
    return PITCH_SIGN * pitch, YAW_SIGN * yaw, ROLL_SIGN * roll


PITCH_SIGN, YAW_SIGN, ROLL_SIGN = 1.0, -1.0, 1.0   # verified against synthetic projections in tests/test_head_pose.py


@dataclass
class HeadResult:
    available: bool = False
    pitch: float = 0.0     # relative to calibrated neutral pose
    yaw: float = 0.0
    roll: float = 0.0
    status: str = "N/A"
    nodding: bool = False
    head_down: bool = False
    looking_away: bool = False
    odd_orientation: bool = False
    nod_count: int = 0
    level: AlertLevel = AlertLevel.ALERT
    reasons: list = field(default_factory=list)


class HeadPoseMonitor:
    """Smooths the pose and applies temporal rules (nod, head down, looking away)."""

    def __init__(self, cfg: HeadConfig | None = None):
        self.cfg = cfg or HeadConfig()
        self.neutral = None            # (pitch, yaw, roll); set by calibrate() or auto
        self._auto: list = []
        self._sm = None
        self._down_since = None
        self._dip_since = None
        self._away_since = None
        self.nod_count = 0
        self._nod_flash_until = 0.0

    def calibrate(self, pose=None):
        self.neutral = tuple(pose) if pose is not None else None
        self._auto = []
        self._sm = None

    def update(self, pose: tuple[float, float, float] | None, t: float) -> HeadResult:
        c = self.cfg
        if pose is None:
            self._down_since = self._dip_since = self._away_since = None
            return HeadResult()
        # exponential moving average = temporal smoothing against landmark jitter
        if self._sm is None:
            self._sm = np.array(pose)
        else:
            self._sm = c.smoothing * np.array(pose) + (1 - c.smoothing) * self._sm
        if self.neutral is None:                       # auto-neutral: median of the first 30 frames
            self._auto.append(tuple(self._sm))
            if len(self._auto) >= 30:
                self.neutral = tuple(np.median(np.array(self._auto), axis=0))
            return HeadResult(available=True, status="Calibrating neutral pose")
        pitch, yaw, roll = (self._sm - np.array(self.neutral))

        # nod: pitch goes past nod_deg downward and recovers within nod_recover_s
        if pitch >= c.nod_deg:
            if self._dip_since is None:
                self._dip_since = t
        elif self._dip_since is not None:
            if t - self._dip_since <= c.nod_recover_s and pitch < c.nod_deg * 0.5:
                self.nod_count += 1
                self._nod_flash_until = t + 2.0
                self._dip_since = None
            elif t - self._dip_since > c.nod_recover_s:
                self._dip_since = None

        down = pitch >= c.down_deg
        self._down_since = (self._down_since or t) if down else None
        down_s = (t - self._down_since) if self._down_since is not None else 0.0
        head_down = down_s >= c.down_s

        away = abs(yaw) >= c.yaw_deg
        self._away_since = (self._away_since or t) if away else None
        away_s = (t - self._away_since) if self._away_since is not None else 0.0
        looking_away = away_s >= c.look_away_s
        odd = abs(roll) >= c.roll_deg
        nodding = t < self._nod_flash_until

        level, reasons = AlertLevel.ALERT, []
        if head_down:
            level = AlertLevel.DROWSY if down_s >= c.down_drowsy_s else AlertLevel.WARNING
            reasons.append(f"Head down {down_s:.1f}s")
        if nodding:
            level = max(level, AlertLevel.WARNING)
            reasons.append("Head nodding")
        if looking_away:
            level = max(level, AlertLevel.WARNING)
            reasons.append(f"Looking away {away_s:.1f}s")
        if odd:
            level = max(level, AlertLevel.WARNING)
            reasons.append("Unusual head tilt")
        status = ("Head down" if head_down else "Nodding" if nodding else
                  "Looking away" if looking_away else "Tilted" if odd else "Normal")
        return HeadResult(True, float(pitch), float(yaw), float(roll), status, nodding, head_down,
                          looking_away, odd, self.nod_count, level, reasons)
