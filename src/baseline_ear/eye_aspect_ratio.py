"""Eye Aspect Ratio (EAR) - Soukupova & Cech formulation also used in Magan et al. (2022).

            |p2 - p6| + |p3 - p5|
    EAR = ------------------------
                2 * |p1 - p4|

p1/p4 are the horizontal eye corners, (p2,p6) and (p3,p5) the vertical pairs.
An open eye gives roughly 0.25-0.35; a closed eye falls towards 0.
"""
from __future__ import annotations

import numpy as np

from src.baseline_ear.face_landmarks import LEFT_EYE_EAR, RIGHT_EYE_EAR


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """``eye`` is a (6, 2) array ordered p1..p6."""
    eye = np.asarray(eye, dtype=float)
    if eye.shape != (6, 2):
        raise ValueError("EAR needs exactly 6 (x, y) points")
    vertical = np.linalg.norm(eye[1] - eye[5]) + np.linalg.norm(eye[2] - eye[4])
    horizontal = np.linalg.norm(eye[0] - eye[3])
    if horizontal < 1e-6:
        return 0.0
    return float(vertical / (2.0 * horizontal))


def both_eyes_ear(points_px: np.ndarray) -> tuple[float, float, float]:
    """Return (mean EAR, left EAR, right EAR) from Face Mesh pixel landmarks."""
    right = eye_aspect_ratio(points_px[RIGHT_EYE_EAR])
    left = eye_aspect_ratio(points_px[LEFT_EYE_EAR])
    return (left + right) / 2.0, left, right
