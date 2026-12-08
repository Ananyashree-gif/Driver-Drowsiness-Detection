"""Eye ROI extraction + CNN input preparation (MODEL 2).

Florez et al. (2024) crop the eyes using MediaPipe Face Mesh and correct the ROI before the
CNN. The paper does not give every detail, so OUR interpretation is:
  1. centre the ROI on the midpoint of the two eye corners,
  2. rotate it so the eye-corner line is horizontal (tilt correction),
  3. take a square window whose side = corner distance * roi_margin (keeps aspect ratio),
  4. resize to 64 x 64, convert BGR->RGB, scale to 0..1.
Left eyes are optionally mirrored so both eyes look alike to the network.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from src.baseline_ear.face_landmarks import LEFT_EYE_CORNERS, RIGHT_EYE_CORNERS

INPUT_SIZE = 64


def extract_eye_roi(frame_bgr: np.ndarray, corner_a: np.ndarray, corner_b: np.ndarray,
                    margin: float = 1.6, size: int = INPUT_SIZE) -> np.ndarray | None:
    """Return a tilt-corrected ``size x size`` BGR crop around the eye, or None if degenerate."""
    a = np.asarray(corner_a, dtype=float)
    b = np.asarray(corner_b, dtype=float)
    dist = float(np.linalg.norm(b - a))
    if dist < 4:                     # eye too small / landmarks invalid
        return None
    centre = (a + b) / 2.0
    angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    side = dist * margin
    # cv2: positive angle rotates the image counter-clockwise, which levels a clockwise-tilted eye
    m = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), angle, size / side)
    m[0, 2] += size / 2 - centre[0]
    m[1, 2] += size / 2 - centre[1]
    return cv2.warpAffine(frame_bgr, m, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def extract_both_eyes(frame_bgr: np.ndarray, points_px: np.ndarray, margin: float = 1.6,
                      mirror_left: bool = True) -> dict[str, np.ndarray]:
    """{'right': crop, 'left': crop} (entries missing if a crop failed)."""
    out = {}
    r = extract_eye_roi(frame_bgr, points_px[RIGHT_EYE_CORNERS[0]], points_px[RIGHT_EYE_CORNERS[1]], margin)
    # left-eye corners are ordered (inner, outer) so that the corner line points the same way
    l = extract_eye_roi(frame_bgr, points_px[LEFT_EYE_CORNERS[0]], points_px[LEFT_EYE_CORNERS[1]], margin)
    if r is not None:
        out["right"] = r
    if l is not None:
        out["left"] = cv2.flip(l, 1) if mirror_left else l
    return out


def preprocess_for_cnn(crop_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 crop -> float32 (64, 64, 3) RGB in [0, 1]."""
    if crop_bgr is None or crop_bgr.size == 0:
        raise ValueError("empty eye image")
    if crop_bgr.ndim == 2:
        crop_bgr = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)   # MRL images are greyscale
    if crop_bgr.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
        crop_bgr = cv2.resize(crop_bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0
