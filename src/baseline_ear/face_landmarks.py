"""MediaPipe Face Mesh wrapper (shared by BOTH models - it only finds landmarks).

Supports both MediaPipe APIs:
  * legacy ``mp.solutions.face_mesh``  (older mediapipe 0.10.x)
  * new Tasks API ``FaceLandmarker``   (needs models/face_landmarker.task, see README)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.utils.config import project_path

# 468-point Face Mesh indices ---------------------------------------------------
# EAR points ordered p1..p6: [outer corner, upper1, upper2, inner corner, lower2, lower1]
RIGHT_EYE_EAR = [33, 160, 158, 133, 153, 144]
LEFT_EYE_EAR = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE_CORNERS = (33, 133)   # (outer, inner) of the subject's right eye
LEFT_EYE_CORNERS = (362, 263)   # (inner, outer) of the subject's left eye
# Mouth: inner-lip points
MOUTH_CORNERS_INNER = (78, 308)
MOUTH_UPPER_INNER, MOUTH_LOWER_INNER = 13, 14
MOUTH_SIX_POINT = [78, 308, 82, 87, 13, 14, 312, 317]  # corners + 3 vertical pairs

TASK_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")


@dataclass
class FaceLandmarks:
    norm: np.ndarray      # (N, 2) normalised 0..1
    px: np.ndarray        # (N, 2) pixel coordinates
    width: int
    height: int

    def fully_inside(self, margin: float = 0.01) -> bool:
        """False if any landmark is at/over the frame border (face partially outside)."""
        return bool(np.all(self.norm >= margin) and np.all(self.norm <= 1 - margin))


class FaceMeshDetector:
    def __init__(self, model_path: str = "models/face_landmarker.task"):
        import mediapipe as mp  # lazy so unit tests do not need it
        self._mp = mp
        self._legacy = None
        self._task = None
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._legacy = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1, refine_landmarks=False,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
            self.backend = "mediapipe-solutions"
        else:
            from mediapipe.tasks import python as mpt
            from mediapipe.tasks.python import vision
            path = project_path(model_path)
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"Your MediaPipe version has no legacy Face Mesh API. Download the model:\n"
                    f"  {TASK_MODEL_URL}\nand save it as {model_path}")
            opts = vision.FaceLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.IMAGE, num_faces=1)
            self._task = vision.FaceLandmarker.create_from_options(opts)
            self.backend = "mediapipe-tasks"

    def process(self, frame_bgr: np.ndarray) -> FaceLandmarks | None:
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        if self._legacy is not None:
            res = self._legacy.process(rgb)
            if not res.multi_face_landmarks:
                return None
            pts = res.multi_face_landmarks[0].landmark
        else:
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._task.detect(img)
            if not res.face_landmarks:
                return None
            pts = res.face_landmarks[0]
        norm = np.array([[p.x, p.y] for p in pts], dtype=np.float32)
        return FaceLandmarks(norm=norm, px=norm * np.array([w, h], dtype=np.float32), width=w, height=h)

    def close(self):
        if self._legacy is not None:
            self._legacy.close()
        if self._task is not None:
            self._task.close()
