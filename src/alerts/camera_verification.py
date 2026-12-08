"""Camera verification: after an acknowledgement, require STABLE visual evidence of responsiveness.

PASSED needs, over ``duration_s``: face visible in enough frames, eyes open in enough frames and
no long closure. Unknown eye state (e.g. CNN selected but untrained) counts as NOT open.
"""
from __future__ import annotations

from enum import Enum


class VerifyStatus(Enum):
    IDLE = "Idle"
    IN_PROGRESS = "In progress"
    PASSED = "Passed"
    FAILED = "Failed"


class CameraVerifier:
    def __init__(self, duration_s=5.0, min_face_ratio=0.9, min_open_ratio=0.85,
                 max_closure_s=1.0, min_frames=5):
        self.duration_s, self.min_face_ratio = duration_s, min_face_ratio
        self.min_open_ratio, self.max_closure_s, self.min_frames = min_open_ratio, max_closure_s, min_frames
        self.status = VerifyStatus.IDLE
        self.message = ""

    def start(self, now: float):
        self._t0, self._n, self._face, self._open = now, 0, 0, 0
        self._closed_since = None
        self.status, self.message = VerifyStatus.IN_PROGRESS, "Look at the camera with eyes open"

    def update(self, face_present: bool, eyes_closed: bool | None, now: float) -> VerifyStatus:
        if self.status is not VerifyStatus.IN_PROGRESS:
            return self.status
        self._n += 1
        if face_present:
            self._face += 1
        is_open = face_present and eyes_closed is False
        if is_open:
            self._open += 1
        if face_present and eyes_closed:
            self._closed_since = self._closed_since if self._closed_since is not None else now
            if now - self._closed_since > self.max_closure_s:
                return self._finish(False, "Eyes closed too long")
        else:
            self._closed_since = None
        if now - self._t0 >= self.duration_s:
            face_r, open_r = self._face / self._n, self._open / self._n
            if self._n < self.min_frames:
                return self._finish(False, "Not enough camera frames")
            if face_r < self.min_face_ratio:
                return self._finish(False, f"Face visible only {face_r:.0%} of the time")
            if open_r < self.min_open_ratio:
                return self._finish(False, f"Eyes confirmed open only {open_r:.0%} of the time")
            return self._finish(True, "Driver responsive")
        return self.status

    def _finish(self, ok: bool, msg: str) -> VerifyStatus:
        self.status = VerifyStatus.PASSED if ok else VerifyStatus.FAILED
        self.message = msg
        return self.status

    def reset(self):
        self.status, self.message = VerifyStatus.IDLE, ""
