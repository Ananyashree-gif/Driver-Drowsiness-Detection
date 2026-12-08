"""Blink / prolonged-closure detection from a per-frame boolean "eyes closed" signal.

The detector is deliberately model-agnostic (it only sees True/False + a timestamp), so the
EAR baseline and the CNN pipeline can both reuse the same temporal rules. It never looks at
EAR values or CNN probabilities itself.

Closure categories (durations measured on the closed->open transition):
    < min_closure_s            noise, ignored
    min_closure_s .. microsleep_s   normal blink (0.3 s+ is also counted as a "long blink")
    >= microsleep_s            microsleep (Magan et al.: > 500 ms)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass
class ClosureEvent:
    kind: str          # "blink" or "microsleep"
    start: float
    duration: float


class BlinkDetector:
    def __init__(self, min_closure_s=0.08, microsleep_s=0.5, long_blink_s=0.3, window_s=30.0):
        self.min_closure_s = min_closure_s
        self.microsleep_s = microsleep_s
        self.long_blink_s = long_blink_s
        self.window_s = window_s
        self.reset()

    def reset(self):
        self._closed_since: float | None = None
        self._last_t: float = 0.0
        self.blink_count = 0
        self.microsleep_count = 0
        self._blinks: deque = deque()   # (end_time, duration)

    def reset_closure(self):
        """Call when the face is lost: an unseen eye must not count as a closed eye."""
        self._closed_since = None

    def update(self, closed: bool, t: float) -> ClosureEvent | None:
        self._last_t = t
        event = None
        if closed:
            if self._closed_since is None:
                self._closed_since = t
        elif self._closed_since is not None:
            dur = t - self._closed_since
            start = self._closed_since
            self._closed_since = None
            if dur >= self.microsleep_s:
                self.microsleep_count += 1
                event = ClosureEvent("microsleep", start, dur)
            elif dur >= self.min_closure_s:
                self.blink_count += 1
                self._blinks.append((t, dur))
                event = ClosureEvent("blink", start, dur)
        self._prune(t)
        return event

    def _prune(self, t):
        while self._blinks and t - self._blinks[0][0] > self.window_s:
            self._blinks.popleft()

    def closure_duration(self, t: float | None = None) -> float:
        """How long the eyes have been continuously closed right now (0 if open)."""
        if self._closed_since is None:
            return 0.0
        return (self._last_t if t is None else t) - self._closed_since

    @property
    def microsleep_in_progress(self) -> bool:
        return self.closure_duration() >= self.microsleep_s

    def blinks_in_window(self) -> int:
        return len(self._blinks)

    def long_blinks_in_window(self) -> int:
        return sum(1 for _, d in self._blinks if d >= self.long_blink_s)
