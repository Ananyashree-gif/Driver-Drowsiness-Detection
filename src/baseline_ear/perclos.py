"""PERCLOS = fraction of time the eyes are closed inside a sliding time window.

Bajaj et al. (2023) and many earlier papers use PERCLOS as the main behavioural indicator.
Here each sample's state is weighted by the time until the next sample, so a variable frame
rate does not distort the result. Gaps longer than ``max_gap_s`` (e.g. face lost) are ignored.
"""
from __future__ import annotations

from collections import deque


class Perclos:
    def __init__(self, window_s: float = 30.0, min_span_s: float = 5.0, max_gap_s: float = 0.5):
        self.window_s = window_s
        self.min_span_s = min_span_s
        self.max_gap_s = max_gap_s
        self._samples: deque = deque()   # (t, closed)

    def reset(self):
        self._samples.clear()

    def break_sequence(self):
        """Face lost: stop bridging the gap between the samples before and after."""
        self._samples.append((None, None))

    def update(self, closed: bool, t: float) -> float:
        self._samples.append((t, bool(closed)))
        while self._samples:
            ts = self._samples[0][0]
            if ts is None or t - ts > self.window_s:
                self._samples.popleft()
            else:
                break
        return self.value()

    def value(self) -> float:
        closed_time = total = 0.0
        prev = None
        for t, c in self._samples:
            if t is None:
                prev = None
                continue
            if prev is not None:
                dt = t - prev[0]
                if 0 < dt <= self.max_gap_s:
                    total += dt
                    if prev[1]:
                        closed_time += dt
            prev = (t, c)
        if total < self.min_span_s:
            return 0.0   # not enough observed data to say anything
        return closed_time / total
