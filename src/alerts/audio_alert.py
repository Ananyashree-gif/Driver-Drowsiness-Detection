"""Progressive alarm sounds with a SINGLE playback thread (no overlapping / runaway loops).

Tones are synthesised with numpy, so amplitude (volume) is controllable - important for
lowering the alarm while the microphone is listening. Windows uses ``winsound``; on other
systems (or in tests) a NullBackend is used.
"""
from __future__ import annotations

import io
import threading
import time
import wave
from dataclasses import dataclass

import numpy as np

from src.utils.levels import AlertLevel


@dataclass(frozen=True)
class Pattern:
    beeps: tuple      # ((frequency_hz, duration_s), ...)
    gap_s: float
    max_cycles: int


PATTERNS = {
    AlertLevel.WARNING: Pattern(((880, 0.25),), 2.0, 2),                         # moderate
    AlertLevel.DROWSY: Pattern(((1200, 0.25), (1200, 0.25), (1200, 0.25)), 2.0, 15),   # stronger
    AlertLevel.CRITICAL: Pattern(((1800, 0.2), (1400, 0.2)) * 3, 0.6, 400),      # escalated
}


def make_tone_wav(freq: float, dur: float, volume: float, rate: int = 22050) -> bytes:
    t = np.linspace(0, dur, int(rate * dur), endpoint=False)
    env = np.minimum(1.0, np.minimum(t, dur - t) / 0.01)          # 10 ms fade avoids clicks
    samples = (np.sin(2 * np.pi * freq * t) * env * volume * 32000).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


class NullBackend:
    def __init__(self):
        self.tones = []
    def tone(self, freq, dur, volume):
        self.tones.append((freq, dur, volume))
        time.sleep(min(dur, 0.01))


class WinsoundBackend:
    def __init__(self):
        import winsound
        self._ws = winsound
        self._cache = {}
    def tone(self, freq, dur, volume):
        key = (freq, dur, round(volume, 2))
        if key not in self._cache:
            self._cache[key] = make_tone_wav(freq, dur, volume)
        self._ws.PlaySound(self._cache[key], self._ws.SND_MEMORY)   # blocking, short


def default_backend():
    try:
        return WinsoundBackend()
    except Exception:   # not Windows
        return NullBackend()


class AudioAlert:
    def __init__(self, volume=0.6, duck_volume=0.0, max_seconds=90.0, backend=None):
        self.volume, self.duck_volume, self.max_seconds = volume, duck_volume, max_seconds
        self.backend = backend or default_backend()
        self._ducked = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.current_level = AlertLevel.ALERT

    @property
    def is_playing(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def set_ducked(self, ducked: bool):
        """Lower (or silence) the alarm while the microphone is listening / TTS is speaking."""
        self._ducked = ducked

    def _vol(self):
        return self.volume * (self.duck_volume if self._ducked else 1.0)

    def play(self, level: AlertLevel):
        with self._lock:
            self._stop_locked()
            self.current_level = level
            if level not in PATTERNS:
                return
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._run, args=(level, self._stop), daemon=True)
            self._thread.start()

    def stop(self):
        with self._lock:
            self._stop_locked()
            self.current_level = AlertLevel.ALERT

    def _stop_locked(self):
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None

    def _run(self, level, stop):
        p, start, cycles = PATTERNS[level], time.time(), 0
        while not stop.is_set() and cycles < p.max_cycles and time.time() - start < self.max_seconds:
            for freq, dur in p.beeps:
                if stop.is_set():
                    return
                if self._vol() > 0.001:
                    self.backend.tone(freq, dur, self._vol())
                else:
                    stop.wait(dur)           # ducked: stay silent but keep timing
            cycles += 1
            stop.wait(p.gap_s)

    def test_tone(self):
        self.backend.tone(1000, 0.4, self.volume)
