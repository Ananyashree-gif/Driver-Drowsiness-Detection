"""Voice-response verification: ask a question aloud, listen, interpret YES / NO.

Design choices that address the earlier "response unclear / inaudible" problem:
  * the question is spoken FIRST and the microphone only opens AFTER speech has finished
    (plus a short pause), so the recogniser never hears the computer's own voice;
  * the alarm is ducked (silenced by default) for the whole ask/listen sequence;
  * ambient noise is calibrated each time and the listen window is generous (8 s to start speaking);
  * what the recogniser heard is always reported; each failure type has its own status;
  * unclear / silent answers are retried a limited number of times - silence is NEVER "safe".

Internet note: backend "google" sends audio to Google's free web recogniser (internet needed).
Backend "sphinx" is offline but needs the ``pocketsphinx`` package and is less accurate.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from enum import Enum

from src.utils.config import VoiceConfig


class VoiceStatus(Enum):
    YES = "YES"
    NO = "NO"
    UNCLEAR = "Unclear speech"
    NO_SPEECH = "No speech detected"
    MIC_UNAVAILABLE = "Microphone unavailable"
    SERVICE_UNAVAILABLE = "Recognition service unavailable"


YES_WORDS = {"yes", "yeah", "yep", "yup", "yea", "ya", "affirmative", "sure"}
NO_WORDS = {"no", "nope", "nah", "negative", "not"}


def interpret_response(text: str | None) -> VoiceStatus:
    """Map recognised text to YES / NO / UNCLEAR. Conflicting or empty text is UNCLEAR."""
    if not text or not text.strip():
        return VoiceStatus.UNCLEAR
    words = set(re.findall(r"[a-z']+", text.lower()))
    yes, no = bool(words & YES_WORDS), bool(words & NO_WORDS)
    if yes and not no:
        return VoiceStatus.YES
    if no and not yes:
        return VoiceStatus.NO
    return VoiceStatus.UNCLEAR


@dataclass
class ListenOutcome:
    status: VoiceStatus | None     # None = speech recognised, text must be interpreted
    text: str = ""
    detail: str = ""


@dataclass
class VoiceResult:
    status: VoiceStatus
    heard: str = ""
    attempts: int = 1
    detail: str = ""

    @property
    def responded(self) -> bool:
        """True only for a real YES/NO. Silence/unclear/errors are never an acknowledgement."""
        return self.status in (VoiceStatus.YES, VoiceStatus.NO)

    @property
    def needs_manual_ack(self) -> bool:
        return self.status in (VoiceStatus.MIC_UNAVAILABLE, VoiceStatus.SERVICE_UNAVAILABLE)


def list_microphones() -> list[tuple[int, str]]:
    try:
        import speech_recognition as sr
        return list(enumerate(sr.Microphone.list_microphone_names()))
    except Exception:
        return []


class SpeechListener:
    """Wraps SpeechRecognition. Imported lazily; every failure maps to a VoiceStatus."""

    def __init__(self, cfg: VoiceConfig):
        self.cfg = cfg

    def listen(self) -> ListenOutcome:
        try:
            import speech_recognition as sr
        except ImportError:
            return ListenOutcome(VoiceStatus.MIC_UNAVAILABLE, detail="SpeechRecognition not installed")
        rec = sr.Recognizer()
        rec.dynamic_energy_threshold = True
        rec.pause_threshold = 0.8
        idx = self.cfg.microphone_index if self.cfg.microphone_index >= 0 else None
        try:
            with sr.Microphone(device_index=idx) as src:
                rec.adjust_for_ambient_noise(src, duration=self.cfg.ambient_calibration_s)
                try:
                    audio = rec.listen(src, timeout=self.cfg.listen_timeout_s,
                                       phrase_time_limit=self.cfg.phrase_time_limit_s)
                except sr.WaitTimeoutError:
                    return ListenOutcome(VoiceStatus.NO_SPEECH, detail="no speech before timeout")
        except (OSError, AttributeError, ValueError) as exc:   # no device / PyAudio missing
            return ListenOutcome(VoiceStatus.MIC_UNAVAILABLE, detail=str(exc))
        try:
            if self.cfg.backend == "sphinx":
                text = rec.recognize_sphinx(audio)
            else:
                text = rec.recognize_google(audio, language=self.cfg.language)
            return ListenOutcome(None, text)
        except sr.UnknownValueError:
            return ListenOutcome(VoiceStatus.UNCLEAR, detail="speech not understood")
        except sr.RequestError as exc:
            return ListenOutcome(VoiceStatus.SERVICE_UNAVAILABLE, detail=str(exc))
        except Exception as exc:    # e.g. pocketsphinx missing
            return ListenOutcome(VoiceStatus.SERVICE_UNAVAILABLE, detail=str(exc))


class Speaker:
    """pyttsx3 text-to-speech; a fresh engine per call avoids the known Windows hang."""

    def __init__(self, rate: int = 160):
        self.rate = rate

    def say(self, text: str):
        try:
            import pyttsx3
            eng = pyttsx3.init()
            eng.setProperty("rate", self.rate)
            eng.say(text)
            eng.runAndWait()      # blocks until speech has finished
        except Exception:
            time.sleep(1.5)       # no TTS available: text is still shown on the dashboard


class VoiceAssistant:
    def __init__(self, cfg: VoiceConfig | None = None, audio=None, speaker=None, listener=None,
                 on_status=None, settle_s: float = 0.4):
        self.cfg = cfg or VoiceConfig()
        self.audio, self.settle_s, self.on_status = audio, settle_s, on_status
        self.speaker = speaker or Speaker(self.cfg.tts_rate)
        self.listener = listener or SpeechListener(self.cfg)
        self._busy = threading.Lock()
        self.last_status = "Idle"
        self.last_heard = ""

    @property
    def busy(self) -> bool:
        return self._busy.locked()

    def _report(self, msg: str):
        self.last_status = msg
        if self.on_status:
            self.on_status(msg)

    def ask_blocking(self) -> VoiceResult:
        """Run the whole question / listen / retry sequence (call from a worker thread)."""
        result = VoiceResult(VoiceStatus.NO_SPEECH, attempts=0)
        if self.audio:
            self.audio.set_ducked(True)
        try:
            for attempt in range(1, self.cfg.max_attempts + 1):
                prompt = self.cfg.question if attempt == 1 else self.cfg.retry_prompt
                self._report(f"Asking (attempt {attempt}/{self.cfg.max_attempts}): {prompt}")
                self.speaker.say(prompt)
                time.sleep(self.settle_s)             # let the speaker tail off before listening
                self._report("Listening... please answer now")
                out = self.listener.listen()
                status = out.status if out.status is not None else interpret_response(out.text)
                self.last_heard = out.text
                result = VoiceResult(status, out.text, attempt, out.detail)
                heard = f' heard: "{out.text}"' if out.text else ""
                self._report(f"{status.value}{heard}")
                if result.responded or result.needs_manual_ack:
                    break                              # retrying a dead mic/service is pointless
        finally:
            if self.audio:
                self.audio.set_ducked(False)
        return result

    def ask(self, callback) -> bool:
        """Non-blocking: run ask_blocking in a thread, then callback(VoiceResult). False if busy."""
        if not self._busy.acquire(blocking=False):
            return False

        def run():
            try:
                res = self.ask_blocking()
            finally:
                self._busy.release()
            callback(res)

        threading.Thread(target=run, daemon=True).start()
        return True

    def test_microphone(self) -> str:
        """Diagnostic that never plays the alarm: report devices and one short listen."""
        devices = list_microphones()
        out = self.listener.listen()
        names = ", ".join(f"{i}:{n}" for i, n in devices[:6]) or "none found"
        return f"Devices: {names} | Result: {out.status.value if out.status else 'heard'} '{out.text}' {out.detail}"
