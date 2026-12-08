"""Progressive alert manager (state machine).

Levels: 0 ALERT, 1 WARNING, 2 DROWSY, 3 CRITICAL.

Rules implemented here
  * escalation is immediate; WARNING clears by itself after ``recover_s`` without a cause;
  * DROWSY / CRITICAL are LATCHED: only a PASSED camera verification clears them;
  * voice YES/NO (or the manual button) is an ACKNOWLEDGEMENT: it silences the alarm and starts the
    camera verification, but never clears the alert on its own. Silence is never an acknowledgement;
  * unanswered DROWSY escalates to CRITICAL; unanswered CRITICAL triggers the SIMULATED emergency flow;
  * one alarm pattern at a time (the AudioAlert owns a single thread).

All time comes from the ``now`` argument, so the logic is fully unit-testable with fakes.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum

from src.alerts.camera_verification import CameraVerifier, VerifyStatus
from src.alerts.voice_assistant import VoiceResult, VoiceStatus
from src.utils.config import AlertConfig
from src.utils.levels import AlertLevel


class AlertState(Enum):
    MONITORING = "Monitoring"
    ALARM = "Alarm active"
    AWAITING_RESPONSE = "Waiting for driver response"
    VERIFYING = "Camera verification"
    EMERGENCY = "Emergency (SIMULATED)"


@dataclass
class AlertSnapshot:
    state: AlertState = AlertState.MONITORING
    level: AlertLevel = AlertLevel.ALERT
    reasons: list = field(default_factory=list)
    voice_status: str = "Idle"
    verification_status: str = "Idle"
    verification_message: str = ""
    emergency_message: str = ""
    cleared_count: int = 0


class AlertManager:
    def __init__(self, cfg: AlertConfig | None = None, audio=None, voice=None, emergency=None,
                 hardware=None, verifier: CameraVerifier | None = None, on_event=None,
                 voice_enabled: bool = True):
        self.cfg = cfg or AlertConfig()
        self.audio, self.voice, self.emergency, self.hardware = audio, voice, emergency, hardware
        self.verifier = verifier or CameraVerifier(
            self.cfg.verify_seconds, self.cfg.verify_min_face_ratio,
            self.cfg.verify_min_open_ratio, self.cfg.verify_max_closure_s)
        self.on_event = on_event
        self.voice_enabled = voice_enabled
        self._lock = threading.Lock()
        self._pending_voice: VoiceResult | None = None
        self.state, self.level = AlertState.MONITORING, AlertLevel.ALERT
        self.reasons: list = []
        self.voice_status = "Idle"
        self.emergency_message = ""
        self.cleared_count = 0
        self._recover_since = None
        self._level_since = 0.0
        self._last_voice_t = -1e9
        self._voice_cycles = 0
        self._emergency_done = False
        self._verify_failures = 0
        self._manual_ack = False

    # ---- public inputs ----------------------------------------------------------
    def acknowledge_manual(self):
        """Dashboard button - the fallback when voice recognition is unavailable."""
        with self._lock:
            self._manual_ack = True

    def on_voice_result(self, result: VoiceResult):
        with self._lock:
            self._pending_voice = result

    # ---- helpers ----------------------------------------------------------------
    def _emit(self, event: str, ack: str = "", verification: str = ""):
        if self.on_event:
            self.on_event({"event": event, "level": self.level.name, "ack": ack,
                           "verification": verification, "reasons": list(self.reasons)})

    def _set_level(self, level: AlertLevel, now: float):
        self.level, self._level_since = level, now
        if self.hardware:
            self.hardware.set_level(level)
        if self.audio:
            self.audio.play(level) if level > AlertLevel.ALERT else self.audio.stop()

    def _acknowledge(self, now: float, how: str):
        self.state = AlertState.VERIFYING
        if self.audio:
            self.audio.stop()                     # quiet while we look at the driver
        self.verifier.start(now)
        self._emit("Acknowledged", ack=how, verification="Started")

    def _request_voice(self, now: float):
        if not (self.voice_enabled and self.voice) or self.voice.busy:
            return
        if now - self._last_voice_t < self.cfg.voice_cooldown_s:
            return
        if self._voice_cycles >= self.cfg.max_voice_cycles:
            return
        if self.voice.ask(self.on_voice_result):
            self._last_voice_t = now
            self._voice_cycles += 1
            self._emit("Voice prompt started")

    # ---- main update (call once per processed frame) -----------------------------------------
    def update(self, detected: AlertLevel, reasons: list, face_present: bool,
               eyes_closed: bool | None, now: float) -> AlertSnapshot:
        with self._lock:
            voice, self._pending_voice = self._pending_voice, None
            manual, self._manual_ack = self._manual_ack, False
        if voice is not None:
            self.voice_status = f'{voice.status.value}' + (f' ("{voice.heard}")' if voice.heard else "")
            self._emit(f"Voice: {voice.status.value}", ack="voice" if voice.responded else "none")
            if voice.responded and self.state in (AlertState.ALARM, AlertState.AWAITING_RESPONSE,
                                                  AlertState.EMERGENCY):
                self._acknowledge(now, f"voice {voice.status.value}")
        if manual and self.level > AlertLevel.ALERT and self.state is not AlertState.VERIFYING:
            self._acknowledge(now, "manual button")
        elif manual and self.level == AlertLevel.ALERT:
            pass

        if self.state is AlertState.VERIFYING:
            st = self.verifier.update(face_present, eyes_closed, now)
            if st is VerifyStatus.PASSED:
                self._clear(now)
            elif st is VerifyStatus.FAILED:
                self._verify_failed(now)
            return self.snapshot()

        # ---- escalation ----
        if detected > self.level:
            self.reasons = list(reasons)
            self._set_level(detected, now)
            self._recover_since = None
            self.state = AlertState.ALARM if detected == AlertLevel.WARNING else AlertState.AWAITING_RESPONSE
            self._emit("Escalated to " + detected.name)
        elif detected == self.level and reasons:
            self.reasons = list(reasons)

        # ---- WARNING auto-recovery ----
        if self.level == AlertLevel.WARNING:
            if detected == AlertLevel.ALERT:
                self._recover_since = self._recover_since if self._recover_since is not None else now
                if now - self._recover_since >= self.cfg.recover_s:
                    self._set_level(AlertLevel.ALERT, now)
                    self.state, self.reasons, self._recover_since = AlertState.MONITORING, [], None
                    self._emit("Recovered")
            else:
                self._recover_since = None

        # ---- DROWSY / CRITICAL handling ----
        if self.level >= AlertLevel.DROWSY and self.state in (AlertState.AWAITING_RESPONSE,
                                                               AlertState.EMERGENCY):
            self._request_voice(now)
            waited = now - self._level_since
            if self.level == AlertLevel.DROWSY and waited >= self.cfg.drowsy_to_critical_s:
                self._set_level(AlertLevel.CRITICAL, now)
                self.reasons = self.reasons + ["No response to DROWSY alert"]
                self._emit("Escalated to CRITICAL (no response)")
            elif (self.level == AlertLevel.CRITICAL and not self._emergency_done
                  and waited >= self.cfg.emergency_after_s):
                self._trigger_emergency()
        return self.snapshot()

    def _trigger_emergency(self):
        self._emergency_done = True
        self.state = AlertState.EMERGENCY
        if self.emergency:
            note = self.emergency.trigger("; ".join(self.reasons))
            self.emergency_message = note.message
        self._emit("Emergency workflow (SIMULATED)")

    def trigger_emergency_demo(self):
        """Dashboard 'Emergency demonstration' button."""
        if self.emergency:
            self.emergency_message = self.emergency.trigger("Manual demonstration").message
        self._emit("Emergency demonstration (SIMULATED)")

    def _clear(self, now: float):
        self._emit("Verification passed - alert cleared", verification="Passed")
        self.state, self.reasons = AlertState.MONITORING, []
        self._set_level(AlertLevel.ALERT, now)
        self.cleared_count += 1
        self._voice_cycles, self._emergency_done, self._verify_failures = 0, False, 0
        self.emergency_message = ""
        self._recover_since = None
        self.verifier.reset()

    def _verify_failed(self, now: float):
        self._verify_failures += 1
        self._emit("Verification failed", verification=f"Failed: {self.verifier.message}")
        new = AlertLevel.CRITICAL if self._verify_failures >= 2 else max(self.level, AlertLevel.DROWSY)
        self.reasons = self.reasons + [f"Verification failed: {self.verifier.message}"]
        self._set_level(new, now)
        self.state = AlertState.AWAITING_RESPONSE
        self._last_voice_t = -1e9      # allow a fresh voice prompt straight away
        self.verifier.reset()

    def snapshot(self) -> AlertSnapshot:
        return AlertSnapshot(self.state, self.level, list(self.reasons), self.voice_status,
                             self.verifier.status.value, self.verifier.message,
                             self.emergency_message, self.cleared_count)
