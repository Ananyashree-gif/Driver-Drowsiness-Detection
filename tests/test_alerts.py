import json, tempfile, unittest
from pathlib import Path
from src.alerts.alert_manager import AlertManager, AlertState
from src.alerts.camera_verification import CameraVerifier, VerifyStatus
from src.alerts.voice_assistant import (VoiceAssistant, VoiceResult, VoiceStatus, ListenOutcome,
                                        interpret_response)
from src.alerts.audio_alert import AudioAlert, NullBackend
from src.emergency.emergency_notification import EmergencyNotifier
from src.hardware.esp32_controller import ESP32Controller
from src.utils.config import AlertConfig, VoiceConfig, EmergencyConfig
from src.utils.levels import AlertLevel as L


class FakeAudio:
    def __init__(self): self.calls = []; self.ducked = []
    def play(self, level): self.calls.append(("play", level))
    def stop(self): self.calls.append(("stop",))
    def set_ducked(self, d): self.ducked.append(d)


class FakeVoice:
    def __init__(self): self.busy = False; self.asked = 0
    def ask(self, cb): self.asked += 1; return True


class FakeHw:
    def __init__(self): self.levels = []
    def set_level(self, l): self.levels.append(l)


def make(cfg=None):
    audio, voice, hw = FakeAudio(), FakeVoice(), FakeHw()
    em = EmergencyNotifier(EmergencyConfig(), contact_file=Path(tempfile.mkdtemp()) / "c.json")
    events = []
    m = AlertManager(cfg or AlertConfig(), audio, voice, em, hw, on_event=events.append)
    return m, audio, voice, hw, em, events


class TestVoiceInterpretation(unittest.TestCase):
    def test_yes_no(self):
        self.assertEqual(interpret_response("Yes I am"), VoiceStatus.YES)
        self.assertEqual(interpret_response("nope"), VoiceStatus.NO)
        self.assertEqual(interpret_response("no I'm not sleepy"), VoiceStatus.NO)

    def test_unclear(self):
        for t in ("", None, "banana", "yes no"):
            self.assertEqual(interpret_response(t), VoiceStatus.UNCLEAR)


class ScriptListener:
    def __init__(self, outcomes): self.o = list(outcomes); self.n = 0
    def listen(self): self.n += 1; return self.o.pop(0)


class FakeSpeaker:
    def __init__(self): self.said = []
    def say(self, t): self.said.append(t)


class TestVoiceAssistant(unittest.TestCase):
    def ask(self, outcomes, **kw):
        lst, spk, audio = ScriptListener(outcomes), FakeSpeaker(), FakeAudio()
        va = VoiceAssistant(VoiceConfig(max_attempts=3), audio, spk, lst, settle_s=0)
        return va.ask_blocking(), lst, spk, audio

    def test_yes_first_try(self):
        r, lst, spk, audio = self.ask([ListenOutcome(None, "yes")])
        self.assertEqual(r.status, VoiceStatus.YES); self.assertEqual(lst.n, 1)
        self.assertEqual(audio.ducked, [True, False])          # alarm ducked then restored

    def test_retry_then_answer(self):
        r, lst, spk, _ = self.ask([ListenOutcome(VoiceStatus.UNCLEAR), ListenOutcome(None, "no")])
        self.assertEqual(r.status, VoiceStatus.NO); self.assertEqual(r.attempts, 2)
        self.assertIn("Sorry", spk.said[1])

    def test_silence_is_never_a_response(self):
        r, lst, *_ = self.ask([ListenOutcome(VoiceStatus.NO_SPEECH)] * 3)
        self.assertEqual(lst.n, 3); self.assertEqual(r.status, VoiceStatus.NO_SPEECH)
        self.assertFalse(r.responded)

    def test_mic_unavailable_no_retry_and_manual_ack(self):
        r, lst, *_ = self.ask([ListenOutcome(VoiceStatus.MIC_UNAVAILABLE)])
        self.assertEqual(lst.n, 1); self.assertTrue(r.needs_manual_ack)

    def test_service_unavailable(self):
        r, *_ = self.ask([ListenOutcome(VoiceStatus.SERVICE_UNAVAILABLE)])
        self.assertEqual(r.status, VoiceStatus.SERVICE_UNAVAILABLE)


class TestCameraVerification(unittest.TestCase):
    def run_v(self, frames, v=None):
        v = v or CameraVerifier(duration_s=2); v.start(0.0); t = 0.0
        for face, closed in frames:
            st = v.update(face, closed, t); t += 0.1
        return v

    def test_pass(self):
        self.assertEqual(self.run_v([(True, False)] * 25).status, VerifyStatus.PASSED)

    def test_fail_no_face(self):
        self.assertEqual(self.run_v([(False, None)] * 25).status, VerifyStatus.FAILED)

    def test_fail_eyes_closed(self):
        self.assertEqual(self.run_v([(True, False)] * 5 + [(True, True)] * 20).status, VerifyStatus.FAILED)

    def test_unknown_eye_state_does_not_pass(self):
        self.assertEqual(self.run_v([(True, None)] * 25).status, VerifyStatus.FAILED)


class TestAlertManager(unittest.TestCase):
    def test_escalation_plays_one_alarm_per_level(self):
        m, audio, *_ = make()
        m.update(L.WARNING, ["x"], True, False, 0)
        m.update(L.WARNING, ["x"], True, False, 0.1)
        m.update(L.DROWSY, ["y"], True, True, 1)
        self.assertEqual([c for c in audio.calls if c[0] == "play"], [("play", L.WARNING), ("play", L.DROWSY)])

    def test_warning_recovers(self):
        m, *_ = make(); m.update(L.WARNING, ["x"], True, False, 0)
        s = m.update(L.ALERT, [], True, False, 1); self.assertEqual(s.level, L.WARNING)
        s = m.update(L.ALERT, [], True, False, 5); self.assertEqual(s.level, L.ALERT)

    def test_drowsy_asks_voice_and_does_not_auto_clear(self):
        m, audio, voice, *_ = make()
        m.update(L.DROWSY, ["eyes"], True, True, 0)
        self.assertEqual(voice.asked, 1)
        s = m.update(L.ALERT, [], True, False, 10)        # eyes open again but no ack
        self.assertEqual(s.level, L.DROWSY)

    def test_voice_no_cannot_clear_critical(self):
        m, audio, voice, *_ = make()
        m.update(L.CRITICAL, ["eyes"], True, True, 0)
        m.on_voice_result(VoiceResult(VoiceStatus.NO, "no"))
        s = m.update(L.CRITICAL, ["eyes"], True, True, 1)
        self.assertEqual(s.state, AlertState.VERIFYING); self.assertEqual(s.level, L.CRITICAL)
        # camera still shows closed eyes -> verification fails, critical stays
        t = 1.0
        for _ in range(40):
            t += 0.1; s = m.update(L.CRITICAL, ["eyes"], True, True, t)
        self.assertGreaterEqual(s.level, L.DROWSY); self.assertNotEqual(s.state, AlertState.MONITORING)

    def test_voice_plus_camera_clears(self):
        m, *_ = make(); m.update(L.DROWSY, ["eyes"], True, True, 0)
        m.on_voice_result(VoiceResult(VoiceStatus.YES, "yes"))
        t = 1.0
        for _ in range(80):
            t += 0.1; s = m.update(L.ALERT, [], True, False, t)
        self.assertEqual(s.level, L.ALERT); self.assertEqual(s.state, AlertState.MONITORING)
        self.assertEqual(s.cleared_count, 1)

    def test_silence_does_not_acknowledge(self):
        m, *_ = make(); m.update(L.DROWSY, ["eyes"], True, True, 0)
        m.on_voice_result(VoiceResult(VoiceStatus.NO_SPEECH))
        self.assertNotEqual(m.update(L.DROWSY, [], True, True, 1).state, AlertState.VERIFYING)

    def test_manual_ack_starts_verification(self):
        m, *_ = make(); m.update(L.DROWSY, ["eyes"], True, True, 0)
        m.acknowledge_manual()
        self.assertEqual(m.update(L.DROWSY, [], True, False, 1).state, AlertState.VERIFYING)

    def test_unanswered_drowsy_becomes_critical_then_simulated_emergency(self):
        m, audio, voice, hw, em, ev = make(AlertConfig(drowsy_to_critical_s=5, emergency_after_s=5))
        m.update(L.DROWSY, ["eyes"], True, True, 0)
        s = m.update(L.DROWSY, ["eyes"], True, True, 6); self.assertEqual(s.level, L.CRITICAL)
        s = m.update(L.DROWSY, ["eyes"], True, True, 12)
        self.assertEqual(s.state, AlertState.EMERGENCY); self.assertEqual(len(em.history), 1)
        self.assertIn("SIMULATION", s.emergency_message)
        m.update(L.DROWSY, ["eyes"], True, True, 20); self.assertEqual(len(em.history), 1)  # once only
        self.assertIn(L.CRITICAL, hw.levels)

    def test_voice_disabled_never_asks(self):
        m, _, voice, *_ = make(); m.voice_enabled = False
        m.update(L.DROWSY, ["eyes"], True, True, 0); self.assertEqual(voice.asked, 0)


class TestAudio(unittest.TestCase):
    def test_single_thread_and_stop(self):
        be = NullBackend(); a = AudioAlert(0.5, 0.0, 5.0, be)
        a.play(L.DROWSY); a.play(L.CRITICAL)
        self.assertTrue(a.is_playing); a.stop(); self.assertFalse(a.is_playing)

    def test_ducked_is_silent(self):
        be = NullBackend(); a = AudioAlert(0.5, 0.0, 5.0, be); a.set_ducked(True)
        a.play(L.WARNING); import time; time.sleep(0.3); a.stop()
        self.assertEqual(be.tones, [])


class TestEmergencyAndHardware(unittest.TestCase):
    def test_simulation_only_and_persistence(self):
        p = Path(tempfile.mkdtemp()) / "c.json"
        n = EmergencyNotifier(EmergencyConfig(), contact_file=p)
        self.assertIn("not configured", n.build_message())
        n.save("Test Person", "000", "Demo place")
        n2 = EmergencyNotifier(EmergencyConfig(), contact_file=p)
        note = n2.trigger("Eyes closed")
        self.assertTrue(note.simulated); self.assertIn("Test Person", note.message)
        self.assertFalse(hasattr(n2, "send"))

    def test_esp32_optional_and_protocol(self):
        e = ESP32Controller("")
        self.assertFalse(e.set_level(L.CRITICAL))             # disabled: harmless
        e.enable(True); self.assertIn("No port", e.status)
        wrote = []
        class S:
            def __init__(s, *a, **k): pass
            def write(s, b): wrote.append(b)
            def close(s): pass
        e2 = ESP32Controller("COMX", serial_factory=S); e2.enable(True)
        e2.set_level(L.DROWSY); e2.set_level(L.DROWSY)
        self.assertEqual(wrote, [b"LEVEL:2\n"])
        e3 = ESP32Controller("COMX", serial_factory=lambda *a, **k: (_ for _ in ()).throw(OSError("busy")))
        self.assertFalse(e3.enable(True) == "Disabled"); self.assertFalse(e3.set_level(L.WARNING))


if __name__ == "__main__":
    unittest.main()
