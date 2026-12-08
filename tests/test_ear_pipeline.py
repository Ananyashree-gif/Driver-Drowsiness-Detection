import unittest
import numpy as np
from src.baseline_ear.eye_aspect_ratio import eye_aspect_ratio
from src.baseline_ear.blink_detection import BlinkDetector
from src.baseline_ear.perclos import Perclos
from src.baseline_ear.rules import classify_eye_drowsiness
from src.baseline_ear.ear_detector import EarDetector
from src.baseline_ear.face_landmarks import RIGHT_EYE_EAR, LEFT_EYE_EAR
from src.utils.config import EarConfig
from src.utils.levels import AlertLevel


def eye(open_h):
    # horizontal width 10, vertical gaps = open_h
    return np.array([[0, 0], [3, open_h / 2], [7, open_h / 2], [10, 0], [7, -open_h / 2], [3, -open_h / 2]], float)


def face_with_ear(h):
    pts = np.zeros((478, 2))
    pts[RIGHT_EYE_EAR] = eye(h)
    pts[LEFT_EYE_EAR] = eye(h)
    return pts


class TestEAR(unittest.TestCase):
    def test_ear_value(self):
        self.assertAlmostEqual(eye_aspect_ratio(eye(3.0)), 0.3, places=6)

    def test_closed_eye_low(self):
        self.assertLess(eye_aspect_ratio(eye(0.2)), 0.05)

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            eye_aspect_ratio(np.zeros((4, 2)))


class TestBlink(unittest.TestCase):
    def run_seq(self, det, closed_for, fps=30):
        t = 0.0
        for _ in range(10):
            det.update(False, t); t += 1 / fps
        for _ in range(int(closed_for * fps)):
            det.update(True, t); t += 1 / fps
        ev = det.update(False, t)
        return ev

    def test_normal_blink(self):
        d = BlinkDetector(); ev = self.run_seq(d, 0.2)
        self.assertEqual(ev.kind, "blink"); self.assertEqual(d.blink_count, 1)

    def test_noise_ignored(self):
        d = BlinkDetector(); ev = self.run_seq(d, 0.03)
        self.assertIsNone(ev); self.assertEqual(d.blink_count, 0)

    def test_microsleep(self):
        d = BlinkDetector(); ev = self.run_seq(d, 0.8)
        self.assertEqual(ev.kind, "microsleep"); self.assertEqual(d.microsleep_count, 1)

    def test_prolonged_closure_in_progress(self):
        d = BlinkDetector(); t = 0
        for _ in range(60):
            d.update(True, t); t += 1 / 30
        self.assertTrue(d.microsleep_in_progress); self.assertGreater(d.closure_duration(), 1.9)

    def test_face_lost_resets_closure(self):
        d = BlinkDetector(); d.update(True, 0); d.update(True, 1); d.reset_closure()
        self.assertEqual(d.closure_duration(), 0.0)


class TestPerclos(unittest.TestCase):
    def test_fraction(self):
        p = Perclos(window_s=30, min_span_s=5)
        t, v = 0.0, 0.0
        for i in range(600):        # 20 s at 30 fps, closed 25% of the time
            v = p.update((i % 4) == 0, t); t += 1 / 30
        self.assertAlmostEqual(v, 0.25, delta=0.03)

    def test_needs_minimum_data(self):
        p = Perclos(30, 5)
        for i in range(30):
            v = p.update(True, i / 30)
        self.assertEqual(v, 0.0)

    def test_window_forgets(self):
        p = Perclos(window_s=10, min_span_s=2)
        t = 0.0
        for _ in range(300):
            p.update(True, t); t += 1 / 30
        for _ in range(600):
            v = p.update(False, t); t += 1 / 30
        self.assertLess(v, 0.01)


class TestClassification(unittest.TestCase):
    cfg = EarConfig()

    def test_alert(self):
        self.assertEqual(classify_eye_drowsiness(0, 0.02, 5, 0, self.cfg)[0], AlertLevel.ALERT)

    def test_warning_perclos(self):
        self.assertEqual(classify_eye_drowsiness(0, 0.16, 5, 0, self.cfg)[0], AlertLevel.WARNING)

    def test_warning_blinks(self):
        self.assertEqual(classify_eye_drowsiness(0, 0.0, 20, 0, self.cfg)[0], AlertLevel.WARNING)

    def test_drowsy_microsleep(self):
        self.assertEqual(classify_eye_drowsiness(0.6, 0.0, 0, 0, self.cfg)[0], AlertLevel.DROWSY)

    def test_critical_long_closure(self):
        lvl, why = classify_eye_drowsiness(2.0, 0.0, 0, 0, self.cfg)
        self.assertEqual(lvl, AlertLevel.CRITICAL); self.assertTrue(why)

    def test_critical_perclos(self):
        self.assertEqual(classify_eye_drowsiness(0, 0.5, 0, 0, self.cfg)[0], AlertLevel.CRITICAL)


class TestEarDetector(unittest.TestCase):
    def test_end_to_end_closure_escalates(self):
        d = EarDetector(); t = 0.0
        for _ in range(60):
            r = d.process(face_with_ear(3.0), t); t += 1 / 30
        self.assertEqual(r.level, AlertLevel.ALERT); self.assertFalse(r.eyes_closed)
        for _ in range(60):
            r = d.process(face_with_ear(0.3), t); t += 1 / 30
        self.assertTrue(r.eyes_closed); self.assertEqual(r.level, AlertLevel.CRITICAL)

    def test_no_face(self):
        r = EarDetector().process(None, 0.0)
        self.assertFalse(r.face_found); self.assertIsNone(r.eyes_closed)

    def test_calibration_sets_threshold(self):
        d = EarDetector(EarConfig(calibration_seconds=2)); d.start_calibration(); t = 0.0
        for _ in range(90):
            d.process(face_with_ear(4.0), t); t += 1 / 30     # EAR 0.4
        self.assertTrue(d.calibrated)
        self.assertAlmostEqual(d.threshold, 0.30, places=2)  # 0.4*0.75 = 0.30 (upper clamp)


if __name__ == "__main__":
    unittest.main()
