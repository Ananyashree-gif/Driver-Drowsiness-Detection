import unittest
import numpy as np
from src.features.yawn_detection import mar_paper, mar_six_point, YawnDetector
from src.features.face_presence import FacePresenceMonitor
from src.features.head_pose import (estimate_pose, MODEL_POINTS, POSE_LANDMARKS, camera_matrix,
                                    HeadPoseMonitor)
from src.baseline_ear.face_landmarks import FaceLandmarks
from src.utils.config import YawnConfig
from src.utils.levels import AlertLevel


def mouth(opening, width=40.0):
    p = np.zeros((478, 2))
    p[78], p[308] = (0, 0), (width, 0)
    p[13], p[14] = (width / 2, -opening / 2), (width / 2, opening / 2)
    p[82], p[87] = (width * 0.3, -opening / 2), (width * 0.3, opening / 2)
    p[312], p[317] = (width * 0.7, -opening / 2), (width * 0.7, opening / 2)
    return p


class TestMAR(unittest.TestCase):
    def test_paper_ratio(self):
        self.assertAlmostEqual(mar_paper(mouth(20, 40)), 0.5)

    def test_six_point_ratio(self):
        self.assertAlmostEqual(mar_six_point(mouth(24, 40)), 0.6)

    def test_methods_distinguishable(self):
        self.assertEqual(YawnDetector(YawnConfig(method="paper")).threshold, 0.55)
        self.assertEqual(YawnDetector(YawnConfig(method="six_point")).threshold, 0.60)

    def test_sustained_yawn(self):
        d = YawnDetector(YawnConfig(method="six_point")); t = 0.0
        for _ in range(10):
            y, _ = d.update(0.7, t); t += 0.05
        self.assertFalse(y)
        for _ in range(30):
            y, _ = d.update(0.7, t); t += 0.05
        self.assertTrue(y); self.assertEqual(d.yawn_count, 1)

    def test_short_open_mouth_is_not_yawn(self):
        d = YawnDetector(YawnConfig(method="six_point"))
        y, _ = d.update(0.9, 0.0); y2, _ = d.update(0.9, 0.3); d.update(0.1, 0.4)
        self.assertFalse(y or y2); self.assertEqual(d.yawn_count, 0)


def synth_pose(pitch, yaw, roll, w=640, h=480, tz=600):
    p, y, r = np.radians([pitch, yaw, roll])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    cam = (np.diag([1, -1, -1]) @ (Rz @ Ry @ Rx @ MODEL_POINTS.T)).T + np.array([0, 0, tz])
    img = (camera_matrix(w, h) @ cam.T).T
    pts = np.zeros((478, 2)); pts[POSE_LANDMARKS] = img[:, :2] / img[:, 2:3]
    return pts


class TestHeadPose(unittest.TestCase):
    def test_pitch_down_positive(self):
        self.assertAlmostEqual(estimate_pose(synth_pose(20, 0, 0), 640, 480)[0], 20, delta=1)
        self.assertAlmostEqual(estimate_pose(synth_pose(-20, 0, 0), 640, 480)[0], -20, delta=1)

    def test_yaw_and_roll(self):
        _, yaw, _ = estimate_pose(synth_pose(0, 20, 0), 640, 480)
        self.assertAlmostEqual(yaw, 20, delta=1)       # + = driver's left (image right)
        _, _, roll = estimate_pose(synth_pose(0, 0, -20), 640, 480)
        self.assertAlmostEqual(abs(roll), 20, delta=1)

    def run_monitor(self, poses, fps=30):
        m = HeadPoseMonitor(); m.calibrate((0, 0, 0)); m.neutral = (0.0, 0.0, 0.0)
        t, res = 0.0, None
        for pose in poses:
            res = m.update(pose, t); t += 1 / fps
        return m, res

    def test_prolonged_head_down(self):
        _, r = self.run_monitor([(0, 0, 0)] * 30 + [(35, 0, 0)] * 120)
        self.assertTrue(r.head_down); self.assertEqual(r.level, AlertLevel.DROWSY)

    def test_nod_detected(self):
        m, r = self.run_monitor([(0, 0, 0)] * 30 + [(25, 0, 0)] * 12 + [(0, 0, 0)] * 15)
        self.assertGreaterEqual(m.nod_count, 1)

    def test_looking_away(self):
        _, r = self.run_monitor([(0, 0, 0)] * 30 + [(0, 50, 0)] * 120)
        self.assertTrue(r.looking_away)

    def test_normal_pose_alert(self):
        _, r = self.run_monitor([(1, 2, 0)] * 100)
        self.assertEqual(r.level, AlertLevel.ALERT)


def lm(norm):
    n = np.asarray(norm, float)
    return FaceLandmarks(n, n * [640, 480], 640, 480)


class TestPresence(unittest.TestCase):
    def test_absence_escalates(self):
        m = FacePresenceMonitor(); good = lm(np.full((10, 2), 0.5))
        self.assertEqual(m.update(good, 0).level, AlertLevel.ALERT)
        self.assertEqual(m.update(None, 1).level, AlertLevel.ALERT)
        self.assertEqual(m.update(None, 3).level, AlertLevel.WARNING)
        self.assertEqual(m.update(None, 6).level, AlertLevel.DROWSY)
        self.assertEqual(m.update(None, 10).level, AlertLevel.CRITICAL)
        self.assertTrue(m.update(good, 11).present)

    def test_partial_face(self):
        m = FacePresenceMonitor(); partial = lm([[0.5, 0.5], [1.0, 0.5]])
        m.update(partial, 0); r = m.update(partial, 2)
        self.assertTrue(r.partial); self.assertEqual(r.level, AlertLevel.WARNING)


if __name__ == "__main__":
    unittest.main()
