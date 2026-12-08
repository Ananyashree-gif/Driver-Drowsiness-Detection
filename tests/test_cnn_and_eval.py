import tempfile, unittest
from pathlib import Path
import cv2
import numpy as np
from src.cnn_model import dataset as ds
from src.cnn_model.model import expected_param_count, describe_architecture, CLASS_NAMES
from src.cnn_model.preprocessing import extract_eye_roi, preprocess_for_cnn
from src.cnn_model.predict import CnnDetector, CnnEyeClassifier
from src.cnn_model.model_loader import NOT_TRAINED, load_cnn
from src.evaluation.metrics import classification_metrics, confusion_matrix
from src.evaluation.compare_models import compare_predictions, write_reports, NA
from src.engine import MonitorEngine
from src.baseline_ear.face_landmarks import FaceLandmarks, RIGHT_EYE_EAR, LEFT_EYE_EAR
from src.utils.config import AppConfig, CnnConfig, load_config, save_config
from src.utils.levels import AlertLevel


class FakeKeras:
    """Always predicts the given [p_closed, p_open]."""
    def __init__(self, p): self.p = p
    def predict(self, x, verbose=0): return np.tile(self.p, (len(x), 1))


class TestPreprocessing(unittest.TestCase):
    def test_shape_range_dtype(self):
        out = preprocess_for_cnn(np.random.randint(0, 255, (50, 80, 3), np.uint8))
        self.assertEqual(out.shape, (64, 64, 3)); self.assertEqual(out.dtype, np.float32)
        self.assertTrue(0 <= out.min() and out.max() <= 1)

    def test_grayscale_input_becomes_3_channels(self):
        self.assertEqual(preprocess_for_cnn(np.zeros((30, 30), np.uint8)).shape, (64, 64, 3))

    def test_rgb_order(self):
        bgr = np.zeros((64, 64, 3), np.uint8); bgr[..., 0] = 255   # pure blue in BGR
        self.assertAlmostEqual(float(preprocess_for_cnn(bgr)[0, 0, 2]), 1.0)

    def test_roi_levels_tilted_eye(self):
        img = np.zeros((200, 200, 3), np.uint8)
        a, b = np.array([60.0, 80.0]), np.array([140.0, 120.0])      # tilted corner line
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (255, 255, 255), 3)
        roi = extract_eye_roi(img, a, b)
        ys, xs = np.nonzero(roi[..., 0] > 128)
        self.assertEqual(roi.shape, (64, 64, 3))
        self.assertLess(np.ptp(ys), 8)                 # line is horizontal after correction

    def test_degenerate_roi(self):
        self.assertIsNone(extract_eye_roi(np.zeros((50, 50, 3), np.uint8), [1, 1], [2, 2]))


class TestModelDefinition(unittest.TestCase):
    def test_architecture_description(self):
        d = describe_architecture()
        self.assertEqual(sum(1 for n, _ in d if n == "Conv2D"), 3)
        self.assertEqual(sum(1 for n, _ in d if n == "MaxPooling2D"), 2)
        self.assertIn(("Dropout", "0.8"), d); self.assertEqual(d[-1], ("Dense", "2, softmax"))

    def test_param_count(self):
        self.assertEqual(expected_param_count(), 6448002)

    def test_missing_model_reports_not_trained(self):
        r = load_cnn(CnnConfig(model_path="models/does_not_exist.keras"))
        self.assertFalse(r.ready); self.assertEqual(r.status, NOT_TRAINED)


def fake_face(h):
    pts = np.zeros((478, 2)); e = np.array([[0, 0], [3, h / 2], [7, h / 2], [10, 0], [7, -h / 2], [3, -h / 2]], float)
    pts[RIGHT_EYE_EAR] = e + [200, 200]; pts[LEFT_EYE_EAR] = e + [300, 200]
    norm = pts / [640, 480]
    return FaceLandmarks(norm, pts, 640, 480)


class TestCnnPrediction(unittest.TestCase):
    def test_untrained_never_predicts_or_falls_back(self):
        det = CnnDetector(None)
        r = det.process(np.zeros((480, 640, 3), np.uint8), fake_face(3).px, 0.0)
        self.assertFalse(r.trained); self.assertEqual(r.status, NOT_TRAINED); self.assertIsNone(r.eyes_closed)

    def test_classifier_raises_without_model(self):
        with self.assertRaises(RuntimeError):
            CnnEyeClassifier(None).predict_probs([np.zeros((10, 10, 3), np.uint8)])

    def test_probabilities_and_temporal_closure(self):
        det = CnnDetector(CnnEyeClassifier(FakeKeras([0.9, 0.1])), cnn_cfg=CnnConfig())
        frame = np.full((480, 640, 3), 128, np.uint8); r = None
        for i in range(70):
            r = det.process(frame, fake_face(3).px, i / 30)
        self.assertTrue(r.trained); self.assertAlmostEqual(r.p_closed, 0.9, places=5)
        self.assertTrue(r.eyes_closed); self.assertEqual(r.level, AlertLevel.CRITICAL)

    def test_open_eyes_alert(self):
        det = CnnDetector(CnnEyeClassifier(FakeKeras([0.1, 0.9])))
        frame = np.full((480, 640, 3), 128, np.uint8)
        for i in range(70):
            r = det.process(frame, fake_face(3).px, i / 30)
        self.assertFalse(r.eyes_closed); self.assertEqual(r.level, AlertLevel.ALERT)

    def test_bad_output_shape(self):
        with self.assertRaises(ValueError):
            CnnEyeClassifier(FakeKeras([1.0])).predict_probs([np.zeros((10, 10, 3), np.uint8)])


class TestEngineIndependence(unittest.TestCase):
    def test_ear_runs_without_cnn_and_cnn_selected_untrained_is_flagged(self):
        cfg = AppConfig(); eng = MonitorEngine(cfg, face_detector=object())
        o = None
        for i in range(60):
            o = eng.process_landmarks(fake_face(0.3), i / 30)      # closed eyes
        self.assertEqual(o.level, AlertLevel.CRITICAL); self.assertFalse(o.cnn.trained)
        cfg2 = AppConfig(active_model="cnn"); eng2 = MonitorEngine(cfg2, face_detector=object())
        o2 = eng2.process_landmarks(fake_face(0.3), 0.0)
        self.assertFalse(o2.eye_model_available); self.assertIn(NOT_TRAINED, o2.reasons)
        self.assertIsNone(o2.eyes_closed)                          # no silent EAR substitution


class TestDataset(unittest.TestCase):
    def make_root(self, groups=6, per=10):
        root = Path(tempfile.mkdtemp())
        for label in CLASS_NAMES:
            (root / label).mkdir()
            for g in range(groups):
                for i in range(per):
                    img = np.random.randint(0, 255, (24, 24), np.uint8)
                    cv2.imwrite(str(root / label / f"vid{g}__{i:03d}.png"), img)
        return root

    def test_split_has_no_leakage_and_is_saved(self):
        root = self.make_root(); samples = ds.scan_eye_dataset(root)
        split = ds.split_by_group(samples, seed=1)
        self.assertTrue(ds.verify_no_leakage(split))
        self.assertEqual(sum(len(v) for v in split.values()), len(samples))
        self.assertTrue(all(len(v) > 0 for v in split.values()))
        p = root / "split.json"; ds.save_split(split, p)
        self.assertEqual(ds.load_split(p)["test"], split["test"])

    def test_too_few_groups_refused(self):
        samples = ds.scan_eye_dataset(self.make_root(groups=2))
        with self.assertRaises(ValueError):
            ds.split_by_group(samples)

    def test_summary_and_arrays(self):
        root = self.make_root(3, 4); s = ds.scan_eye_dataset(root)
        self.assertEqual(ds.summarize(s)["per_class"], {"closed": 12, "open": 12})
        x, y = ds.load_arrays(root, s); self.assertEqual(x.shape, (24, 64, 64, 3)); self.assertEqual(set(y), {0, 1})

    def test_mrl_style_group(self):
        self.assertEqual(ds.group_of(Path("s0001_00012_0_0_1_0_0_01.png")), "s0001")


class TestMetricsAndComparison(unittest.TestCase):
    def test_metrics(self):
        m = classification_metrics([1, 1, 0, 0, 1, 0], [1, 0, 0, 1, 1, 0])
        self.assertAlmostEqual(m["accuracy"], 4 / 6); self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 2 / 3); self.assertAlmostEqual(m["f1"], 2 / 3)
        self.assertEqual(confusion_matrix([1, 0], [1, 0]).tolist(), [[1, 0], [0, 1]])

    def test_zero_division_safe(self):
        self.assertEqual(classification_metrics([0, 0], [0, 0])["f1"], 0.0)

    def test_comparison_marks_missing_model_unavailable(self):
        y = np.array([1, 0, 1, 0])
        rows = compare_predictions(y, {"EAR": np.array([1, 0, 0, 0]), "CNN": None}, {"EAR": 5.0})
        self.assertEqual(rows[0]["accuracy"], 0.75); self.assertEqual(rows[1]["status"], NA)
        out = Path(tempfile.mkdtemp())
        write_reports(rows, y, {"EAR": np.array([1, 0, 0, 0]), "CNN": None}, out, ["note"])
        for f in ("comparison.csv", "metrics_summary.md", "model_comparison_report.md", "confusion_ear.png"):
            self.assertTrue((out / f).exists(), f)
        self.assertIn(NA, (out / "metrics_summary.md").read_text())


class TestConfig(unittest.TestCase):
    def test_roundtrip_and_unknown_keys(self):
        p = Path(tempfile.mkdtemp()) / "c.json"
        cfg = AppConfig(); cfg.ear.perclos_window_s = 45.0; save_config(cfg, p)
        import json; d = json.loads(p.read_text()); d["bogus"] = 1; p.write_text(json.dumps(d))
        self.assertEqual(load_config(p).ear.perclos_window_s, 45.0)


if __name__ == "__main__":
    unittest.main()
