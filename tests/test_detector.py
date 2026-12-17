"""Tests for WasteSorter using a fake injected model (no weights needed)."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from smart_waste_sorter.detector import Detection, WasteSorter, decide_bin


class _Scalar:
    def __init__(self, value):
        self._value = value

    def __getitem__(self, key):
        return self._value


class _Box:
    def __init__(self, class_id, conf):
        self.cls = _Scalar(class_id)
        self.conf = _Scalar(conf)
        self.xyxy = [[0.0, 0.0, 10.0, 10.0]]


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeModel:
    names = {0: "PLASTIC bottle", 1: "GLASS bottle", 2: "person"}

    def __init__(self, boxes):
        self._boxes = boxes

    def predict(self, **kwargs):
        return [_Result(self._boxes)]


class TestSorter(unittest.TestCase):
    def _image(self) -> Path:
        fh = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        fh.close()
        self.addCleanup(Path(fh.name).unlink, missing_ok=True)
        return Path(fh.name)

    def test_detections_sorted_and_binned(self):
        sorter = WasteSorter(conf=0.25, model=_FakeModel([_Box(0, 0.9), _Box(1, 0.4)]))
        result = sorter.predict_image(self._image())
        self.assertEqual([d.class_name for d in result.detections], ["PLASTIC bottle", "GLASS bottle"])
        self.assertEqual(result.decision, "plastic")
        self.assertAlmostEqual(result.decision_confidence, 0.9)

    def test_decision_sums_confidence_per_bin(self):
        dets = [
            Detection("PLASTIC", 0, 0.4),
            Detection("PLASTIC bag", 1, 0.4),
            Detection("GLASS", 2, 0.7),
        ]
        decision, total = decide_bin(dets)
        self.assertEqual(decision, "plastic")
        self.assertAlmostEqual(total, 0.8)

    def test_unknown_bin_never_wins(self):
        dets = [Detection("person", 0, 0.99), Detection("PLASTIC", 1, 0.3)]
        decision, _ = decide_bin(dets)
        self.assertEqual(decision, "plastic")
        # Only unmappable detections -> no decision.
        self.assertEqual(decide_bin([Detection("person", 0, 0.99)]), (None, 0.0))

    def test_empty_detections(self):
        sorter = WasteSorter(model=_FakeModel([]))
        result = sorter.predict_image(self._image())
        self.assertEqual(result.detections, [])
        self.assertIsNone(result.decision)

    def test_missing_image_raises(self):
        sorter = WasteSorter(model=_FakeModel([]))
        with self.assertRaises(FileNotFoundError):
            sorter.predict_image("does-not-exist.jpg")

    def test_invalid_conf_rejected(self):
        with self.assertRaises(ValueError):
            WasteSorter(conf=1.5, model=_FakeModel([]))


if __name__ == "__main__":
    unittest.main()
