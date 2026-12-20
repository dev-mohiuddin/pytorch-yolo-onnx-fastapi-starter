"""Offline tests for pre/post-processing (no model download needed).

Run:  python -m unittest discover -s tests -v
"""
import unittest

import numpy as np

from yolo_onnx import letterbox, nms, postprocess, preprocess


class PreprocessTests(unittest.TestCase):
    def test_letterbox_landscape(self):
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        padded, scale, (px, py) = letterbox(img, 640)
        self.assertEqual(padded.shape, (640, 640, 3))
        self.assertAlmostEqual(scale, 0.5)
        self.assertEqual(px, 0)
        self.assertEqual(py, 140)

    def test_preprocess_tensor(self):
        img = np.zeros((100, 50, 3), dtype=np.uint8)
        x, _, _ = preprocess(img, 640)
        self.assertEqual(x.shape, (1, 3, 640, 640))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(x.flags["C_CONTIGUOUS"])


class NmsTests(unittest.TestCase):
    def test_suppresses_overlap(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        self.assertEqual(nms(boxes, scores, 0.45), [0, 2])

    def test_empty(self):
        self.assertEqual(nms(np.zeros((0, 4)), np.zeros((0,)), 0.5), [])


class PostprocessTests(unittest.TestCase):
    def _raw(self, rows):
        # rows: list of [cx, cy, w, h, score_cls0, score_cls1] -> shape (1, 6, N)
        return np.array(rows, dtype=np.float32).T[None]

    def test_maps_back_to_original_coordinates(self):
        # portrait image 100x50 padded to 640: scale 6.4, pad_x = (640-320)/2 = 160
        raw = self._raw([[320, 320, 64, 64, 0.9, 0.1]])
        dets = postprocess(raw, scale=6.4, pad=(160, 0), orig_shape=(100, 50), class_names={0: "a", 1: "b"})
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["label"], "a")
        self.assertEqual(dets[0]["box"], [20.0, 45.0, 30.0, 55.0])

    def test_confidence_filter(self):
        raw = self._raw([[100, 100, 20, 20, 0.1, 0.05]])
        self.assertEqual(postprocess(raw, 1.0, (0, 0), (640, 640), conf_thres=0.25), [])

    def test_different_classes_do_not_suppress(self):
        raw = self._raw([
            [100, 100, 20, 20, 0.9, 0.0],
            [100, 100, 20, 20, 0.0, 0.8],
        ])
        dets = postprocess(raw, 1.0, (0, 0), (640, 640))
        self.assertEqual(sorted(d["class_id"] for d in dets), [0, 1])


if __name__ == "__main__":
    unittest.main()
