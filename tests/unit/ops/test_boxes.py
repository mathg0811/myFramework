from __future__ import annotations

import numpy as np
import pytest

from visionarch.shared.ops.boxes import areas, clip_to_frame, iou_matrix, nms

pytestmark = pytest.mark.unit


def test_areas_and_inverted_boxes() -> None:
    np.testing.assert_allclose(areas(np.array([[0, 0, 2, 3], [5, 5, 4, 4]])), [6, 0])


def test_iou_matrix() -> None:
    a = np.array([[0, 0, 2, 2], [10, 10, 11, 11]], np.float32)
    b = np.array([[1, 1, 3, 3], [0, 0, 2, 2], [5, 5, 5, 5]], np.float32)
    iou = iou_matrix(a, b)
    assert iou.shape == (2, 3)
    assert iou[0, 0] == pytest.approx(1 / 7)
    assert iou[0, 1] == 1.0
    assert iou[0, 2] == 0.0  # zero-area box: no division by zero
    assert iou[1].max() == 0.0


def test_nms_keeps_best_and_respects_classes() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30], [0, 0, 10, 10]], np.float32)
    scores = np.array([0.9, 0.8, 0.7, 0.95], np.float32)
    np.testing.assert_array_equal(nms(boxes, scores, 0.5), [3, 2])
    classes = np.array([0, 0, 0, 1])
    np.testing.assert_array_equal(nms(boxes, scores, 0.5, classes), [3, 0, 2])
    assert nms(np.zeros((0, 4)), np.zeros(0), 0.5).size == 0
    np.testing.assert_array_equal(nms(boxes[:1], scores[:1], 0.5), [0])


def test_clip_to_frame() -> None:
    clipped = clip_to_frame(np.array([[-5, -5, 50, 50]]), 40, 30)
    np.testing.assert_array_equal(clipped, [[0, 0, 40, 30]])
    assert clipped.dtype == np.float32
