"""The box measures of the DETR workers: centre boxes, IoU, average precision and mAP50."""

import numpy as np
import pytest

from continuous_learning.ml.workers._det_metrics import average_precision, iou, map50, to_centres


def test_to_centres_moves_the_corner_to_the_centre():
    assert np.allclose(to_centres(np.array([[0.1, 0.2, 0.4, 0.6]])), [[0.3, 0.5, 0.4, 0.6]])


def test_iou_is_one_on_the_same_box_and_zero_apart_or_empty():
    box = np.array([0.1, 0.1, 0.2, 0.2])
    others = np.array([[0.1, 0.1, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2], [0.0, 0.0, 0.0, 0.0]])
    assert iou(box, others).tolist() == pytest.approx([1.0, 0.0, 0.0])
    assert iou(np.zeros(4), np.zeros((1, 4))).tolist() == [0.0]


def test_average_precision_ranks_the_detections_by_score():
    assert average_precision([(0.9, True), (0.5, False)], 1) == pytest.approx(1.0)
    assert average_precision([(0.9, False), (0.5, True)], 1) == pytest.approx(0.5)
    assert average_precision([], 1) == 0.0 and average_precision([(0.9, True)], 0) == 0.0


def test_map50_counts_a_duplicate_as_a_false_positive():
    truth = {"a": (np.array([[0.1, 0.1, 0.2, 0.2]], np.float32), np.array([0]))}
    box = np.array([[0.1, 0.1, 0.2, 0.2], [0.1, 0.1, 0.2, 0.2]], np.float32)
    found = {"a": (box, np.array([0, 0]), np.array([0.9, 0.8], np.float32))}
    assert map50(truth, found, 2) == pytest.approx(1.0)
    assert map50(truth, {}, 2) == 0.0
    assert map50({}, found, 2) == 0.0
