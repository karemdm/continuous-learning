import math

import numpy as np

from continuous_learning.ml.box_levels import (
    calibration_outcomes,
    level_of,
    score_calibration,
    validation_outcomes,
)
from continuous_learning.ml.box_predictions import PredictedBox


def line(image_id, boxes, complete=False, absent=()):
    objects = [{"kind": "box", "class": name, "bbox": list(bbox)} for name, bbox in boxes]
    return {"image_id": image_id, "objects": objects, "absent": list(absent), "complete": complete}


def test_outcomes_follow_the_open_world():
    lines = [
        line("open", [("c1", (0.1, 0.1, 0.2, 0.2))]),
        line("whole", [("c1", (0.1, 0.1, 0.2, 0.2))], complete=True),
        line("absent", [], absent=["c2"]),
    ]
    hit = PredictedBox("c1", (0.1, 0.1, 0.2, 0.2), 0.9)
    stray = PredictedBox("c1", (0.6, 0.6, 0.2, 0.2), 0.8)
    other = PredictedBox("c2", (0.6, 0.6, 0.2, 0.2), 0.7)
    predictions = {"open": [hit, stray, other], "whole": [stray, hit], "absent": [other, stray]}
    scores, right = validation_outcomes(lines, predictions)
    # open: the hit counts, the strays are unknown; whole: both count; absent: only the absent class counts
    assert scores.tolist() == [0.9, 0.9, 0.8, 0.7]
    assert right.tolist() == [1, 1, 0, 0]


def test_a_box_matches_one_reference_box_only():
    lines = [line("a", [("c1", (0.1, 0.1, 0.2, 0.2))], complete=True)]
    twin = [PredictedBox("c1", (0.1, 0.1, 0.2, 0.2), 0.9), PredictedBox("c1", (0.11, 0.1, 0.2, 0.2), 0.8)]
    _, right = validation_outcomes(lines, {"a": twin})
    assert right.tolist() == [1, 0]
    assert validation_outcomes(lines, {})[0].size == 0


def test_calibration_needs_enough_boxes():
    threshold, info = score_calibration(np.array([0.9] * 5), np.array([1] * 5))
    assert math.isinf(threshold) and info == {"status": "too_few_examples", "answers": 5, "precision": None}


def test_calibration_finds_the_lowest_score_still_precise_enough():
    scores = np.linspace(0.99, 0.5, 50)
    right = np.array([1] * 40 + [0] * 10)
    threshold, info = score_calibration(scores, right)
    assert info["status"] == "calibrated" and 40 <= info["answers"] < 50
    assert threshold == scores[info["answers"] - 1]
    assert info["precision"] >= 0.9


def test_calibration_says_when_no_score_is_precise_enough():
    threshold, info = score_calibration(np.linspace(0.9, 0.1, 20), np.array([0, 1] * 10))
    assert math.isinf(threshold) and info["status"] == "unreachable"


def test_level_of():
    assert level_of(0.8, 0.7) == "likely" and level_of(0.6, 0.7) == "uncertain"
    assert level_of(0.99, float("inf")) == "uncertain"


def test_calibration_outcomes_join_the_parts_in_order():
    scores, right = calibration_outcomes(
        (np.array([0.9, 0.2]), np.array([1, 0])), (np.array([0.7]), np.array([1]))
    )
    assert scores.tolist() == [0.9, 0.2, 0.7] and right.tolist() == [1, 0, 1]
    assert right.dtype == np.int64 and scores.dtype == np.float64
    empty = calibration_outcomes()
    assert empty[0].shape == (0,) and empty[1].shape == (0,)


def test_held_out_support_boxes_reach_likely_where_the_validation_alone_cannot():
    validation = (np.array([0.8, 0.6, 0.4]), np.array([1, 1, 0]))
    support = (np.linspace(0.95, 0.5, 12), np.array([1] * 11 + [0]))
    assert math.isinf(score_calibration(*validation)[0])
    threshold, info = score_calibration(*calibration_outcomes(validation, support))
    assert info["status"] == "calibrated" and 0.5 <= threshold <= 0.95
