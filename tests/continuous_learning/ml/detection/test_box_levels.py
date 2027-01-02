import math

import numpy as np

from continuous_learning.ml.detection.box_levels import (
    calibration_outcomes,
    level_of,
    missing_images,
    needed_answers,
    score_calibration,
    validation_outcomes,
    wrong_too_often,
)
from continuous_learning.ml.detection.box_predictions import PredictedBox


def line(image_id, boxes, complete=False, absent=()):
    objects = [{"kind": "box", "class": name, "bbox": list(bbox)} for name, bbox in boxes]
    return {"image_id": image_id, "objects": objects, "absent": list(absent), "complete": complete}


def test_outcomes_count_only_where_a_wrong_box_would_be_seen():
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
    # open: nothing counts, not even the hit (a wrong box could not be seen there); whole: both count;
    # absent: only the absent class counts
    assert scores.tolist() == [0.9, 0.8, 0.7]
    assert right.tolist() == [1, 0, 0]


def test_right_boxes_of_open_images_never_make_likely_reachable():
    # every box matches on images nobody marked complete: they say nothing about the wrong boxes
    lines = [line(f"i{n}", [("c1", (0.1, 0.1, 0.2, 0.2))]) for n in range(30)]
    hit = {f"i{n}": [PredictedBox("c1", (0.1, 0.1, 0.2, 0.2), 0.9)] for n in range(30)}
    scores, _ = validation_outcomes(lines, hit)
    assert scores.size == 0
    assert score_calibration(scores, np.zeros(0, dtype=np.int64))[1]["status"] == "too_few_examples"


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
    threshold, info = score_calibration(np.linspace(0.9, 0.1, 40), np.array([0, 1] * 20))
    assert math.isinf(threshold) and info["status"] == "unreachable"


def test_fewer_boxes_than_any_likely_needs_are_too_few_even_when_all_are_right():
    # 20 right boxes cannot back Likely whatever they are: more checked images can, so it is not unreachable
    threshold, info = score_calibration(np.linspace(0.95, 0.9, 20), np.ones(20, dtype=np.int64))
    assert math.isinf(threshold) and info == {"status": "too_few_examples", "answers": 20, "precision": None}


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
    support = (np.linspace(0.95, 0.5, 45), np.array([1] * 44 + [0]))  # one wrong: 42 boxes needed at least
    assert math.isinf(score_calibration(*validation)[0])
    threshold, info = score_calibration(*calibration_outcomes(validation, support))
    assert info["status"] == "calibrated" and 0.5 <= threshold <= 0.95


def test_needed_answers_grow_as_the_share_nears_the_precision():
    assert needed_answers(1.0, 0) == 30  # all right: the bound of the first sequence needs 30 boxes
    assert needed_answers(1.0, 40) == 40  # never below the boxes there are
    assert needed_answers(0.95, 0) > needed_answers(1.0, 0)
    assert needed_answers(0.99, 0) < needed_answers(0.95, 0)
    assert needed_answers(0.9, 0) is None and needed_answers(0.5, 0) is None
    assert needed_answers(0.9000001, 0) is None  # beyond the most boxes looked at


def test_missing_images_follow_the_rate_of_known_boxes_per_image():
    # 4 right boxes from 8 images: 30 boxes are needed, so 26 more at half a box per image is 52 images
    assert missing_images(np.array([0.9, 0.8, 0.7, 0.6]), np.array([1, 1, 1, 1]), 8) == 52
    assert missing_images(np.array([0.9]), np.array([1]), 1) == 29


def test_missing_images_count_from_the_best_scores_only():
    # the 6 best are right; the 6 below are wrong: the best part must reach 30 boxes, so the whole 60
    scores = np.linspace(0.95, 0.4, 12)
    right = np.array([1] * 6 + [0] * 6)
    assert math.isinf(score_calibration(scores, right)[0])
    assert missing_images(scores, right, 12) == 48


def test_missing_images_give_no_number_when_more_of_the_same_would_not_be_enough():
    assert missing_images(np.array([0.9, 0.8, 0.7]), np.array([0, 1, 1]), 3) is None
    assert missing_images(np.linspace(0.9, 0.1, 20), np.array([0, 1] * 10), 10) is None
    assert missing_images(np.zeros(0), np.zeros(0, dtype=np.int64), 5) is None
    assert missing_images(np.array([0.9]), np.array([1]), 0) is None
    assert missing_images(np.array([0.9]), np.array([1]), 500) is None  # past the most images


def test_too_few_boxes_whose_best_ones_are_wrong_too_often_are_told_apart_from_too_few():
    # 16 known boxes, one right: too few for the rule, and no number of images of the same kind would help
    scores = np.linspace(0.9, 0.3, 16)
    right = np.array([0] * 8 + [1] + [0] * 7)
    assert score_calibration(scores, right)[1]["status"] == "too_few_examples"
    assert missing_images(scores, right, 14) is None
    assert wrong_too_often(scores, right)
    # the best boxes right: only the count is missing
    assert not wrong_too_often(np.array([0.9, 0.8, 0.7]), np.array([1, 1, 0]))
    assert not wrong_too_often(np.zeros(0), np.zeros(0, dtype=np.int64))
    # a tie at the top counts as one score: one right and one wrong is a share of 0.5
    assert wrong_too_often(np.array([0.9, 0.9, 0.5]), np.array([1, 0, 1]))


def test_calibration_holds_the_promised_share_on_new_boxes():
    # precision rises with the score; the threshold chosen on 100 boxes is checked on many new ones
    rng = np.random.default_rng(0)
    fresh = rng.random(100_000)
    fresh_right = rng.random(fresh.size) < 0.7 + 0.3 * fresh
    shares = []
    for _ in range(300):
        scores = rng.random(100)
        right = (rng.random(100) < 0.7 + 0.3 * scores).astype(np.int64)
        threshold, _ = score_calibration(scores, right)
        if math.isfinite(threshold):
            shares.append(fresh_right[fresh >= threshold].mean())
    assert len(shares) > 50 and np.mean(np.array(shares) < 0.9) <= 0.05


def test_calibration_stops_at_the_first_score_not_precise_enough():
    scores = np.linspace(0.99, 0.01, 185)
    right = np.array([1] * 30 + [0] * 5 + [1] * 150)  # the 185 together pass, the first 35 do not
    threshold, info = score_calibration(scores, right)
    assert info["status"] == "calibrated" and info["answers"] < 35
    assert threshold > scores[34]
