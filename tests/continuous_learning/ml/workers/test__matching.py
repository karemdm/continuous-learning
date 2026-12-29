import numpy as np

from continuous_learning.ml.workers import _matching as matching
from continuous_learning.ml.workers._common import normalise


def unit(*values):
    return normalise(np.asarray([values], dtype=np.float32))[0]


def test_mask_weights_give_the_covered_share_of_each_patch():
    mask = np.zeros((8, 8), dtype=bool)
    mask[:4, :4] = True
    weights = matching.mask_weights(mask, (2, 2))
    assert np.allclose(weights, [[1.0, 0.0], [0.0, 0.0]])


def test_pool_averages_the_tokens_under_the_mask_and_falls_back_to_the_peak():
    patches = np.zeros((2, 2, 2), dtype=np.float32)
    patches[0, 0] = [1.0, 0.0]
    patches[1, 1] = [0.0, 1.0]
    assert np.allclose(matching.pool(patches, np.asarray([[1.0, 0.0], [0.0, 1.0]])), unit(1.0, 1.0))
    assert np.allclose(matching.pool(patches, np.zeros((2, 2))), [1.0, 0.0])


def test_box_mask_fills_the_rectangle_inside_the_image():
    mask = matching.box_mask([1, 2, 30, 4], 5, 6)
    assert mask.sum() == 5 * 2 and mask[2:4, 1:].all()


def test_top_k_mean_averages_the_largest_values():
    found = matching.top_k_mean(np.asarray([[0.1, 0.9, 0.5]]), 2)
    assert np.allclose(found, [0.7])
    assert np.allclose(matching.top_k_mean(np.zeros((2, 0)), 3), [-1.0, -1.0])


def bank(negatives=None):
    vectors = np.stack([unit(1.0, 0.0, 0.0), unit(0.0, 1.0, 0.0)])
    empty = np.zeros((0, 3), dtype=np.float32)
    return matching.Bank(
        ["a", "b"],
        vectors,
        np.asarray([0, 1]),
        ["i1", "i2"],
        empty if negatives is None else negatives,
        [] if negatives is None else ["i3"] * len(negatives),
    )


def test_class_scores_pick_the_best_class_and_a_score_from_0_to_1():
    regions = np.stack([unit(1.0, 0.1, 0.0), unit(0.1, 1.0, 0.0), unit(0.0, 0.0, 1.0)])
    best, scores = matching.class_scores(regions, bank(), 5)
    assert list(best[:2]) == [0, 1]
    assert scores[0] > 0.99 and scores[2] < 0.01
    assert np.all((scores >= 0) & (scores <= 1))


def test_negatives_lower_the_score_of_a_region_like_them():
    region = np.stack([unit(1.0, 0.0, 1.0)])
    _, plain = matching.class_scores(region, bank(), 5)
    _, against = matching.class_scores(region, bank(np.stack([unit(0.0, 0.0, 1.0)])), 5)
    assert against[0] < plain[0]


def test_class_scores_without_exemplars_give_no_class():
    empty = matching.Bank(["a"], np.zeros((0, 3), np.float32), np.zeros(0, np.int64))
    best, scores = matching.class_scores(np.stack([unit(1.0, 0.0, 0.0)]), empty, 5)
    assert list(best) == [-1] and list(scores) == [0.0]


def test_without_leaves_out_one_support_image():
    found = bank(np.stack([unit(0.0, 0.0, 1.0)])).without("i1")
    assert found.sources == ["i2"] and found.vectors.shape == (1, 3) and found.negatives.shape == (1, 3)
    assert bank(np.stack([unit(0.0, 0.0, 1.0)])).without("i3").negatives.shape == (0, 3)


def test_iou_and_suppression_per_class():
    boxes = np.asarray([[0, 0, 0.5, 0.5], [0.01, 0, 0.5, 0.5], [0.01, 0, 0.5, 0.5]], dtype=np.float32)
    assert np.isclose(matching.iou_matrix(boxes[:1], boxes[:1])[0, 0], 1.0)
    assert matching.iou_matrix(boxes[:0], boxes).shape == (0, 3)
    kept = matching.suppress(boxes, np.asarray([0, 0, 1]), np.asarray([0.9, 0.8, 0.7]), 0.5)
    assert kept == [0, 2]


def test_count_matches_is_one_to_one_and_by_class():
    truth = np.asarray([[0, 0, 0.5, 0.5]], dtype=np.float32)
    boxes = np.asarray([[0, 0, 0.5, 0.5], [0, 0, 0.5, 0.5]], dtype=np.float32)
    assert matching.count_matches(boxes, np.asarray([0, 0]), truth, np.asarray([0])) == 1
    assert matching.count_matches(boxes, np.asarray([1, 1]), truth, np.asarray([0])) == 0


def support_image(complete=True):
    boxes = np.asarray([[0, 0, 0.4, 0.4], [0.6, 0.6, 0.3, 0.3]], dtype=np.float32)
    return matching.SupportImage(
        "i1",
        boxes,
        np.asarray([0, 0]),
        np.asarray([0.9, 0.35], dtype=np.float32),
        boxes[:1],
        np.asarray([0]),
        complete,
    )


def test_tune_keeps_the_threshold_that_separates_the_right_box_from_the_wrong_one():
    tuned = matching.tune([support_image()])
    assert 0.35 < tuned["score_threshold"] <= 0.9 and tuned["f1"] == 1.0


def test_tune_keeps_a_threshold_and_an_nms_iou_the_person_chose():
    tuned = matching.tune([support_image()], 0.25, 0.45)
    assert tuned["score_threshold"] == 0.25 and tuned["nms_iou"] == 0.45


def test_tune_leaves_out_a_part_that_scores_above_the_whole_object():
    boxes = np.asarray([[0.1, 0.1, 0.6, 0.6], [0.2, 0.2, 0.1, 0.1]], dtype=np.float32)
    whole = matching.SupportImage(
        "i1", boxes, np.asarray([0, 0]), np.asarray([0.6, 0.95]), boxes[:1], np.asarray([0]), True
    )
    tuned = matching.tune([whole])
    assert tuned["f1"] == 1.0 and tuned["score_threshold"] <= 0.6


def test_tune_without_any_hit_keeps_the_defaults():
    image = support_image()
    missed = matching.SupportImage(
        "i1", image.boxes, np.asarray([1, 1]), image.scores, image.truth, image.truth_labels, True
    )
    tuned = matching.tune([missed])
    assert tuned == {
        "score_threshold": matching.DEFAULT_THRESHOLD,
        "nms_iou": matching.DEFAULT_NMS,
        "f1": 0.0,
    }


def test_negatives_of_a_complete_image_touch_no_box():
    boxes = np.asarray([[0, 0, 0.4, 0.4], [0.6, 0.6, 0.3, 0.3]], dtype=np.float32)
    assert list(matching.negatives_of(boxes, boxes[:1])) == [False, True]
    assert list(matching.negatives_of(boxes, np.zeros((0, 4)))) == [True, True]


def test_guided_points_start_at_the_most_alike_patch_and_spread_out():
    grid = np.zeros((8, 8, 2), dtype=np.float32)
    grid[..., 1] = 1.0
    grid[2, 5] = [1.0, 0.0]
    grid[2, 6] = [0.9, 0.1]
    grid[7, 0] = [0.8, 0.2]
    points = matching.guided_points(grid, np.asarray([unit(1.0, 0.0)]), count=2)
    assert points.tolist() == [[2, 5], [7, 0]]  # (2, 6) is too close to the first prompt


def test_guided_points_need_exemplars_of_the_same_size():
    grid = np.ones((4, 4, 2), dtype=np.float32)
    assert matching.guided_points(grid, np.zeros((0, 2), np.float32)).shape == (0, 2)
    assert matching.guided_points(grid, np.asarray([unit(1.0, 0.0, 0.0)])).shape == (0, 2)


def test_a_negative_as_alike_as_the_exemplars_is_doubtful():
    exemplars = np.asarray([unit(1.0, 0.1), unit(1.0, -0.1)])
    negatives = np.asarray([unit(1.0, 0.0), unit(0.0, 1.0)])
    assert matching.doubtful_negatives(negatives, exemplars).tolist() == [True, False]


def test_doubtful_negatives_need_two_exemplars():
    negatives = np.asarray([unit(1.0, 0.0)])
    assert not matching.doubtful_negatives(negatives, np.asarray([unit(1.0, 0.0)])).any()
    assert matching.doubtful_negatives(np.zeros((0, 2), np.float32), np.eye(2, dtype=np.float32)).shape == (
        0,
    )
