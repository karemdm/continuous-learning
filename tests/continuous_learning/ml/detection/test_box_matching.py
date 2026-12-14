"""Golden tests of the COCO-style AP: small fixtures whose AP is worked out by hand in each docstring.

Recall points are 0, 0.01 ... 1 (101). When the recall reaches ``r`` with precision ``p`` and no further
recall is reached, the points up to ``r`` have precision ``p`` and the points above ``r`` have 0.
"""

import numpy as np
import pytest

from continuous_learning.ml.detection.box_matching import (
    IGNORED,
    IOU_THRESHOLDS,
    UNMATCHED,
    Detection,
    ImageBoxes,
    Reference,
    average_precision,
    interpolated_ap,
    iou_matrix,
    match_boxes,
    match_dataset,
)


def square(slot: int, width: float = 20.0) -> list[float]:
    """Give a box of height 1 on its own place of the image (``slot`` boxes never overlap)."""
    return [100.0 * slot, 0.0, width, 1.0]


def image(name: str, references: list[Reference], predictions: list[Detection]) -> ImageBoxes:
    """Build an image."""
    return ImageBoxes(name, references, predictions)


def test_the_thresholds_are_the_coco_ones():
    assert IOU_THRESHOLDS == (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def test_perfect_predictions_give_one():
    """Every reference found with the exact box and no extra prediction: precision 1 at every recall."""
    images = [
        image(
            "a",
            [Reference("c", square(0)), Reference("c", square(1))],
            [Detection("c", square(0), 0.9), Detection("c", square(1), 0.8)],
        ),
        image("b", [Reference("c", square(0))], [Detection("c", square(0), 0.7)]),
    ]
    summary = average_precision(images)
    assert summary.map50 == 1.0 and summary.map50_95 == 1.0
    assert [(row.label, row.ap50, row.images, row.instances) for row in summary.classes] == [("c", 1.0, 2, 3)]


def test_one_miss():
    """Two references, one found (precision 1 at recall 0.5, nothing above).

    Points 0.00 ... 0.50 are 51 points with precision 1, the other 50 points are 0: AP = 51 / 101.
    """
    images = [
        image("a", [Reference("c", square(0)), Reference("c", square(1))], [Detection("c", square(0), 0.9)])
    ]
    summary = average_precision(images)
    assert summary.map50 == pytest.approx(51 / 101)
    assert summary.map50_95 == pytest.approx(51 / 101)


def test_a_false_positive_with_a_higher_score():
    """One reference; the false positive (0.9, in another image) comes before the hit (0.8).

    In score order: false positive, hit. Precision 0 then 1/2; recall 0 then 1. The envelope is 0.5 up to
    recall 1, so all 101 points have precision 0.5: AP = 0.5.
    """
    images = [
        image("a", [Reference("c", square(0))], [Detection("c", square(0), 0.8)]),
        image("b", [], [Detection("c", square(0), 0.9)]),
    ]
    assert average_precision(images).map50 == pytest.approx(0.5)


def test_a_false_positive_after_the_hit_changes_nothing():
    """The hit (0.9) reaches recall 1 with precision 1 before the false positive (0.8): AP = 1."""
    images = [
        image("a", [Reference("c", square(0))], [Detection("c", square(0), 0.9)]),
        image("b", [], [Detection("c", square(0), 0.8)]),
    ]
    assert average_precision(images).map50 == pytest.approx(1.0)


def test_two_classes_are_averaged():
    """Class a is perfect (AP 1). Class b has two references and finds one (AP 51 / 101).

    mAP = (1 + 51 / 101) / 2.
    """
    images = [
        image(
            "a",
            [Reference("a", square(0)), Reference("b", square(1)), Reference("b", square(2))],
            [Detection("a", square(0), 0.9), Detection("b", square(1), 0.8)],
        )
    ]
    summary = average_precision(images)
    expected = (1 + 51 / 101) / 2
    assert summary.map50 == pytest.approx(expected)
    assert [row.label for row in summary.classes] == ["a", "b"]
    assert [row.instances for row in summary.classes] == [1, 2]


def test_a_prediction_of_another_class_is_a_miss_and_a_false_positive():
    """The box is right but the class is wrong: class a finds nothing (AP 0), class b has no reference."""
    images = [image("a", [Reference("a", square(0))], [Detection("b", square(0), 0.9)])]
    summary = average_precision(images)
    assert summary.map50 == 0.0
    assert [row.label for row in summary.classes] == ["a"]


def test_iou_exactly_at_the_threshold_matches():
    """Reference 20 wide, prediction 10 wide inside it: IoU = 10 / 20 = 0.5 exactly.

    It is a hit at 0.50 (AP 1) and a miss at the other nine thresholds (AP 0): mAP50 = 1, mAP50-95 = 0.1.
    """
    images = [image("a", [Reference("c", square(0))], [Detection("c", square(0, width=10.0), 0.9)])]
    summary = average_precision(images)
    assert summary.map50 == pytest.approx(1.0)
    assert summary.map50_95 == pytest.approx(0.1)


def test_iou_at_the_last_threshold_matches_all_ten():
    """Prediction 19 wide inside a 20 wide reference: IoU = 19 / 20 = 0.95, a hit at all ten thresholds."""
    images = [image("a", [Reference("c", square(0))], [Detection("c", square(0, width=19.0), 0.9)])]
    assert average_precision(images).map50_95 == pytest.approx(1.0)


def test_iou_between_thresholds():
    """Prediction 18 wide inside a 20 wide reference: IoU 0.9, a hit at nine thresholds: 0.5 ... 0.9."""
    images = [image("a", [Reference("c", square(0))], [Detection("c", square(0, width=18.0), 0.9)])]
    assert average_precision(images).map50_95 == pytest.approx(0.9)


def test_iou_below_the_first_threshold_misses():
    """Prediction 9 wide inside a 20 wide reference: IoU 0.45, never a hit."""
    images = [image("a", [Reference("c", square(0))], [Detection("c", square(0, width=9.0), 0.9)])]
    assert average_precision(images).map50 == 0.0


def test_a_crowd_of_duplicates_matches_one_reference_once():
    """Five identical predictions on one reference: one hit and four false positives.

    The hit has the best score, so recall 1 is reached with precision 1: AP = 1. Matching counts one true
    positive and four false positives at every threshold.
    """
    predictions = [Detection("c", square(0), score) for score in (0.9, 0.8, 0.7, 0.6, 0.5)]
    images = [image("a", [Reference("c", square(0))], predictions)]
    assert average_precision(images).map50 == pytest.approx(1.0)
    (matches,) = match_dataset(images)
    assert matches.matched[0].tolist() == [True, False, False, False, False]


def test_a_crowd_with_the_hit_last():
    """Four duplicates a bit off (IoU 0.4) with higher scores, the exact one last: precision 1/5 at recall 1.

    The envelope is 0.2 up to recall 1: AP = 0.2.
    """
    predictions = [Detection("c", square(0, width=8.0), 0.9 - 0.1 * step) for step in range(4)]
    predictions.append(Detection("c", square(0), 0.1))
    images = [image("a", [Reference("c", square(0))], predictions)]
    assert average_precision(images).map50 == pytest.approx(0.2)


def test_matching_is_greedy_by_score_and_takes_the_best_iou():
    """The best prediction takes the reference box with the highest IoU; the next one takes what is left."""
    iou = np.array([[0.6, 0.9], [0.8, 0.1]])
    assert match_boxes(iou, [0.5])[0].tolist() == [1, 0]
    # both want box 0; the first (best score) takes it and the second has only IoU 0 left
    assert match_boxes(np.array([[0.9, 0.8], [0.9, 0.0]]), [0.5])[0].tolist() == [0, UNMATCHED]


def test_matching_without_boxes():
    assert match_boxes(np.zeros((0, 2)), [0.5]).shape == (1, 0)
    assert match_boxes(np.zeros((2, 0)), [0.5]).tolist() == [[UNMATCHED, UNMATCHED]]


def test_ties_go_to_the_last_reference_box_as_in_coco():
    assert match_boxes(np.array([[0.7, 0.7]]), [0.5])[0].tolist() == [1]


def test_the_best_predictions_per_image_and_class_are_kept():
    """With ``max_detections`` 2 only the two best predictions count (the third could have been a hit)."""
    predictions = [
        Detection("c", square(1), 0.9),
        Detection("c", square(2), 0.8),
        Detection("c", square(0), 0.7),
    ]
    images = [image("a", [Reference("c", square(0))], predictions)]
    assert average_precision(images, max_detections=2).map50 == 0.0
    assert average_precision(images, max_detections=3).map50 == pytest.approx(1 / 3)


def test_no_reference_boxes_means_no_ap():
    summary = average_precision([image("a", [], [Detection("c", square(0), 0.9)])])
    assert np.isnan(summary.map50) and np.isnan(summary.map50_95) and summary.classes == ()
    assert np.isnan(interpolated_ap(np.zeros((2, 3), dtype=bool), 0)).all()
    assert average_precision([]).classes == ()


def test_references_without_predictions_give_zero():
    summary = average_precision([image("a", [Reference("c", square(0))], [])])
    assert summary.map50 == 0.0 and summary.classes[0].instances == 1


def test_iou_matrix():
    boxes = np.array([[0.0, 0.0, 2.0, 2.0], [10.0, 10.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    result = iou_matrix(boxes, boxes[:2])
    assert result[0].tolist() == [1.0, 0.0] and result[1].tolist() == [0.0, 1.0]
    assert result[2].tolist() == [0.0, 0.0]  # an empty box has no union with anything
    half = iou_matrix(np.array([[1.0, 0.0, 2.0, 2.0]]), boxes[:1])
    assert half[0, 0] == pytest.approx(2 / 6)


def test_the_matches_remember_image_prediction_and_reference():
    """The bookkeeping the errors view needs: which prediction of which image took which reference box."""
    images = [
        image("a", [Reference("c", square(0)), Reference("c", square(1))], [Detection("c", square(1), 0.8)]),
        image(
            "b", [Reference("c", square(0))], [Detection("c", square(2), 0.9), Detection("c", square(0), 0.7)]
        ),
    ]
    (matches,) = match_dataset(images)
    assert matches.image.tolist() == [1, 0, 1]  # by score: 0.9 (b), 0.8 (a), 0.7 (b)
    assert matches.prediction.tolist() == [0, 0, 1]
    assert matches.reference[0].tolist() == [UNMATCHED, 1, 0]
    assert matches.references.tolist() == [2, 1]


def random_images(seed: int) -> list[ImageBoxes]:
    """Build images with jittered hits, misses and false positives of two classes."""
    rng = np.random.default_rng(seed)
    images = []
    for number in range(12):
        references = []
        predictions = []
        for slot in range(int(rng.integers(0, 5))):
            label = str(rng.choice(["a", "b"]))
            box = [100.0 * slot, 0.0, 20.0, 10.0]
            references.append(Reference(label, box))
            if rng.random() < 0.8:
                jitter = rng.normal(0, 2.0, size=4)
                predictions.append(Detection(label, list(np.array(box) + jitter), float(rng.random())))
        for _ in range(int(rng.integers(0, 3))):
            predictions.append(
                Detection(str(rng.choice(["a", "b"])), [900.0, 0.0, 20.0, 10.0], float(rng.random()))
            )
        images.append(ImageBoxes(f"i{number}", references, predictions))
    return images


@pytest.mark.parametrize("seed", range(8))
def test_ap_stays_between_zero_and_one(seed):
    summary = average_precision(random_images(seed))
    for value in (summary.map50, summary.map50_95, *(row.ap50 for row in summary.classes)):
        assert 0.0 <= value <= 1.0
    assert summary.map50_95 <= summary.map50 + 1e-12


@pytest.mark.parametrize("seed", range(8))
def test_removing_a_false_positive_never_lowers_ap50(seed):
    images = random_images(seed)
    before = average_precision(images).map50
    for matches in match_dataset(images):
        for position in np.flatnonzero(~matches.matched[0]):
            owner = images[int(matches.image[position])]
            drop = int(matches.prediction[position])
            kept = [item for index, item in enumerate(owner.predictions) if index != drop]
            changed = [
                ImageBoxes(item.image_id, item.references, kept) if item is owner else item for item in images
            ]
            assert average_precision(changed).map50 >= before - 1e-12


def test_the_order_of_the_input_does_not_change_ap():
    images = random_images(3)
    reordered = [
        ImageBoxes(item.image_id, item.references[::-1], item.predictions[::-1]) for item in reversed(images)
    ]
    assert average_precision(reordered).map50 == pytest.approx(average_precision(images).map50)


def test_a_prediction_on_a_difficult_box_is_ignored_and_the_box_is_not_a_miss():
    refs = [Reference("a", square(0)), Reference("a", square(1), difficult=True)]
    guesses = [Detection("a", square(0), 0.9), Detection("a", square(1), 0.8), Detection("a", square(2), 0.7)]
    [found] = match_dataset([image("i", refs, guesses)], thresholds=(0.5,))
    assert found.reference[0].tolist() == [0, IGNORED, UNMATCHED]
    assert found.references.tolist() == [1]  # the difficult box is not counted
    assert found.matched[0].tolist() == [True, False, False]
    assert found.ignored[0].tolist() == [False, True, False]


def test_many_predictions_may_fall_on_one_difficult_box_and_none_is_a_false_positive():
    refs = [Reference("a", square(0), difficult=True)]
    guesses = [Detection("a", square(0), 0.9), Detection("a", square(0), 0.8)]
    [found] = match_dataset([image("i", refs, guesses)])
    assert (found.reference == IGNORED).all() and found.references.tolist() == [0]


def test_a_difficult_box_is_only_a_second_choice_for_a_prediction():
    refs = [Reference("a", square(0), difficult=True), Reference("a", square(0))]
    [found] = match_dataset([image("i", refs, [Detection("a", square(0), 0.9)])], thresholds=(0.5,))
    assert found.reference[0].tolist() == [1] and found.references.tolist() == [1]


def test_leaving_difficult_boxes_out_raises_ap_exactly_by_dropping_their_effect():
    kept = [Reference("a", square(slot)) for slot in range(2)]
    guesses = [Detection("a", square(0), 0.9), Detection("a", square(1), 0.8), Detection("a", square(2), 0.7)]
    counted = average_precision([image("i", [*kept, Reference("a", square(2))], guesses)])
    left_out = average_precision([image("i", [*kept, Reference("a", square(2), difficult=True)], guesses)])
    without = average_precision([image("i", kept, guesses[:2])])
    assert counted.map50 == pytest.approx(1.0)
    assert left_out.map50 == pytest.approx(without.map50) == pytest.approx(1.0)
    assert left_out.classes[0].instances == 2


def test_a_missed_difficult_box_does_not_lower_ap_and_a_false_alarm_still_does():
    refs = [Reference("a", square(0)), Reference("a", square(1), difficult=True)]
    only_first = average_precision([image("i", refs, [Detection("a", square(0), 0.9)])])
    assert only_first.map50 == pytest.approx(1.0)
    alarm = average_precision(
        [image("i", refs, [Detection("a", square(5), 0.95), Detection("a", square(0), 0.9)])]
    )
    assert alarm.map50 < 1.0
