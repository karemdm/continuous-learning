import numpy as np
import pytest

from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN
from continuous_learning.ml.anomaly import order
from continuous_learning.ml.anomaly.anomaly import Threshold
from continuous_learning.ml.embeddings.heads import DONT_KNOW_FROM
from continuous_learning.ml.embeddings.ranking import LOOKS_NEW, UNSURE, VARIETY

DIM = 8
THRESHOLD = Threshold(0.5, 0.3, 20)


def unit(rows):
    rows = np.asarray(rows, dtype=np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def around(centre, count, spread, seed):
    """``count`` unit vectors near ``centre``."""
    rng = np.random.default_rng(seed)
    return unit(np.asarray(centre, dtype=np.float32) + spread * rng.standard_normal((count, DIM)))


def axis(index):
    row = np.zeros(DIM, dtype=np.float32)
    row[index] = 1.0
    return row


def test_closeness_is_the_distance_to_the_threshold_in_units_of_t_minus_m():
    found = order.closeness(np.asarray([0.5, 0.7, 0.1]), THRESHOLD)
    assert np.allclose(found, [0.0, 1.0, 2.0])
    assert np.allclose(order.closeness(np.asarray([0.7]), Threshold(0.5, 0.6, 20)), [0.2])
    with pytest.raises(ValueError):
        order.closeness(np.asarray([0.7]), Threshold(None, None, 2))


def test_looks_new_needs_enough_normal_images_and_follows_their_spread():
    normal = around(axis(0), DONT_KNOW_FROM, 0.05, 1)
    assert order.looks_new_limit(normal[:-1]) is None
    limit = order.looks_new_limit(normal)
    assert limit is not None and 0 < limit < 0.1


def test_images_closest_to_the_threshold_come_first_and_say_unsure():
    normal = around(axis(0), 10, 0.05, 1)
    candidates = np.vstack([normal, normal[:2]])  # they all look like the Normal images
    scores = np.linspace(0.0, 1.1, 12)  # row 5 is on the threshold 0.5, rows 4 and 6 next to it
    levels = [UNCERTAIN if abs(value - 0.5) < 0.3 else LIKELY for value in scores]
    ids = [f"i{row:02d}" for row in range(12)]
    found = order.anomaly_order(
        ids, candidates, scores, levels, THRESHOLD, normal, normal, ids, pool=2, limit=4
    )
    assert [image_id for image_id, _ in found][:3] in (["i05", "i04", "i06"], ["i04", "i05", "i06"])
    assert dict(found)["i05"] == UNSURE and sorted(image_id for image_id, _ in found) == ids
    assert dict(found)["i00"] is None  # Likely, after the part ordered with spread


def test_an_image_far_from_every_normal_image_comes_first_and_looks_new():
    normal = around(axis(0), 10, 0.05, 1)
    candidates = np.vstack([normal[:5], unit([axis(3)])])
    scores = np.asarray([0.5, 0.52, 0.48, 0.55, 0.45, 2.0])  # the new one is far from the threshold
    ids = [f"i{row}" for row in range(6)]
    found = order.anomaly_order(
        ids, candidates, scores, [UNCERTAIN] * 6, THRESHOLD, normal, normal, ids, pool=6
    )
    assert found[0] == ("i5", LOOKS_NEW)
    assert {reason for _, reason in found[1:]} == {UNSURE}


def test_without_a_threshold_the_order_is_farthest_first_from_the_labelled_images():
    labelled = unit([axis(0), axis(1)])
    candidates = unit([axis(0) + 0.01 * axis(2), axis(2), axis(1) + 0.01 * axis(2)])
    found = order.anomaly_order(
        ["near0", "new", "near1"],
        candidates,
        np.zeros(3),
        [],
        Threshold(None, None, 2),
        labelled[:1],
        labelled,
        ["a", "b", "c"],
    )
    assert found[0] == ("new", VARIETY) and {reason for _, reason in found} == {VARIETY}


def test_lengths_must_agree_and_no_candidate_gives_no_order():
    vectors = unit([axis(0), axis(1)])
    with pytest.raises(ValueError):
        order.anomaly_order(["a"], vectors, np.zeros(2), [], THRESHOLD, vectors, vectors, ["a"])
    with pytest.raises(ValueError):
        order.anomaly_order(
            ["a", "b"], vectors, np.zeros(2), [LIKELY], THRESHOLD, vectors, vectors, ["a", "b"]
        )
    empty = np.zeros((0, DIM), dtype=np.float32)
    assert order.anomaly_order([], empty, np.zeros(0), [], THRESHOLD, vectors, vectors, []) == []
