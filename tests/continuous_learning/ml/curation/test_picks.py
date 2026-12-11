import numpy as np

from continuous_learning.ml.curation.picks import Pick, centre_distance, farthest_first


def unit(*rows):
    matrix = np.array(rows, dtype=np.float64)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def test_the_first_pick_is_the_furthest_from_the_taught_and_the_next_spread_out():
    taught = unit([1, 0, 0])
    ids = ["near", "mid", "far", "far2"]
    vectors = unit([1, 0.05, 0], [1, 1, 0], [0, 1, 0], [0, 1, 0.1])
    picks = farthest_first(ids, vectors, taught, {}, 3)
    assert [pick.image_id for pick in picks][0] in ("far", "far2")
    assert [pick.image_id for pick in picks][1:] != ["far2" if picks[0].image_id == "far" else "far"] * 2
    assert picks[0].distance > picks[-1].distance


def test_with_nothing_taught_it_starts_from_the_image_furthest_from_the_centre():
    vectors = unit([1, 0], [1, 0.1], [1, -0.1], [0, 1])
    picks = farthest_first(["a", "b", "c", "d"], vectors, np.zeros((0, 0)), {}, 1)
    assert picks == [Pick("d", 1.0)]
    assert centre_distance(vectors).argmax() == 3


def test_a_group_of_copies_is_picked_once_before_any_group_is_picked_twice():
    vectors = unit([1, 0], [1, 0.001], [0, 1], [0.7, 0.7])
    groups = {"a": "a", "b": "a", "c": "c", "d": "d"}
    first_three = farthest_first(["a", "b", "c", "d"], vectors, unit([1, 0]), groups, 3)
    assert {pick.image_id for pick in first_three} >= {"c", "d"}
    assert len({groups[pick.image_id] for pick in first_three}) == 3
    everything = farthest_first(["a", "b", "c", "d"], vectors, unit([1, 0]), groups, 10)
    assert len(everything) == 4 and everything[-1].image_id in ("a", "b")  # the copy comes last, in round two


def test_nothing_to_pick_or_zero_wanted_gives_nothing():
    assert farthest_first([], np.zeros((0, 0)), np.zeros((0, 0)), {}, 5) == []
    assert farthest_first(["a"], unit([1, 0]), np.zeros((0, 0)), {}, 0) == []
