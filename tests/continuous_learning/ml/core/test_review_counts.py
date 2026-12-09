"""Tests of review_counts."""

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.core.review_counts import held_back, level_counts, reviewable_images

KEPT = LabelEntry("a", 0, None, None, reference="box_reference")
ANSWERS = {
    "a": {"masks": [{"level": "likely"}, {"level": "uncertain"}]},
    "b": {"masks": [{"level": "uncertain"}]},
    "c": {"masks": []},
}


def test_an_image_kept_to_measure_is_held_back_and_an_unknown_one_is_not():
    assert held_back(KEPT) and not held_back(None)


def test_the_levels_count_the_suggestions_under_the_given_key_without_the_images_kept_to_measure():
    assert level_counts(ANSWERS, {}, "masks") == {"likely": 1, "uncertain": 2}
    assert level_counts(ANSWERS, {"a": KEPT}, "masks") == {"likely": 0, "uncertain": 1}
    assert level_counts({"a": {"boxes": [{"level": "likely"}]}}, {}, "boxes") == {"likely": 1, "uncertain": 0}


def test_an_image_is_reviewable_when_it_has_a_suggestion_and_is_not_kept_to_measure():
    assert reviewable_images(ANSWERS, {}, "masks") == 2
    assert reviewable_images(ANSWERS, {"a": KEPT}, "masks") == 1
