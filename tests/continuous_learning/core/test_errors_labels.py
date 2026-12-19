"""Tests of core.errors_labels."""

from continuous_learning.core.errors_labels import LabelConflict


def test_a_label_conflict_carries_the_current_label_and_its_revision():
    current = {"rev": 4, "image_classes": []}
    conflict = LabelConflict("a1b2", 3, current)
    assert conflict.params == {"image": "a1b2", "rev": 3, "current_rev": 4, "current": current}
    assert LabelConflict("a1b2", 0, {}).params["current_rev"] == 0
