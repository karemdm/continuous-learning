"""Tests of labeling.classes.filters."""

from continuous_learning.labeling.classes.filters import derive_set_support, derive_support
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.records import LabelRecord


def test_derive_support_is_pure_and_skips_images_without_a_class():
    entries = [
        LabelRecord("a").entry(),
        LabelRecord("b", 1).entry(),
    ]
    assert derive_support(entries) == {}
    assert derive_support([]) == {}


def test_the_support_of_several_classes_keeps_every_class_and_none_of_these():
    entries = [
        LabelEntry("a", 1, "c001", "human", other_classes=("c002",)),
        LabelEntry("b", 1, None, None, complete=True),
        LabelEntry("c", 1, "c001", "accepted_batch"),
        LabelEntry("d", 0, None, None),
    ]
    assert derive_set_support(entries) == {"a": ("c001", "c002"), "b": ()}
    assert derive_set_support(entries, include_batch_accepted=True)["c"] == ("c001",)
