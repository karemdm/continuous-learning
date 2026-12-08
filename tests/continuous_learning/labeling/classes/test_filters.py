"""Tests of labeling.classes.filters."""

from continuous_learning.labeling.classes.filters import derive_support
from continuous_learning.labeling.classes.records import LabelRecord


def test_derive_support_is_pure_and_skips_images_without_a_class():
    entries = [
        LabelRecord("a").entry(),
        LabelRecord("b", 1).entry(),
    ]
    assert derive_support(entries) == {}
    assert derive_support([]) == {}
