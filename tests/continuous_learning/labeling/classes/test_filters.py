"""Tests of labeling.classes.filters."""

from collections import Counter

from continuous_learning.labeling.classes.filters import (
    derive_set_support,
    derive_support,
    object_support,
    teaches,
    teaching_per_class,
)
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


def test_the_object_support_counts_what_the_dataset_view_of_the_index_holds():
    entries = [
        LabelEntry("a", 1, None, None, 3, boxes=(("c001", 2), ("c002", 1)), complete=True),
        LabelEntry("b", 1, None, None, 2, boxes=(("c001", 2),), complete=True, held=(("c001", 1),)),
        LabelEntry("c", 1, None, None, 1, boxes=(("c002", 1),), complete=True, held=(("c002", 1),)),
        LabelEntry(
            "d", 1, None, None, 1, boxes=(("c002", 1),), complete=True, absent=("c001",), held=(("c002", 1),)
        ),
        LabelEntry("e", 1, None, None, complete=True),  # No object
        LabelEntry("f", 1, None, None, 4, boxes=(("c001", 4),)),  # in progress
    ]
    assert object_support(entries) == (4, {"c001": 3, "c002": 1})  # c: only a held box; d: an absent mark
    assert object_support([]) == (0, {})


def test_the_images_that_teach_a_class_leave_out_what_learning_leaves_out():
    entries = [
        LabelEntry("a", 1, "c001", "human", other_classes=("c002",)),
        LabelEntry("b", 1, "c001", "confirmed"),
        LabelEntry("c", 1, "c001", "accepted_batch"),  # reviewed, never an example
        LabelEntry("d", 1, None, None, complete=True),  # none of these
        LabelEntry(
            "e", 1, None, None, 3, boxes=(("c001", 2), ("c002", 1)), complete=True, held=(("c001", 2),)
        ),
        LabelEntry("f", 1, None, None, 4, boxes=(("c001", 4),)),  # in progress
        LabelEntry("g", 1, None, None, 3, boxes=(("c002", 3),), complete=True),
    ]
    assert teaching_per_class(entries) == {"c001": 2, "c002": 3}
    assert teaching_per_class([]) == {}
    support = derive_set_support(entries[:4])  # the goal counts what learning uses, by the same rule
    assert teaching_per_class(entries[:4]) == Counter(name for names in support.values() for name in names)
    # an image counts once for a class, however many objects of it it has (the support counts the objects)
    assert (teaching_per_class(entries[4:]), object_support(entries[4:])) == ({"c002": 2}, (2, {"c002": 4}))


def test_an_image_teaches_as_learning_reads_it():
    assert teaches(LabelEntry("a", 1, "c001", "confirmed"))
    assert not teaches(LabelEntry("b", 1, "c001", "accepted_batch"))
    assert teaches(LabelEntry("c", 1, None, None, complete=True))  # No object, "None of these"
    assert not teaches(LabelEntry("d", 1, None, None, 2, boxes=(("c001", 2),)))  # in progress
    assert teaches(
        LabelEntry("e", 1, None, None, 2, boxes=(("c001", 2),), complete=True, held=(("c001", 1),))
    )
    assert not teaches(
        LabelEntry("f", 1, None, None, 1, boxes=(("c001", 1),), complete=True, held=(("c001", 1),))
    )
