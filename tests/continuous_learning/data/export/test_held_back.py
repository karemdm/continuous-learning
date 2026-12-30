"""Tests of export.held_back."""

from continuous_learning.data.export.held_back import goes_apart, is_held_back, is_measure_only, labeled_rows
from continuous_learning.labeling.classes.label_index import BOX_REFERENCE, LabelEntry
from continuous_learning.labeling.classes.records import LabelRecord, ReferenceLabel


def entry(class_id=None, reference=None):
    return LabelEntry("i", 0, class_id, None, reference=reference)


def test_an_image_is_held_back_when_kept_to_measure_with_a_class_and_without_its_own():
    assert is_held_back(entry(reference="c1"))
    assert not is_held_back(entry("c1", reference="c1")) and not is_held_back(entry())
    assert not is_held_back(entry(reference=BOX_REFERENCE)) and not is_held_back(None)


def test_an_image_of_objects_is_measure_only_when_kept_to_measure_without_a_label_of_its_own():
    reference = ReferenceLabel("", "2026", "measure_all", objects=({"kind": "box", "class": "c1"},))
    assert is_measure_only(LabelRecord("i", reference=reference))
    assert not is_measure_only(
        LabelRecord("i", objects=({"kind": "box", "class": "c1"},), reference=reference)
    )
    assert not is_measure_only(LabelRecord("i", reference=reference, complete=True))
    assert not is_measure_only(LabelRecord("i", reference=reference, absent=("c1",)))
    assert not is_measure_only(LabelRecord("i"))


def test_the_labeled_rows_count_the_images_kept_to_measure_or_keep_them_when_asked():
    rows = [("a", entry("c1")), ("b", entry(reference="c2")), ("c", None), ("d", entry())]
    assert labeled_rows(rows, False) == ([rows[0]], 1)
    assert labeled_rows(rows, True) == ([rows[0], rows[1]], 0)


def test_an_image_labelled_with_none_of_the_classes_is_a_labeled_row():
    none = LabelEntry("i", 0, None, None, complete=True)
    rows = [("a", none), ("b", entry())]
    assert labeled_rows(rows, False) == ([rows[0]], 0)


def test_only_an_image_kept_to_measure_without_a_class_goes_apart_and_only_when_asked():
    assert goes_apart(None, "c1", True)
    assert (
        not goes_apart(None, "c1", False)
        and not goes_apart("c1", "c1", True)
        and not goes_apart(None, None, True)
    )
