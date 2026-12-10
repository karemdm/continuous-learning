from continuous_learning.labeling.classes.records import (
    ClassLabel,
    LabelRecord,
    ReferenceLabel,
    changed_guess,
    stamp_of,
    with_history,
)

STAMP = "2026-12-08T10:00:00+00:00"


def test_a_stamp_has_who_and_when_and_how_only_when_known():
    assert stamp_of("human", STAMP, None) == {"by": "human", "at": STAMP}
    assert stamp_of("human", STAMP, "key") == {"by": "human", "at": STAMP, "via": "key"}


def test_the_history_keeps_the_class_that_is_replaced():
    record = LabelRecord("a" * 16, rev=1, image_classes=(ClassLabel("c002", "human", STAMP),))
    history = with_history(record, "human", "batch", "2026-12-09T10:00:00+00:00")
    assert history[-1]["class"] == "c002"
    assert history[-1]["replaced_by"] == "human"
    assert history[-1]["replaced_via"] == "batch"
    assert with_history(LabelRecord("b" * 16), "human", None, STAMP) == ()


def test_a_changed_guess_shows_the_class_and_level_of_the_new_suggestion():
    assert changed_guess(LabelRecord("a" * 16)) is None
    record = LabelRecord(
        "a" * 16, suggestions=({"class": "c003", "level": "likely", "model": 2, "run": "r1"},)
    )
    assert changed_guess(record) == {"class": "c003", "level": "likely", "model": 2, "run": "r1"}


def test_the_classes_of_a_reference_of_objects_are_each_listed_once_in_order():
    objects = ({"class": "c004"}, {"class": "c002"}, {"class": "c004"})
    assert ReferenceLabel("", STAMP, "measure_all", objects=objects).classes == ("c004", "c002")
    assert ReferenceLabel("c001", STAMP, "measure_all").classes == ()
