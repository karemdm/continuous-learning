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


def test_the_reference_hides_the_guess_until_a_person_sees_it_or_it_is_asked_for():
    hidden = LabelRecord("a" * 16, reference=ReferenceLabel("c001", STAMP, "measure_all"))
    assert hidden.reference_hidden() and not hidden.reference_hidden(include_reference=True)
    seen = LabelRecord("a" * 16, reference=ReferenceLabel("c001", STAMP, "measure_all", seen_at=STAMP))
    assert not seen.reference_hidden() and not LabelRecord("a" * 16).reference_hidden()


def test_the_regions_stay_hidden_only_while_the_image_has_no_class():
    reference = ReferenceLabel("c001", STAMP, "measure_all")
    assert LabelRecord("a" * 16, reference=reference).regions_hidden()
    labelled = LabelRecord("a" * 16, image_classes=(ClassLabel("c001", "human", STAMP),), reference=reference)
    assert labelled.reference_hidden() and not labelled.regions_hidden()
