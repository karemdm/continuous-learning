"""Tests of detection.card."""

from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.detection import card


def test_licences_leave_out_none_and_keep_research_only():
    family = Families().get("fake-detect")
    assert card.licences_of(family) == (["Apache-2.0"], False)
    research = type(family)(
        **{**vars(family), "licence": {"code": "MIT", "weights": "CC-BY-NC", "research_only": True}}
    )
    assert card.licences_of(research) == (["MIT", "CC-BY-NC"], True)


def test_every_card_records_the_licences_of_its_family_and_of_its_source():
    family = Families().get("fake-detect")
    assert card.licence_fields(family) == {"licences": ["Apache-2.0"], "research_only": False}
    source = {"licences": ["CC-BY-NC", "Apache-2.0"], "research_only": True}
    expected = {"licences": ["Apache-2.0", "CC-BY-NC"], "research_only": True}
    assert card.licence_fields(family, source) == expected


def test_a_card_keeps_the_epochs_of_a_training_and_nothing_for_a_family_that_does_not_train():
    result = {"history": [{"epoch": 1, "loss": 2.0, "val_map50": 0.3}], "epochs_run": 1, "best_epoch": 1}
    kept = card.training_fields({**result, "validation": {"map50": 0.3, "n": 4}, "predicted": 9})
    assert kept == {**result, "validation": {"map50": 0.3, "n": 4}}
    assert card.training_fields({"history": [], "predicted": 9}) == {}
