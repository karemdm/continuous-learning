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
