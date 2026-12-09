"""Tests of detection.detect_card."""

from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.detection import detect_card


def test_licences_leave_out_none_and_keep_research_only():
    family = Families().get("fake-detect")
    assert detect_card.licences_of(family) == (["Apache-2.0"], False)
    research = type(family)(
        **{**vars(family), "licence": {"code": "MIT", "weights": "CC-BY-NC", "research_only": True}}
    )
    assert detect_card.licences_of(research) == (["MIT", "CC-BY-NC"], True)
