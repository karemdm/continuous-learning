from continuous_learning.projects.project_models import DETECTION, KNOWN_TYPES
from continuous_learning.projects.type_specs import TYPE_SPECS, UNKNOWN_SPEC, type_spec


def test_every_known_type_has_its_traits():
    assert set(TYPE_SPECS) == set(KNOWN_TYPES)


def test_a_type_gives_its_traits_and_an_unknown_one_the_plain_traits():
    assert type_spec(DETECTION).label == "boxes"
    assert type_spec("keypoints") == UNKNOWN_SPEC
