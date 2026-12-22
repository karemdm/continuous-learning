from continuous_learning.projects.project_models import DETECTION, KNOWN_TYPES
from continuous_learning.projects.type_specs import TYPE_SPECS, UNKNOWN_SPEC, type_spec, types_with_label


def test_every_known_type_has_its_traits():
    assert set(TYPE_SPECS) == set(KNOWN_TYPES)


def test_a_type_gives_its_traits_and_an_unknown_one_the_plain_traits():
    assert type_spec(DETECTION).label == "boxes"
    assert type_spec("keypoints") == UNKNOWN_SPEC


def test_the_types_of_a_label_shape_come_from_the_table():
    assert types_with_label("class") == {"classification", "anomaly"}
    assert types_with_label("shapes") == {"segmentation"}


def test_only_the_types_trained_with_a_matching_family_name_a_trainer():
    assert {kind: spec.trainer for kind, spec in TYPE_SPECS.items() if spec.trainer} == {
        "detection": "det-matching-ntt",
        "segmentation": "ins-matching-ntt",
    }
