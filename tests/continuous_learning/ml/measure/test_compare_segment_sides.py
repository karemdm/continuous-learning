from types import SimpleNamespace

from continuous_learning.ml.measure.compare_segment_sides import PRIMARY, class_names, eligible, side_summary


def test_the_classes_follow_the_card_and_a_card_without_classes_has_none():
    assert class_names({"classes": ["cat", "dog"]}) == ["cat", "dog"]
    assert class_names({"classes": None}) == [] and class_names({}) == []


def test_a_side_names_the_version_its_figure_and_its_extra_figures():
    card = {"number": 3, "family": "f", "variant": "v", "artefact": {"licence": "MIT"}}
    side = side_summary(card, "miou", 0.5, {"recall": 0.25})
    assert side == {"model": 3, "family": "f", "variant": "v", "licence": "MIT", "miou": 0.5, "recall": 0.25}
    assert side_summary({**card, "licence": "BSD"}, "map50", None)["licence"] == "BSD"
    assert side_summary(card, "map50", None)["map50"] is None


def test_only_the_images_kept_to_measure_with_a_reference_are_eligible():
    kept = SimpleNamespace(in_evaluation=True, reference="r")
    entries = {
        "b": kept,
        "a": kept,
        "c": SimpleNamespace(in_evaluation=False, reference="r"),
        "d": SimpleNamespace(in_evaluation=True, reference=None),
        "e": None,
    }
    assert eligible(entries) == ["a", "b"]


def test_each_output_has_its_primary_figure():
    assert sorted(PRIMARY.values()) == ["mask_map50", "miou"]
