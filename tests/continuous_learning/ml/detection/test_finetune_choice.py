"""Tests of detection.finetune_choice."""

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.detection import finetune as ft
from continuous_learning.ml.detection.finetune_choice import data_fingerprint


def test_helpers_of_the_data():
    kept, left = ft.trainable_support({"i1": "a", "i2": "a", "i3": "b"}, 2)
    assert kept == {"i1": "a", "i2": "a"} and left == {"b": 1}
    assert data_fingerprint("f", "v", {"i1": "a"}) != data_fingerprint("f", "v", {"i1": "b"})
    entries = {
        "r1": LabelEntry("r1", 0, None, None, reference="a"),
        "r2": LabelEntry("r2", 0, None, None, reference="b"),
        "seen": LabelEntry("seen", 1, "a", "human", reference="a", seen=True),
        "free": None,
    }
    assert ft.unlabelled(entries) == ["r1", "r2", "free"]
    measured = ft.measure_answers({"r1": {"class": "a", "level": "likely"}}, entries, {}, ["seen"])
    assert measured["n"] == 1 and measured["without_answer"] == 1 and measured["similar_to_example"] == 0
    answers = {"r1": {"class": "a", "level": "likely"}}
    near = ft.measure_answers(answers, entries, {"seen": "g", "r2": "g"}, ["seen"])
    # r2 is in the group of the example "seen": left out, not counted as without an answer
    assert near["n"] == 1 and near["without_answer"] == 0 and near["similar_to_example"] == 1
