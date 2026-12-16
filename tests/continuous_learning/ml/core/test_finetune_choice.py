"""Tests of core.finetune_choice."""

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.core.finetune_choice import data_fingerprint, lines_fingerprint
from continuous_learning.ml.learning import finetune as ft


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


def test_the_lines_fingerprint_follows_the_boxes_and_ignores_tiny_moves():
    line = {"image_id": "i1", "objects": [{"kind": "box", "class": "a", "bbox": [1.0, 2.0, 30.0, 40.0]}]}
    line |= {"absent": [], "complete": True}
    same = lines_fingerprint("f", "v", [line])
    tiny = {**line, "objects": [{"kind": "box", "class": "a", "bbox": [1.01, 2.0, 30.0, 40.0]}]}
    moved = {**line, "objects": [{"kind": "box", "class": "a", "bbox": [5.0, 2.0, 30.0, 40.0]}]}
    other = {**line, "objects": [{"kind": "box", "class": "b", "bbox": [1.0, 2.0, 30.0, 40.0]}]}
    added = {**line, "objects": [*line["objects"], *moved["objects"]]}
    assert lines_fingerprint("f", "v", [tiny]) == same
    assert len({same, *(lines_fingerprint("f", "v", [item]) for item in (moved, other, added))}) == 4
    assert lines_fingerprint("f", "v", [{**line, "complete": False}]) != same
    assert lines_fingerprint("f", "v", [{**line, "image_id": "i2"}]) != same
