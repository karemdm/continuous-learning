"""The artefact of the matching workers: the references written and read back, and the support boxes."""

import importlib.util
import json
import sys

import numpy as np

from continuous_learning.ml.core.runner import RUN_SCRIPT

WORKERS = RUN_SCRIPT.parent


def load_module():
    """Import the module the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location(
            "det_references_under_test", WORKERS / "_det_references.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


references = load_module()
matching = references._matching


def bank():
    """Three exemplars of two classes and one negative."""
    return matching.Bank(
        ["cat", "dog"],
        np.eye(3, dtype=np.float32),
        np.asarray([0, 1, 1], np.int64),
        negatives=np.ones((1, 3), np.float32),
    )


def scored():
    """A support image of four regions: a cat, a box with no class, a low score and no width."""
    return matching.SupportImage(
        "a",
        np.asarray([[0.1, 0.1, 0.2, 0.2], [0.1, 0.1, 0.2, 0.2], [0.1, 0.1, 0.2, 0.2], [0.1, 0.1, 0.0, 0.2]]),
        np.asarray([0, -1, 1, 1]),
        np.asarray([0.9, 0.9, 0.001, 0.9]),
        np.zeros((0, 4)),
        np.zeros(0),
        True,
    )


def test_only_regions_with_a_class_a_score_and_a_width_become_boxes():
    assert references.box_lines(bank(), scored(), 0.01) == [
        {"bbox": [0.1, 0.1, 0.2, 0.2], "class": "cat", "score": 0.9}
    ]


def test_the_support_file_has_one_line_per_image(tmp_path):
    target = tmp_path / "out" / "support.boxes.jsonl"
    references.write_support(target, bank(), [scored()], 0.01)
    (line,) = [json.loads(row) for row in target.read_text(encoding="utf-8").splitlines()]
    assert line["image_id"] == "a" and len(line["boxes"]) == 1


def test_the_references_read_back_as_they_were_written(tmp_path):
    target = tmp_path / "weights" / "references.json"
    references.write_references(target, bank(), {"f1": 0.5, "score_threshold": 0.35}, {"points_per_side": 8})
    description = json.loads(target.read_text(encoding="utf-8"))
    assert description["exemplars"] == {"cat": 1, "dog": 2} and description["points_per_side"] == 8
    again = references.read_bank(target.with_suffix(".npz"))
    assert again.classes == ["cat", "dog"] and again.labels.tolist() == [0, 1, 1]
    assert np.array_equal(again.vectors, bank().vectors) and again.negatives.shape == (1, 3)
    assert again.threshold == 0.35
