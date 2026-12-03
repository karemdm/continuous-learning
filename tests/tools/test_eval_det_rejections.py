"""The offline evaluation of rejected boxes (tools/eval_det_rejections.py) on synthetic regions."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
for name in ("eval_data", "eval_det_data", "eval_det_rejections"):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
eval_det_data = sys.modules["eval_det_data"]
tool = sys.modules["eval_det_rejections"]


def unit(rows):
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def dataset(count=30, dim=16, seed=0):
    """Images with one object of class 0 or 1 and a look-alike region of class 0 that is no object."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(3, dim))
    centres[2] = centres[0] + 0.6 * rng.normal(size=dim)  # the look-alike
    images = []
    for number in range(count):
        label = number % 2
        truth = np.array([[0.1, 0.1, 0.3, 0.3]], dtype=np.float32)
        boxes = np.array([[0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.3, 0.3], [0.6, 0.1, 0.2, 0.2]], dtype=np.float32)
        vectors = unit(centres[[label, 2, 1 - label]] + 0.3 * rng.normal(size=(3, dim)))
        exemplars = unit(centres[[label]] + 0.2 * rng.normal(size=(1, dim)))
        images.append(
            eval_det_data.DetImage(f"{number:03d}", boxes, vectors, truth, np.array([label]), exemplars)
        )
    return eval_det_data.DetData("toy", ["a", "b"], images)


def test_without_rejections_the_class_negatives_score_as_the_family():
    data = dataset()
    model = tool.learn(data, [0, 1, 2, 3], [], "M0")
    image = data.images[5]
    best, scores = tool.class_negative_scores(image.vectors, model, tool.TOP_K)
    expected = tool.matching.class_scores(image.vectors, model.bank, tool.TOP_K)
    assert np.array_equal(best, expected[0]) and np.allclose(scores, expected[1])


def test_rejections_of_a_class_lower_its_score_on_look_alike_regions():
    data = dataset()
    rejected = [tool.Rejection(position, 1, 0) for position in range(10, 20)]
    plain = tool.learn(data, [0, 1, 2, 3], [], "M0")
    weighed = tool.learn(data, [0, 1, 2, 3], rejected, "M2")
    image = data.images[25]
    assert weighed.rejected.shape[0] == 10
    before = tool.class_negative_scores(image.vectors[[1]], plain, tool.TOP_K)
    after = tool.class_negative_scores(image.vectors[[1]], weighed, tool.TOP_K)
    assert before[0][0] == 0 and after[1][0] < before[1][0]


def test_the_mask_drops_only_the_rejected_class_at_the_rejected_place():
    image = dataset().images[0]
    found = [(0, 0, 0.9), (1, 0, 0.8), (1, 1, 0.7)]
    assert tool.masked(image, found, [tool.Rejection(0, 1, 0)]) == [(0, 0, 0.9), (1, 1, 0.7)]
    assert tool.masked(image, found, []) == found


def test_a_setting_reports_every_method_and_the_mask_never_repeats():
    data = dataset(count=40)
    row = tool.run_setting(data, seed=0, shots=3, reviewed=8, noise=0.2)
    assert set(row) == {"rejections", "M0", "M1", "M2"}
    if row["rejections"]:
        assert row["M1"]["repeat"] == 0.0 and row["M2"]["repeat"] == 0.0
    assert row["M0"]["diff"] == 0.0 and row["M1"]["diff"] == 0.0
    assert row["M2"]["low"] <= row["M2"]["diff"] <= row["M2"]["high"]
    lines = tool.summary([row, row])
    assert len(lines) == 3 and lines[0].startswith("| M0 |")


def test_map50_of_no_class_is_zero_and_a_perfect_answer_is_one():
    reference = [tool.Reference("a", [0.1, 0.1, 0.3, 0.3])]
    perfect = tool.ImageBoxes("x", reference, [tool.Detection("a", [0.1, 0.1, 0.3, 0.3], 0.9)])
    assert tool.map50([perfect]) == 1.0
    assert tool.map50([tool.ImageBoxes("x", [], [])]) == 0.0
    assert tool.paired([perfect], [perfect], 0) == (0.0, 0.0, 0.0)
