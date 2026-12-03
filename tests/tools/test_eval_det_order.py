"""The offline evaluation of "Most useful first" for boxes (tools/eval_det_order.py) on synthetic regions."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
for name in ("eval_data", "eval_order", "eval_det_data", "eval_det_rejections", "eval_det_order"):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
eval_det_data = sys.modules["eval_det_data"]
tool = sys.modules["eval_det_order"]


def unit(rows):
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def dataset(count=60, dim=12, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(3, dim))
    images = []
    for number in range(count):
        label = number % 2
        truth = np.array([[0.1, 0.1, 0.3, 0.3]], dtype=np.float32)
        boxes = np.array([[0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.3, 0.3]], dtype=np.float32)
        vectors = unit(centres[[label, 2]] + 0.4 * rng.normal(size=(2, dim)))
        exemplars = unit(centres[[label]] + 0.2 * rng.normal(size=(1, dim)))
        images.append(
            eval_det_data.DetImage(f"{number:03d}", boxes, vectors, truth, np.array([label]), exemplars)
        )
    images.append(  # an image without any region
        eval_det_data.DetImage(
            "empty",
            np.zeros((0, 4)),
            np.zeros((0, dim)),
            np.zeros((0, 4)),
            np.zeros(0, int),
            np.zeros((0, dim)),
        )
    )
    return eval_det_data.DetData("toy", ["a", "b"], images)


def test_image_vectors_are_unit_means_and_zero_without_regions():
    data = dataset()
    vectors = tool.image_vectors(data)
    assert np.allclose(np.linalg.norm(vectors[:-1], axis=1), 1.0, atol=1e-5)
    assert not vectors[-1].any()


def test_farthest_first_starts_near_the_mean_and_never_repeats():
    vectors = unit(np.eye(4, dtype=np.float32) + 0.01)
    picks = tool.farthest_first(vectors, np.arange(4), [], 3)
    assert len(set(picks)) == 3
    assert tool.farthest_first(vectors, np.arange(4), [0], 2)[0] != 0
    assert tool.farthest_first(vectors, np.arange(0), [], 2) == []


def test_every_arm_picks_a_round_of_new_images():
    data = dataset()
    vectors = tool.image_vectors(data)
    model = tool.learn(data, [0, 1, 2, 3], [], "M0")
    candidates = np.arange(10, 40)
    rng = np.random.default_rng(0)
    for arm in tool.ARMS:
        for current in (None, model):
            picks = tool.choose(arm, data, vectors, current, [0, 1], candidates, rng)
            assert len(set(picks)) == tool.ROUND and set(picks) <= set(candidates.tolist())
    errors = tool.expected_errors(model, data, np.array([5, len(data.images) - 1]))
    assert errors[1] == 0.0 and errors[0] >= 0.0


def test_a_run_gives_a_curve_per_round_and_the_summary_one_row_per_arm():
    data = dataset()
    result = tool.run(data, tool.image_vectors(data), "mix", 0)
    assert result.labels == [tool.ROUND * (step + 1) for step in range(len(result.labels))]
    assert all(0.0 <= value <= 1.0 for value in result.curve)
    rows = tool.summarise(data, (0,))
    assert len(rows) == len(tool.ARMS) and rows[0].startswith("| toy | random |")
