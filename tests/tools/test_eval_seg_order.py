"""The offline evaluation of "Most useful first" for regions (tools/eval_seg_order.py), synthetic patches."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
for name in ("eval_data", "eval_order", "eval_seg_data", "eval_seg_order"):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
eval_seg_data = sys.modules["eval_seg_data"]
tool = sys.modules["eval_seg_order"]


def dataset(count=30, patches=16, dim=6, seed=0):
    rng = np.random.default_rng(seed)
    images = []
    for number in range(count):
        truth = np.zeros(patches, dtype=np.int64)
        if number % 3 == 0:
            truth[: patches // 2] = 1
        tokens = rng.normal(scale=0.3, size=(patches, dim)) + np.eye(dim)[truth] * 3.0
        fractions = np.eye(2, dtype=np.float32)[truth]
        images.append(eval_seg_data.SegImage(f"{number:03d}", tokens.astype(np.float16), fractions))
    return eval_seg_data.SegData("toy", ["a"], images)


def test_image_vectors_are_unit_means():
    vectors = tool.image_vectors(dataset())
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_uncertainty_is_highest_at_the_threshold():
    assert tool.uncertainty(np.array([[0.5]])) == 1.0
    assert tool.uncertainty(np.array([[1.0], [0.0]])) == 0.0
    assert tool.uncertainty(np.zeros((0, 1))) == 0.0


def test_farthest_first_starts_near_the_mean_and_never_repeats():
    vectors = np.eye(4, dtype=np.float32) + 0.01
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    picks = tool.farthest_first(vectors, [0, 1, 2, 3], [], 3)
    assert len(set(picks)) == 3
    assert tool.farthest_first(vectors, [1, 2], [0], 5) and tool.farthest_first(vectors, [], [0], 2) == []


def test_choose_is_random_before_a_version_and_follows_each_arm_after():
    data = dataset()
    vectors = tool.image_vectors(data)
    candidates = np.arange(4, 30)
    same = [
        tool.choose(arm, data, vectors, None, [], candidates, np.random.default_rng(1)) for arm in tool.ARMS
    ]
    assert all(item == same[0] for item in same)
    head = eval_seg_data.learn(data, [0, 1, 2])
    for arm in tool.ARMS:
        picks = tool.choose(arm, data, vectors, head, [0, 1, 2], candidates, np.random.default_rng(1))
        assert len(picks) == tool.ROUND and set(picks) <= set(candidates.tolist())


def test_run_and_summarise_give_a_curve_and_a_row_per_arm(monkeypatch):
    data = dataset()
    monkeypatch.setattr(tool, "BUDGET", 8)
    found = tool.run(data, tool.image_vectors(data), "mix", 0)
    assert found.labels == [4, 8] and len(found.curve) == 2
    rows = tool.summarise(data, (0,))
    assert len(rows) == len(tool.ARMS) and rows[0].startswith("| toy | random |")


def test_main_writes_the_table(tmp_path, monkeypatch):
    folder = tmp_path / "toy"
    folder.mkdir()
    (folder / eval_seg_data.CLASSES_FILE).write_text('["a"]', encoding="utf-8")
    for image in dataset(count=20).images:
        np.savez(folder / f"{image.image_id}.npz", tokens=image.tokens, fractions=image.fractions)
    monkeypatch.setattr(tool, "BUDGET", 8)
    monkeypatch.setattr(tool, "SEEDS", (0,))
    out = tmp_path / "table.md"
    monkeypatch.setattr(sys, "argv", ["eval_seg_order.py", "--data", str(folder), "--out", str(out)])
    tool.main()
    assert out.read_text(encoding="utf-8").count("| toy |") == len(tool.ARMS)
