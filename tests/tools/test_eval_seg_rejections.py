"""The offline evaluation of rejected regions (tools/eval_seg_rejections.py) on synthetic patches."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
for name in ("eval_data", "eval_seg_data", "eval_seg_rejections"):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
eval_seg_data = sys.modules["eval_seg_data"]
tool = sys.modules["eval_seg_rejections"]


def dataset(count=40, patches=16, dim=6, seed=0):
    rng = np.random.default_rng(seed)
    images = []
    for number in range(count):
        truth = np.zeros(patches, dtype=np.int64)
        if number % 2 == 0:
            truth[: patches // 2] = 1
        tokens = rng.normal(scale=0.8, size=(patches, dim)) + np.eye(dim)[truth] * 1.5
        fractions = np.eye(2, dtype=np.float32)[truth]
        images.append(eval_seg_data.SegImage(f"{number:03d}", tokens.astype(np.float16), fractions))
    return eval_seg_data.SegData("toy", ["a"], images)


def test_regions_are_one_per_class_with_their_rightness():
    data = dataset()
    head = eval_seg_data.learn(data, [0, 2, 4, 1])
    found = tool.regions(head, data, 6)
    assert found and all(label == 1 for label, _, _ in found)
    assert all(isinstance(right, bool) for _, _, right in found)


def test_review_rejects_every_wrong_region_and_noise_adds_right_ones():
    data = dataset()
    head = eval_seg_data.learn(data, [0, 1])
    images = list(range(10, 40))
    clean = tool.review(head, data, images, 30, 0.0, np.random.default_rng(0))
    wrong = sum(1 for position in images for _, _, right in tool.regions(head, data, position) if not right)
    assert len(clean) == wrong == tool.wrong_left(head, data, images)
    noisy = tool.review(head, data, images, 30, 1.0, np.random.default_rng(0))
    assert len(noisy) >= len(clean)


def test_paired_gives_zero_for_the_same_matrices():
    data = dataset()
    head = eval_seg_data.learn(data, [0, 1])
    matrices = eval_seg_data.reference_matrices(head, data, list(range(20, 30)))
    diff, low, high = tool.paired(matrices, matrices, 0)
    assert diff == low == high == 0.0


def test_run_setting_and_summarise(monkeypatch):
    data = dataset()
    row = tool.run_setting(data, 0, 2, 5, 0.2)
    assert set(row) == {"rejections", "diff", "low", "high", "wrong_m0", "wrong_m2"}
    assert row["low"] <= row["diff"] <= row["high"]
    monkeypatch.setattr(tool, "RESAMPLES", 20)
    rows = tool.summarise(data, (0,))
    assert len(rows) == len(tool.SHOTS) * len(tool.REVIEWED) * len(tool.NOISE)


def test_main_writes_the_table(tmp_path, monkeypatch):
    folder = tmp_path / "toy"
    folder.mkdir()
    (folder / eval_seg_data.CLASSES_FILE).write_text('["a"]', encoding="utf-8")
    for image in dataset(count=24).images:
        np.savez(folder / f"{image.image_id}.npz", tokens=image.tokens, fractions=image.fractions)
    for name, value in (
        ("SEEDS", (0,)),
        ("SHOTS", (2,)),
        ("REVIEWED", (5,)),
        ("NOISE", (0.0,)),
        ("RESAMPLES", 10),
    ):
        monkeypatch.setattr(tool, name, value)
    out = tmp_path / "table.md"
    monkeypatch.setattr(sys, "argv", ["eval_seg_rejections.py", "--data", str(folder), "--out", str(out)])
    tool.main()
    assert "| toy | 2 | 5 | 0% |" in out.read_text(encoding="utf-8")
