"""The offline replay of the anomaly order (tools/eval_ano_order.py) on synthetic patch tokens."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
for name in ("eval_data", "eval_order", "eval_ano_order"):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
tool = sys.modules["eval_ano_order"]

DIM = 8
PATCHES = 4


def unit(rows):
    return (rows / np.linalg.norm(rows, axis=-1, keepdims=True)).astype(np.float32)


def synthetic(normal=60, defect=12, seed=0):
    """Normal images near one patch look; a defect image has one patch far from it; two images per part."""
    rng = np.random.default_rng(seed)
    centre = rng.normal(size=DIM)
    count = normal + defect
    tokens = centre + 0.3 * rng.normal(size=(count, PATCHES, DIM))
    tokens[normal:, 0] = rng.normal(size=(defect, DIM)) * 3
    vectors = unit(tokens.mean(axis=1) + 0.2 * rng.normal(size=(count, DIM)))
    return tool.Encoded(
        "synthetic",
        unit(tokens),
        vectors,
        np.ones((count, PATCHES), dtype=bool),
        np.tile([1.0, 1.0], (count, 1)),
        np.asarray([False] * normal + [True] * defect),
        [f"p{index // 2}" for index in range(count)],
    )


def test_the_bank_scores_defects_above_normal_and_leaves_out_the_part():
    data = synthetic()
    bank = tool.Bank(data)
    for row in range(10):
        bank.add(row)
    scores = bank.scores(np.arange(len(data.groups)))
    assert scores[60:].mean() > scores[10:60].mean()
    assert scores[0] == pytest.approx(0.0, abs=1e-5)  # in the bank itself
    assert bank.scores(np.asarray([0]), leave_out=True)[0] > 0  # without its own part
    assert bank.masked() is False  # a mask that keeps the whole image is not an object


def test_every_arm_labels_whole_rounds_and_keeps_the_reference_out():
    data = synthetic()
    for arm in tool.ARMS:
        found = tool.run(data, arm, 0)
        assert found.labels == [10, 20, 30, 40, 50][: len(found.labels)] and len(found.labels) == 5
        assert all(0.0 <= value <= 1.0 for value in found.curve)
        assert 0 <= found.likely_right <= found.likely_total


def test_the_summary_has_one_row_per_arm():
    rows = tool.summarise(synthetic(), (0,))
    assert len(rows) == len(tool.ARMS) and all(row.startswith("| synthetic |") for row in rows)


def test_without_a_bank_the_measure_is_a_coin_toss_and_nothing_is_likely():
    data = synthetic()
    bank = tool.Bank(data)
    assert tool.measure(bank, np.arange(5)) == 0.5
    assert tool.likely_answers(bank, [], np.arange(10), np.arange(10, 20)) == (0, 0)


def test_the_two_layouts_are_read(tmp_path):
    for part in ("kos01", "kos02"):
        for index, lit in enumerate((0, 255)):
            folder = tmp_path / "ksdd" / part
            folder.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8)).save(folder / f"Part{index}.jpg")
            Image.new("L", (8, 8), lit).save(folder / f"Part{index}_label.bmp")
    found = tool.items_of(tmp_path / "ksdd")
    assert [item.abnormal for item in found] == [False, True, False, True]
    assert {item.group for item in found} == {"kos01", "kos02"}
    for name in ("MT_Free", "MT_Crack"):
        folder = tmp_path / "mt" / name / "Imgs"
        folder.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(folder / "a.jpg")
    found = tool.items_of(tmp_path / "mt")
    assert [(item.id, item.abnormal) for item in found] == [("MT_Crack/a", True), ("MT_Free/a", False)]
    with pytest.raises(ValueError):
        tool.items_of(tmp_path)


def test_replay_reads_an_encoded_file_and_writes_the_table(tmp_path):
    data = synthetic()
    path = tmp_path / "set.npz"
    np.savez(
        path,
        name=np.asarray("set"),
        tokens=data.tokens.astype(np.float16),
        vectors=data.vectors,
        masks=data.masks,
        shares=data.shares,
        abnormal=data.abnormal,
        groups=np.asarray(data.groups),
    )
    assert tool.load(path).tokens.dtype == np.float32
    out = tmp_path / "table.md"
    assert tool.main(["replay", "--encoded", str(path), "--seeds", "1", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").count("| set |") == len(tool.ARMS)
