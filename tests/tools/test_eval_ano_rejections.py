"""The offline replay of anomaly rejections (tools/eval_ano_rejections.py) on synthetic patch tokens."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
for name in ("eval_data", "eval_order", "eval_ano_order", "eval_ano_rejections"):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
order_tool = sys.modules["eval_ano_order"]
tool = sys.modules["eval_ano_rejections"]

DIM = 8
PATCHES = 4


def unit(rows):
    return (rows / np.linalg.norm(rows, axis=-1, keepdims=True)).astype(np.float32)


def synthetic(normal=120, defect=30, seed=0):
    """Normal images near one patch look; a defect image has one patch far from it, some only a little."""
    rng = np.random.default_rng(seed)
    centre = rng.normal(size=DIM)
    count = normal + defect
    tokens = centre + 0.3 * rng.normal(size=(count, PATCHES, DIM))
    tokens[normal:, 0] = centre + rng.normal(size=(defect, DIM)) * np.linspace(0.3, 3, defect)[:, None]
    return order_tool.Encoded(
        "synthetic",
        unit(tokens),
        unit(tokens.mean(axis=1)),
        np.ones((count, PATCHES), dtype=bool),
        np.tile([1.0, 1.0], (count, 1)),
        np.asarray([False] * normal + [True] * defect),
        [f"p{index // 2}" for index in range(count)],
    )


def test_copied_leaves_the_original_bank_as_it_is():
    data = synthetic()
    bank = order_tool.Bank(data)
    bank.add(0)
    copy = tool.copied(bank)
    copy.add(1)
    assert bank.normal == [0] and copy.normal == [0, 1]
    assert not np.array_equal(bank.best, copy.best)


def test_reject_picks_wrong_sides_first_and_noise_hits_right_ones():
    data = synthetic()
    guesses = {row: {"class": tool.DEFECT} for row in range(10)}  # all wrong: the rows are Normal
    guesses.update({row: {"class": tool.DEFECT} for row in range(120, 125)})  # right
    rng = np.random.default_rng(0)
    clean = tool.reject(data, guesses, 6, 0.0, rng)
    assert len(clean) == 6 and all(row < 10 for row in clean)
    noisy = tool.reject(data, guesses, 5, 0.2, rng)
    assert sum(row >= 120 for row in noisy) == 1 and set(noisy.values()) == {tool.DEFECT}


def test_a_seed_with_too_few_normal_images_is_skipped(monkeypatch):
    monkeypatch.setattr(tool, "LABELS", 2)
    assert tool.run(synthetic(), 0) is None


def test_the_mask_never_shows_a_rejected_side_again_and_summarise_gives_one_row_per_setting(capsys, tmp_path):
    data = synthetic()
    found = tool.run(data, 0)
    settings = {(count, noise) for count in tool.REJECTIONS for noise in tool.NOISES}
    assert found is not None and set(found) == settings
    for outcome in found.values():
        assert outcome.again_masked == 0 and outcome.likely == 0
        assert outcome.again_raw >= outcome.again_masked
        assert 0.0 <= outcome.auroc_mask <= 1.0 and 0.0 <= outcome.auroc_bank <= 1.0
    path = tmp_path / "set.npz"
    np.savez(
        path,
        name=data.name,
        tokens=data.tokens.astype(np.float16),
        vectors=data.vectors,
        masks=data.masks,
        shares=data.shares,
        abnormal=data.abnormal,
        groups=np.asarray(data.groups),
    )
    out = tmp_path / "table.md"
    assert tool.main(["--encoded", str(path), "--seeds", "1", "--out", str(out)]) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 + len(tool.REJECTIONS) * len(tool.NOISES)
    assert "synthetic" in capsys.readouterr().out
    assert tool.share(0, 0) == "none" and tool.share(1, 4) == "0.250 (1/4)"
