"""The offline evaluation of rejections (tools/eval/classification/rejections.py) on synthetic clusters."""

import sys

import numpy as np

from tools.eval.classification import data as eval_data
from tools.eval.classification import rejections as eval_rejections


def data(per_class=30, classes=4, dim=24, seed=0, spread=1.1):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(classes, dim))
    rows, truth = [], []
    for index in range(classes):
        rows.append(centres[index] + spread * rng.normal(size=(per_class, dim)))
        truth.extend([f"c{index}"] * per_class)
    vectors = np.concatenate(rows).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    ids = [f"{index:016x}" for index in range(len(truth))]
    return eval_data.EvalData("Synthetic", ids, vectors, truth, ids)


def test_the_mask_never_offers_a_rejected_class_again_and_m0_always_does():
    found = eval_rejections.run_round(data(), seed=0, shots=5, count=10, noise=0.0)
    assert found["M1"].repeat == 0.0 and found["M0"].repeat == 1.0
    assert found["M1"].answers == found["M0"].answers  # the reference is measured without the mask
    assert found["M1"].fixed >= found["M0"].fixed == 0.0
    assert set(found) == {"M0", "M1", "M1+M2 w=0.25", "M1+M2 w=0.5", "M1+M2 w=1", "M1+M3"}
    assert all(item.repeat == 0.0 for name, item in found.items() if name != "M0")


def test_a_noisy_reviewer_also_rejects_right_guesses():
    truth = np.array([0, 0, 1, 1, 2, 2])
    top = np.array([0, 1, 1, 0, 2, 0])
    rejected = eval_rejections.reject(truth, top, np.arange(6), 4, 0.5, seed=0)
    right = int(np.sum(top[rejected.rows] == truth[rejected.rows]))
    assert len(rejected.rows) == 4 and right == 2
    assert np.array_equal(rejected.classes, top[rejected.rows])


def test_the_methods_change_the_scores_of_the_rejected_columns():
    vectors = data().vectors
    scores = np.zeros((len(vectors), 4))
    rejected = eval_rejections.Rejected(np.array([0, 1]), np.array([2, 2]))
    moved = eval_rejections.anti_prototype_scores(scores, vectors, rejected, 0.5)
    assert np.allclose(moved[:, [0, 1, 3]], 0) and not np.allclose(moved[:, 2], 0)
    masked = eval_rejections.masked_top(np.tile([0.1, 0.2, 0.9, 0.0], (3, 1)), rejected)
    assert masked.tolist() == [1, 1, 2]


def test_the_table_has_one_row_per_method(capsys, tmp_path, monkeypatch):
    rows = eval_rejections.summarise(data(), shots=5, count=10, noise=0.2, seeds=(0, 1))
    assert len(rows) == 6 and rows[0].startswith("| Synthetic | 5 | 10 | 0.2 | M0 |")
    assert "+0.0000 [+0.0000, +0.0000]" in rows[1]  # M1 never changes the reference answers
    monkeypatch.setattr(eval_rejections, "load_project", lambda *args: data())
    monkeypatch.setattr(eval_rejections, "SHOTS", (5,))
    monkeypatch.setattr(eval_rejections, "REJECTIONS", (10,))
    monkeypatch.setattr(eval_rejections, "NOISES", (0.0,))
    out = tmp_path / "table.md"
    monkeypatch.setattr(
        sys, "argv", ["x", "--workspace", str(tmp_path), "--project", "p1", "--seeds", "1", "--out", str(out)]
    )
    eval_rejections.main()
    assert out.read_text(encoding="utf-8").count("| Synthetic |") == 6
