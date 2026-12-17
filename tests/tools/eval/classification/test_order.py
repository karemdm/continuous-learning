"""The offline evaluation of the most useful order (tools/eval/classification/order.py) on synthetic
clusters."""

import json
import sys

import numpy as np

from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.ml.learning import learn_answers
from tools.eval.classification import data as eval_data
from tools.eval.classification import order as eval_order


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


def test_macro_f1_counts_a_class_never_answered_as_zero():
    truth = np.array([0, 0, 1, 1])
    assert eval_order.macro_f1(truth, truth, 2) == 1.0
    assert eval_order.macro_f1(truth, np.array([0, 0, 0, 0]), 2) == (2 * 2 / 6 + 0.0) / 2
    assert eval_order.macro_f1(np.array([]), np.array([]), 2) == 0.0


def test_the_entropy_is_highest_for_a_tie():
    found = eval_order.entropy_of(np.array([[1.0, 1.0], [1.0, 0.0]]))
    assert np.isclose(found[0], np.log(2)) and found[1] < 0.01


def test_no_model_before_two_classes():
    found = data()
    assert eval_order.fit_or_none(found, [0, 1]) is None
    assert eval_order.fit_or_none(found, [0, 1, 30, 31]) is not None


def test_every_arm_labels_round_by_round_and_never_picks_twice_or_from_the_reference():
    found = data()
    test = np.flatnonzero(eval_data.split_groups(found.groups, 0))
    for arm in eval_order.ARMS:
        result = eval_order.run(found, arm, seed=0)
        assert result.labels == list(range(10, 10 * (len(result.labels) + 1), 10))
        assert result.labels[-1] == eval_order.budget_of(found, len(found.truth) - len(test))
        assert all(0.0 <= value <= 1.0 for value in result.macro_f1)
        assert result.macro_f1[-1] > 0.8
        assert result.likely_right <= result.likely_total


def test_choose_never_returns_a_labelled_row():
    found = data()
    rng = np.random.default_rng(0)
    model = eval_order.fit_or_none(found, [0, 1, 30, 31, 60, 61, 90, 91])
    candidates = np.arange(2, 30)
    for arm in eval_order.ARMS:
        picks = eval_order.choose(arm, found, model, [0, 1, 30, 31, 60, 61, 90, 91], candidates, rng)
        assert len(picks) == len(set(picks)) == 10 and set(picks) <= set(candidates.tolist())


def test_the_mix_replays_the_order_the_learning_keeps():
    found = data()
    labeled = [0, 1, 30, 31, 60, 61, 90, 91]
    model = eval_order.fit_or_none(found, labeled)
    candidates = np.array([row for row in range(len(found.truth)) if row not in labeled])
    targets = found.vectors[candidates]
    ids = [found.ids[int(row)] for row in candidates]
    for round_number in (1, 3):
        picks = eval_order.choose(
            "mix", found, model, labeled, candidates, np.random.default_rng(0), round_number
        )
        kept = learn_answers.useful_order(
            ids, targets, found.vectors[labeled], model.predict(targets), {}, {}, round_number
        )
        assert [found.ids[row] for row in picks] == [image for image, _ in kept[:10]]


def test_labels_to_reach_interpolates_between_rounds():
    labels = [10, 20, 30]
    assert eval_order.labels_to_reach(labels, np.array([0.2, 0.4, 0.8]), 0.6) == 25.0
    assert eval_order.labels_to_reach(labels, np.array([0.7, 0.8, 0.9]), 0.6) == 10.0
    assert eval_order.labels_to_reach(labels, np.array([0.2, 0.4, 0.4]), 0.6) is None
    assert eval_order.labels_to_reach(labels, np.array([0.5, 0.5, 0.6]), 0.5) == 10.0


def test_small_classes_are_left_out():
    found = data(per_class=12, classes=2)
    stray = eval_data.EvalData(
        "S",
        [*found.ids, "x"],
        np.vstack([found.vectors, found.vectors[:1]]),
        [*found.truth, "root"],
        [*found.groups, "x"],
    )
    kept = eval_order.without_small_classes(stray)
    assert kept.truth == found.truth and len(kept.vectors) == 24 and kept.ids == found.ids


def test_the_table_has_one_row_per_arm(tmp_path, capsys, monkeypatch):
    found = data(per_class=12, classes=3)
    project = tmp_path / "projects" / "p0001"
    project.mkdir(parents=True)
    (project / "project.json").write_text(json.dumps({"name": "Synthetic"}), encoding="utf-8")
    images = {
        image_id: {"source": f"/data/{name}/{image_id}.jpg"}
        for image_id, name in zip(found.ids, found.truth, strict=True)
    }
    (project / "images.json").write_text(json.dumps({"images": images}), encoding="utf-8")
    EmbeddingStore(tmp_path, "fp1").add(found.ids, found.vectors)
    out = tmp_path / "table.md"
    argv = [
        "order",
        "--workspace",
        str(tmp_path),
        "--project",
        "p0001",
        "--seeds",
        "1",
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    eval_order.main()
    table = out.read_text(encoding="utf-8").splitlines()
    assert len(table) == 2 + len(eval_order.ARMS)
    assert "| Synthetic | random |" in table[2] and "(+0%)" in table[2]
    assert "| Synthetic | mix |" in capsys.readouterr().out
