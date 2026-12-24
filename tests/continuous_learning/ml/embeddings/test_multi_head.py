"""Tests of ml.embeddings.multi_head."""

import numpy as np
import pytest

from continuous_learning.ml.embeddings.multi_head import (
    DEFAULT,
    DEFAULT_THRESHOLD,
    MultiModel,
    best_threshold,
    choose_thresholds,
    crossfit_answers,
    crossfit_thresholds,
    fit_logistic,
    fold_of,
    out_of_fold,
    targets_of,
)


def corners(count, seed=0):
    """Embeddings near two axes: class a on the first, class b on the second, both on images with both."""
    rng = np.random.default_rng(seed)
    labels = [("a",), ("b",), ("a", "b"), ()] * (count // 4)
    rows = []
    for names in labels:
        row = rng.normal(0, 0.05, 4)
        row[0] += 1.0 if "a" in names else 0.0
        row[1] += 1.0 if "b" in names else 0.0
        row[3] += 1.0 if not names else 0.0
        rows.append(row)
    return np.asarray(rows), labels


def test_targets_mark_each_class_of_each_image_and_none_of_these_is_all_no():
    found = targets_of([("b",), (), ("a", "b", "z")], ("a", "b"))
    assert found.tolist() == [[False, True], [False, False], [True, True]]


def test_the_head_learns_each_class_on_its_own_and_keeps_what_the_card_needs():
    x, labels = corners(40)
    truth = targets_of(labels, ("a", "b"))
    weights, bias = fit_logistic(x / np.linalg.norm(x, axis=1, keepdims=True), truth)
    model = MultiModel(("a", "b"), weights, bias, np.full(2, DEFAULT_THRESHOLD), (DEFAULT, DEFAULT))
    answers = model.probabilities(x) >= 0.5
    assert (answers == truth).mean() > 0.95
    assert model.head == "sigmoid"
    assert model.describe()["thresholds"]["a"] == {"threshold": 0.5, "source": "default"}
    assert sorted(model.arrays()) == ["bias", "classes", "kind", "thresholds", "weights"]


def test_the_threshold_gives_the_best_f1_and_falls_back_without_enough_images():
    truth = np.array([True, True, False, True, False, False])
    probability = np.array([0.9, 0.8, 0.7, 0.6, 0.3, 0.1])
    assert best_threshold(truth, probability) == pytest.approx(
        0.45
    )  # keeps the four best, between 0.6 and 0.3
    assert best_threshold(np.zeros(3, bool), probability[:3]) == DEFAULT_THRESHOLD
    few = (np.zeros((4, 1), bool), np.zeros((4, 1)))
    many = (np.array([[True]] * 6 + [[False]] * 2), np.array([[0.9]] * 6 + [[0.2]] * 2))
    thresholds, sources = choose_thresholds(many, few)
    assert sources == ("support",) and 0.2 < thresholds[0] < 0.9
    assert choose_thresholds(few, few)[1] == (DEFAULT,)


def test_folds_keep_groups_whole_and_out_of_fold_needs_two_of_them():
    fold = fold_of(["g1", "g1", "g2", "g3", "g2"], 2)
    assert fold[0] == fold[1] and fold[2] == fold[4]
    x, labels = corners(8)
    truth = targets_of(labels, ("a", "b"))
    assert (out_of_fold(x, truth, ["same"] * 8) == DEFAULT_THRESHOLD).all()
    assert out_of_fold(x, truth, [str(n) for n in range(8)]).shape == (8, 2)


def test_an_image_kept_to_measure_is_answered_with_thresholds_of_the_other_folds():
    truth = np.array([[True], [False]] * 10)
    probability = np.array([[0.8], [0.2]] * 10)
    answers = crossfit_answers(truth, probability, [str(n) for n in range(20)], np.array([0.99]))
    assert (answers == truth).all()  # each fold has enough images in the others to choose its threshold
    assert not crossfit_answers(truth, probability, ["one"] * 20, np.array([0.99])).any()


def test_each_image_gets_the_thresholds_of_the_other_folds_or_the_fallback():
    truth = np.array([[True, False], [False, False]] * 10)
    probability = np.array([[0.8, 0.3], [0.2, 0.1]] * 10)
    cuts = crossfit_thresholds(truth, probability, [str(n) for n in range(20)], np.array([0.99, 0.7]))
    assert cuts.shape == (20, 2) and (cuts[:, 0] < 0.8).all() and (cuts[:, 0] > 0.2).all()
    assert (cuts[:, 1] == 0.7).all()  # no image shows the second class: the fallback
    alone = crossfit_thresholds(truth, probability, ["one"] * 20, np.array([0.99, 0.7]))
    assert (alone == np.array([0.99, 0.7])).all()
