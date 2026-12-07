import numpy as np
import pytest

from continuous_learning.ml.workers import _dense_head as head


def test_patch_fractions_pool_the_class_map_into_the_grid():
    found = np.zeros((4, 4), dtype=np.uint8)
    found[:, :2] = 1
    found[0, 2] = 2
    fractions = head.patch_fractions(found, (2, 2), 3)
    assert fractions.shape == (2, 2, 3)
    assert np.allclose(fractions.sum(axis=2), 1.0)
    assert np.allclose(fractions[0, 0], [0, 1, 0]) and np.allclose(fractions[0, 1], [0.75, 0, 0.25])


def test_a_grid_larger_than_the_image_takes_the_nearest_pixel():
    found = np.array([[0, 1]], dtype=np.uint8)
    fractions = head.patch_fractions(found, (2, 4), 2)
    assert np.allclose(fractions.sum(axis=2), 1.0)
    assert fractions[1, 3].argmax() == 1 and fractions[0, 0].argmax() == 0


def test_patch_labels_leave_mixed_patches_out():
    fractions = np.array([[0.9, 0.1], [0.5, 0.5], [0.3, 0.7]], dtype=np.float32)
    assert head.patch_labels(fractions, 0.6).tolist() == [0, -1, 1]
    assert head.patch_labels(fractions, 0.5).tolist() == [0, 0, 1]


def test_class_weights_favour_the_rare_class_and_ignore_missing_ones():
    labels = np.array([0] * 90 + [1] * 10)
    weights = head.class_weights(labels, 3)
    assert weights[1] > weights[0] and weights[2] == 0
    assert np.isclose(weights[labels].mean(), 1.0)
    capped = head.class_weights(np.array([0] * 1000 + [1]), 2)
    assert capped[1] <= head.MAX_CLASS_WEIGHT * capped[0] + 1e-4


def separable(count=400, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, count)
    tokens = rng.standard_normal((count, 8)).astype(np.float32) * 0.3
    tokens[np.arange(count), labels] += 3.0
    return tokens, labels


@pytest.mark.parametrize("kind", [head.LOGISTIC, head.MLP])
def test_both_heads_learn_separable_patches(kind):
    tokens, labels = separable()
    fitted = head.fit_head(tokens, labels, 3, kind, 0, owners=np.arange(len(labels)) % 6)
    assert fitted.kind == kind
    probs = head.head_probs(fitted, tokens)
    assert probs.shape == (len(labels), 2)
    guesses = np.where(probs.max(axis=1) >= 0.5, probs.argmax(axis=1) + 1, 0)
    assert (guesses == labels).mean() > 0.95
    assert ((fitted.thresholds >= 0.1) & (fitted.thresholds <= 0.9)).all()


def test_the_prototype_head_needs_no_fitting_and_separates_the_patches():
    tokens, labels = separable()
    fitted = head.fit_head(tokens, labels, 3, head.PROTOTYPE, 0, owners=np.arange(len(labels)) % 6)
    again = head.fit_head(tokens, labels, 3, head.PROTOTYPE, 99, owners=np.arange(len(labels)) % 6)
    assert all(np.array_equal(a, b) for a, b in zip(fitted.weights, again.weights, strict=True))
    probs = head.head_probs(fitted, tokens)
    assert probs.shape == (len(labels), 2)
    guesses = np.where(probs.max(axis=1) >= 0.5, probs.argmax(axis=1) + 1, 0)
    assert (guesses == labels).mean() > 0.95


def test_a_label_with_no_patch_never_wins_in_the_prototype_head():
    tokens, labels = separable()
    weights = head.prototype_layers(
        (tokens - tokens.mean(axis=0)) / tokens.std(axis=0), np.minimum(labels, 1), 3
    )
    logits = tokens @ weights[0] + weights[1]
    assert (logits.argmax(axis=1) != 2).all()


def test_the_same_seed_gives_the_same_head():
    tokens, labels = separable()
    first = head.fit_head(tokens, labels, 3, head.MLP, 4)
    second = head.fit_head(tokens, labels, 3, head.MLP, 4)
    assert all(np.array_equal(a, b) for a, b in zip(first.weights, second.weights, strict=True))


def test_without_folds_every_threshold_is_one_half():
    tokens, labels = separable()
    assert head.fit_head(tokens, labels, 3, head.LOGISTIC, 0).thresholds.tolist() == [0.5, 0.5]
    one_image = head.fit_head(tokens, labels, 3, head.LOGISTIC, 0, owners=np.zeros(len(labels), int))
    assert one_image.thresholds.tolist() == [0.5, 0.5]


def test_folds_with_one_label_only_keep_the_default():
    tokens = np.random.default_rng(0).standard_normal((20, 4)).astype(np.float32)
    labels = np.zeros(20, dtype=np.int64)
    labels[0] = 1
    owners = np.arange(20) % 2
    found = head.calibrate(tokens, labels, 2, head.LOGISTIC, 0, owners)
    assert found.tolist() == [0.5]


def test_choose_thresholds_keeps_the_best_iou_per_class():
    probs = np.array([[0.0, 0.35, 0.0], [0.0, 0.32, 0.0], [0.0, 0.2, 0.0]], dtype=np.float32)
    labels = np.array([1, 1, 0])
    chosen = head.choose_thresholds(probs, labels, 3)
    assert 0.2 < chosen[0] <= 0.3 + 1e-6 and chosen[1] == 0.5


def test_remap_moves_the_threshold_to_one_half_and_keeps_the_order():
    probs = np.array([[0.0, 0.0], [0.2, 0.7], [0.3, 0.8], [1.0, 1.0]], dtype=np.float32)
    found = head.remap(probs, np.array([0.2, 0.8], dtype=np.float32))
    assert np.allclose(found[:, 0], [0.0, 0.5, 0.5 + 0.5 * 0.1 / 0.8, 1.0])
    assert np.allclose(found[:, 1], [0.0, 0.5 * 0.7 / 0.8, 0.5, 1.0])


def test_bilinear_keeps_a_constant_and_the_corners():
    planes = np.array([[[0.0, 1.0], [0.0, 1.0]]], dtype=np.float32)
    found = head.bilinear(planes, (4, 8))
    assert found.shape == (1, 4, 8)
    assert found[0, 0, 0] == 0.0 and found[0, 0, -1] == 1.0 and np.all(np.diff(found[0, 0]) >= 0)
    assert np.allclose(head.bilinear(np.full((2, 3, 3), 0.4, np.float32), (5, 7)), 0.4)


def test_box_mean_averages_a_window_smaller_at_the_border():
    values = np.arange(9, dtype=np.float64).reshape(3, 3)
    found = head.box_mean(values, 1)
    assert found[1, 1] == 4.0 and found[0, 0] == np.mean([0, 1, 3, 4])


def test_refine_pulls_the_edge_of_a_region_to_the_edge_of_the_image():
    probs = np.array([[[1.0, 0.0], [1.0, 0.0]]], dtype=np.float32)
    guide = np.zeros((8, 8), dtype=np.float32)
    guide[:, :4] = 1.0
    found = head.refine(probs, guide)
    assert found.shape == (1, 8, 8) and float(found.min()) >= 0 and float(found.max()) <= 1
    stretched = head.bilinear(probs, (8, 8))
    edge_gap = found[0, :, 3] - found[0, :, 4]
    assert (edge_gap > (stretched[0, :, 3] - stretched[0, :, 4])).all()


def test_a_head_survives_its_arrays():
    tokens, labels = separable()
    for kind in (head.LOGISTIC, head.MLP):
        fitted = head.fit_head(tokens, labels, 3, kind, 0)
        again = head.head_of(head.head_arrays(fitted))
        assert again.kind == kind and np.array_equal(
            head.head_probs(again, tokens), head.head_probs(fitted, tokens)
        )
