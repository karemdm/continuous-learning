"""The statistics of ``sem-matching-frost`` (NumPy only, no torch)."""

import numpy as np
import pytest

from continuous_learning.ml.workers import _frost as frost

DIM = 24
GRID = (6, 6)


def tokens_of(kind, count, seed):
    """Unit-ish tokens around two directions: a class (kind 1) and the rest (kind 0)."""
    rng = np.random.default_rng(seed)
    centre = np.zeros(DIM)
    centre[kind] = 5.0
    return (centre + rng.normal(0, 1.0, (count, DIM))).astype(np.float32)


def test_rows_go_on_the_unit_sphere_and_a_zero_row_stays_zero():
    rows = np.vstack([np.full(DIM, 3.0), np.zeros(DIM)]).astype(np.float32)
    unit = frost.normalise(rows)
    assert abs(float(np.linalg.norm(unit[0])) - 1.0) < 1e-5 and not unit[1].any()


def test_the_positional_basis_is_orthonormal_and_debiasing_removes_it():
    noise = np.random.default_rng(0).normal(0, 1, (30, DIM)).astype(np.float32)
    basis = frost.positional_basis(noise)
    assert basis.shape == (DIM, round(frost.RANK_SHARE * DIM))
    assert np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-4)
    clean = frost.debias(noise, basis)
    assert np.allclose(np.linalg.norm(clean, axis=1), 1.0, atol=1e-4)
    assert float(np.abs(clean @ basis).max()) < 0.2  # what is left is the part the unit step brought back


def test_the_whitener_is_symmetric_and_positive():
    fg, bg = tokens_of(1, 40, 1), tokens_of(0, 50, 2)
    white = frost.whitener(frost.normalise(fg), frost.normalise(bg))
    assert white.shape == (DIM, DIM) and np.allclose(white, white.T, atol=1e-4)
    assert float(np.linalg.eigvalsh(white).min()) > 0


def test_a_density_is_higher_near_its_anchors_and_leaving_one_out_changes_it():
    anchors = frost.normalise(tokens_of(1, 30, 3))
    near, far = frost.normalise(tokens_of(1, 5, 4)), frost.normalise(tokens_of(0, 5, 5))
    assert float(frost.log_density(near, anchors, 0.2).mean()) > float(
        frost.log_density(far, anchors, 0.2).mean()
    )
    kept = frost.log_density(anchors, anchors, 0.2)
    left = frost.log_density(anchors, anchors, 0.2, leave_out=True)
    assert np.isfinite(left).all() and float(left.mean()) < float(kept.mean())


def test_the_bandwidth_comes_from_the_grid_and_is_the_default_for_a_tiny_support():
    fg, bg = frost.normalise(tokens_of(1, 40, 6)), frost.normalise(tokens_of(0, 40, 7))
    assert frost.choose_sigma(fg, bg, 0) in frost.SIGMAS
    assert frost.choose_sigma(fg[:1], bg, 0) == frost.DEFAULT_SIGMA
    assert frost.margin(fg[:1], bg, 0.2) == 0.0


def test_a_class_with_no_token_of_its_own_or_of_the_rest_has_no_model():
    basis = frost.positional_basis(np.random.default_rng(0).normal(0, 1, (30, DIM)).astype(np.float32))
    some = tokens_of(1, 10, 8)
    assert frost.build_model(some[:0], some, basis, 0) is None
    assert frost.build_model(some, some[:0], basis, 0) is None


def test_a_query_patch_of_the_class_scores_above_half_and_the_rest_below():
    rng = np.random.default_rng(9)
    basis = frost.positional_basis(rng.normal(0, 1, (30, DIM)).astype(np.float32))
    model = frost.build_model(tokens_of(1, 60, 10), tokens_of(0, 80, 11), basis, 0)
    query = np.vstack([tokens_of(1, 18, 12), tokens_of(0, 18, 13)])
    colour = np.vstack([np.full((18, 3), 0.9), np.full((18, 3), 0.1)]).astype(np.float32)
    probs = frost.class_probabilities(model, query, basis, colour, GRID)
    assert probs.shape == GRID and probs.dtype == np.float32
    flat = probs.reshape(-1)
    assert float(flat[:18].mean()) > 0.5 > float(flat[18:].mean())
    assert 0.0 <= float(flat.min()) and float(flat.max()) <= 1.0
    again = frost.class_probabilities(model, query, basis, colour, GRID)
    assert np.array_equal(probs, again)


@pytest.mark.parametrize("size", [10, 40, 1000])
def test_the_support_is_capped_with_the_same_room_for_every_label(size):
    labels = np.array([0] * 200 + [1] * 30 + [2] * 6)
    rows = frost.kept_rows(labels, size, 0)
    assert rows.ndim == 1 and np.array_equal(rows, np.unique(rows))
    kept_labels = labels[rows]
    if size >= labels.size:
        assert np.array_equal(rows, np.arange(labels.size))
    else:
        counts = [int((kept_labels == label).sum()) for label in (0, 1, 2)]
        assert sum(counts) <= size and counts[2] == min(6, counts[2]) and counts[0] >= counts[2]
        assert np.array_equal(rows, frost.kept_rows(labels, size, 0))


def test_leaving_anchors_out_keeps_the_whitener_and_the_bandwidth_and_needs_both_sides():
    basis = frost.positional_basis(np.random.default_rng(0).normal(0, 1, (30, DIM)).astype(np.float32))
    model = frost.build_model(tokens_of(1, 12, 14), tokens_of(0, 10, 15), basis, 0)
    fg_kept = np.arange(12) % 3 != 0
    bg_kept = np.arange(10) < 7
    smaller = frost.without(model, fg_kept, bg_kept)
    assert smaller is not None and smaller.white is model.white and smaller.sigma == model.sigma
    assert np.array_equal(smaller.fg, model.fg[fg_kept]) and np.array_equal(smaller.bg, model.bg[bg_kept])
    assert frost.without(model, np.zeros(12, bool), bg_kept) is None
    assert frost.without(model, fg_kept, np.zeros(10, bool)) is None
