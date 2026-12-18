import numpy as np
import pytest

from continuous_learning.ml.embeddings import heads as h
from continuous_learning.ml.embeddings.head_fit import fit


def unit(rows):
    rows = np.asarray(rows, dtype=np.float64)
    return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)


def angles(degrees, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    radians = np.radians(np.asarray(degrees, dtype=float) + noise * rng.normal(size=len(degrees)))
    return unit(np.stack([np.cos(radians), np.sin(radians)], axis=1))


def clusters(per_class, classes=3, dim=12, spread=0.25, seed=1):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(classes, dim))
    names = [f"c{number}" for number in range(classes) for _ in range(per_class)]
    rows = np.repeat(centres, per_class, axis=0) + spread * rng.normal(size=(classes * per_class, dim))
    return unit(rows), names


# --- golden values worked out by hand -------------------------------------------------------------------


def test_prototype_scores_are_the_cosine_to_the_normalised_class_mean():
    support = np.array([[1, 0], [0.6, 0.8], [0, -1], [-0.6, -0.8]], dtype=np.float32)
    model = fit(support, ["a", "a", "b", "b"], h.HEAD_PROTOTYPE)
    # mean of a = (0.8, 0.4), length sqrt(0.8); mean of b = (-0.3, -0.9), length sqrt(0.9)
    np.testing.assert_allclose(model.prototypes[0], [0.8 / 0.8**0.5, 0.4 / 0.8**0.5], atol=1e-7)
    np.testing.assert_allclose(model.prototypes[1], [-0.3 / 0.9**0.5, -0.9 / 0.9**0.5], atol=1e-7)
    answer = model.predict(np.array([[1, 0]], dtype=np.float32))
    np.testing.assert_allclose(answer.scores[0], [0.894427, -0.316228], atol=1e-6)
    assert answer.classes[int(answer.top[0])] == "a"
    assert answer.margin[0] == pytest.approx(1.210655, abs=1e-6)


def test_ridge_closed_form_on_a_square_matches_the_hand_solution():
    x = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    # X'X = 2 I, X'Yc = [[1, -1], [1, -1]], so W = X'Yc / (2 + lambda); the intercept is the class share
    coef, intercept = h.ridge_fit(x, y, 2, 1.0)
    np.testing.assert_allclose(coef, [[1 / 3, -1 / 3], [1 / 3, -1 / 3]], atol=1e-12)
    np.testing.assert_allclose(intercept, [0.5, 0.5], atol=1e-12)
    scores = np.array([[1.0, 1.0]]) @ coef + intercept
    np.testing.assert_allclose(scores, [[7 / 6, -1 / 6]], atol=1e-12)


def test_ridge_dual_and_primal_forms_give_the_same_weights():
    x = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float32)
    padded = np.concatenate([x, np.zeros((4, 4), dtype=np.float32)], axis=1)  # 6 > 4: the dual form
    y = np.array([0, 1, 0, 1])
    primal, _ = h.ridge_fit(x, y, 2, 1.0)
    dual, intercept = h.ridge_fit(padded, y, 2, 1.0)
    np.testing.assert_allclose(dual[:2], primal, atol=1e-12)
    np.testing.assert_allclose(dual[2:], 0.0, atol=1e-12)
    np.testing.assert_allclose(intercept, [0.5, 0.5], atol=1e-12)


def test_cholesky_solve_solves_a_positive_definite_system():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(5, 5))
    matrix = base @ base.T + np.eye(5)
    rhs = rng.normal(size=(5, 2))
    np.testing.assert_allclose(h.cholesky_solve(matrix, rhs), np.linalg.solve(matrix, rhs), atol=1e-10)


def test_knn_scores_are_the_weighted_share_of_the_votes():
    y = np.array([0, 0, 1, 1])
    sims = np.array([[0.8, 0.96, 0.6, 0.0]])  # a query at (0.8, 0.6) against (1,0) (0.6,0.8) (0,1) (-0.6,0.8)
    np.testing.assert_allclose(h.knn_scores(sims, y, 2, 2), [[1.0, 0.0]])
    np.testing.assert_allclose(h.knn_scores(sims, y, 2, 3), [[1.76 / 2.36, 0.6 / 2.36]])
    assert h.knn_scores(np.array([[-0.5, -0.2]]), np.array([0, 1]), 2, 2).tolist() == [[0.5, 0.5]]


def test_wilson_lower_bound_is_below_the_share_and_rises_with_the_count():
    low = h.wilson_lower(np.array([10.0, 100.0, 10.0]), np.array([10.0, 100.0, 20.0]), 1.0)
    assert low[0] < 1.0 and low[1] > low[0] and low[2] < 0.5
    np.testing.assert_allclose(h.wilson_lower(np.array([5.0]), np.array([10.0]), 0.0), [0.5])


def margin_scores(margins, right):
    return np.array([[m, 0.0] if ok else [0.0, m] for m, ok in zip(margins, right, strict=True)])


def test_the_margin_calibration_keeps_the_answers_from_the_threshold_up_right_enough():
    # 40 answers: the 25 largest margins are all right, then right and wrong alternate
    margins = np.linspace(1.0, 0.05, 40)
    right = [True] * 25 + [number % 2 == 0 for number in range(15)]
    threshold, found = h.margin_calibration(margin_scores(margins, right), np.zeros(40, dtype=int))
    assert found["status"] == h.LIKELY_OK and found["loo_precision"] >= h.LIKELY_PRECISION
    assert margins[0] >= threshold  # the clean run of 25 is always inside
    assert threshold <= margins[24] + 1e-9
    assert found["loo_answers"] >= h.LIKELY_MIN_ANSWERS
    answered = int((margins >= threshold - 1e-12).sum())
    assert answered == found["loo_answers"]


def test_a_threshold_needs_enough_answers_behind_it():
    # the first 9 are right, but fewer than LIKELY_MIN_ANSWERS and the rest is wrong
    margins = np.linspace(1.0, 0.05, 40)
    right = [True] * 9 + [False] * 31
    threshold, found = h.margin_calibration(margin_scores(margins, right), np.zeros(40, dtype=int))
    assert threshold == float("inf") and found["status"] == h.LIKELY_UNREACHABLE
    assert found["loo_answers"] == 0 and found["loo_precision"] is None


def test_a_small_support_has_no_likely_and_says_why():
    scores = margin_scores(np.linspace(1.0, 0.5, 20), [True] * 20)
    threshold, found = h.margin_calibration(scores, np.zeros(20, dtype=int))
    assert threshold == float("inf") and found["status"] == h.LIKELY_TOO_FEW
    assert found["min_support"] == h.LIKELY_MIN_SUPPORT


def test_level_of_follows_distance_first_then_margin():
    assert h.level_of(0.9, 5.0, 0.5, 0.1) == h.DONT_KNOW
    assert h.level_of(0.1, 0.2, 0.5, 0.1) == h.LIKELY
    assert h.level_of(0.1, 0.05, 0.5, 0.1) == h.UNCERTAIN
    assert h.level_of(0.1, 5.0, float("inf"), float("inf")) == h.UNCERTAIN


def test_top_and_margin_with_one_class_is_the_score_itself():
    top, margin = h.top_and_margin(np.array([[0.4], [0.7]]))
    assert top.tolist() == [0, 0] and margin.tolist() == [0.4, 0.7]


# --- the leave-one-out shortcuts against a brute-force refit --------------------------------------------


def test_predictions_rank_the_classes_and_the_nearest_examples():
    x, names = clusters(5, spread=0.05)
    answer = fit(x, names).predict(x[5:7])
    assert answer.ranked(0)[0][0] == "c1" and len(answer.ranked(0)) == 3
    assert int(answer.near[0][0]) == 5 and answer.near.shape == (2, h.NEAR)
    assert answer.near_sim[0][0] == pytest.approx(1.0, abs=1e-5)


def test_a_big_batch_is_scored_in_chunks_and_an_empty_one_gives_nothing():
    x, names = clusters(5)
    model = fit(x, names)
    many = np.tile(x, (80, 1))  # 1200 rows: more than one chunk
    answer = model.predict(many)
    assert len(answer.level) == len(many) == len(answer.top)
    np.testing.assert_array_equal(answer.top[: len(x)], model.predict(x).top)
    assert model.predict(np.zeros((0, 12), dtype=np.float32)).scores.shape == (0, 3)


def test_knn_k_depends_on_the_smallest_class():
    assert h.knn_k([10, 12], 22) == 5 and h.knn_k([3, 9], 12) == 2 and h.knn_k([2, 2], 4) == 1
    assert h.knn_k([1, 1], 2) == 1
    assert h.finite_or_none(float("inf")) is None and h.finite_or_none(2.5) == 2.5


def test_the_likely_cutoff_starts_where_all_right_can_pass():
    assert h.first_passing_count() == 25
    ranked = np.linspace(1.0, 0.0, 30)
    assert h.likely_cutoff(ranked[:24], np.arange(1, 25)) is None  # 24 right are never enough
    assert h.likely_cutoff(ranked, np.arange(1, 31)) == 29


def test_the_likely_cutoff_stops_at_the_first_failing_threshold():
    # 30 right, 5 wrong, then 150 right: the lowest passing count is far below, but the scan stops at the dip
    right = np.array([1] * 30 + [0] * 5 + [1] * 150)
    hits = np.cumsum(right)
    passing = h.wilson_lower(hits, np.arange(1, 186)) >= h.LIKELY_PRECISION
    assert passing[-1] and not passing[34]
    last = h.likely_cutoff(np.linspace(1.0, 0.0, 185), hits)
    assert last is not None and last < 34 and passing[24 : last + 1].all()


def test_the_margin_calibration_keeps_its_promise_on_new_answers():
    # precision rises with the margin; the threshold chosen on 100 answers is checked on many new ones
    rng = np.random.default_rng(0)
    fresh = rng.random(100_000)
    fresh_right = rng.random(fresh.size) < 0.7 + 0.3 * fresh
    shares = []
    for _ in range(300):
        margins = rng.random(100)
        right = rng.random(100) < 0.7 + 0.3 * margins
        threshold, _ = h.margin_calibration(margin_scores(margins, right), np.zeros(100, dtype=int))
        if np.isfinite(threshold):
            shares.append(fresh_right[fresh >= threshold].mean())
    assert len(shares) > 50 and np.mean(np.array(shares) < h.LIKELY_PRECISION) <= 0.05
