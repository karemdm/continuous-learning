import numpy as np
import pytest

from continuous_learning.ml.embeddings import heads as h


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
    model = h.fit(support, ["a", "a", "b", "b"], h.HEAD_PROTOTYPE)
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


def test_the_leave_one_out_distance_is_the_mean_cosine_distance_to_the_nearest_others():
    x = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    np.testing.assert_allclose(h.loo_distance(x), [1.5, 1.0, 1.5])
    assert h.loo_distance(x[:1]).tolist() == [0.0]


def test_level_of_follows_distance_first_then_margin():
    assert h.level_of(0.9, 5.0, 0.5, 0.1) == h.DONT_KNOW
    assert h.level_of(0.1, 0.2, 0.5, 0.1) == h.LIKELY
    assert h.level_of(0.1, 0.05, 0.5, 0.1) == h.UNCERTAIN
    assert h.level_of(0.1, 5.0, float("inf"), float("inf")) == h.UNCERTAIN


def test_top_and_margin_with_one_class_is_the_score_itself():
    top, margin = h.top_and_margin(np.array([[0.4], [0.7]]))
    assert top.tolist() == [0, 0] and margin.tolist() == [0.4, 0.7]


# --- the leave-one-out shortcuts against a brute-force refit --------------------------------------------


@pytest.mark.parametrize("lam", [0.01, 1.0, 100.0])
def test_ridge_leave_one_out_equals_refitting_without_each_example(lam):
    x, names = clusters(6, classes=3, dim=9)
    _, y = h.class_index(names)
    fast = h.ridge_loo_scores(x, y, 3, lam)
    slow = np.zeros_like(fast)
    for left in range(len(y)):
        keep = np.arange(len(y)) != left
        coef, intercept = h.ridge_fit(x[keep], y[keep], 3, lam)
        slow[left] = x[left].astype(np.float64) @ coef + intercept
    np.testing.assert_allclose(fast, slow, atol=1e-8)


def test_prototype_and_knn_leave_one_out_equal_a_refit():
    x, names = clusters(5, classes=3, dim=8)
    _, y = h.class_index(names)
    fast_proto = h.loo_prototype_scores(x, y, 3)
    fast_knn = h.loo_knn_scores(x, y, 3, 3)
    for left in range(len(y)):
        keep = np.arange(len(y)) != left
        proto = h.make_prototypes(x[keep], y[keep], 3)
        np.testing.assert_allclose(fast_proto[left], x[left].astype(np.float64) @ proto.T, atol=1e-6)
        sims = (x[left : left + 1] @ x[keep].T).astype(np.float64)
        np.testing.assert_allclose(fast_knn[left], h.knn_scores(sims, y[keep], 3, 3)[0], atol=1e-9)


def test_the_ridge_lambda_comes_from_the_grid():
    x, names = clusters(6)
    lam, scores = h.choose_lambda(x, h.class_index(names)[1], 3)
    assert lam in h.LAMBDAS and scores.shape == (18, 3)


# --- automatic choice, levels, determinism ---------------------------------------------------------------


def test_the_automatic_head_is_the_one_with_the_best_leave_one_out():
    # class a sits on both sides of class b on a circle: its mean points at b, so the prototype fails
    degrees = list(range(60, 80, 2)) + list(range(-80, -60, 2)) + list(range(-9, 11, 2))
    degrees += list(range(175, 195, 2))
    names = ["a"] * 20 + ["b"] * 10 + ["c"] * 10
    assert len(degrees) == len(names)
    model = h.fit(angles(degrees, noise=1.0), names)
    assert set(model.candidates) == set(h.HEADS)
    best = max(model.candidates, key=lambda name: (model.candidates[name], -h.HEADS.index(name)))
    assert model.head == best and model.loo_accuracy == model.candidates[best]
    assert model.candidates[h.HEAD_KNN] > model.candidates[h.HEAD_PROTOTYPE]
    assert model.head != h.HEAD_PROTOTYPE


def test_a_tie_goes_to_the_simplest_head():
    x, names = clusters(h.COMPARE_FROM, spread=0.05)
    model = h.fit(x, names)
    assert set(model.candidates.values()) == {1.0} and model.head == h.HEAD_PROTOTYPE


def test_below_ten_examples_in_a_class_the_automatic_head_is_always_ridge_without_a_comparison_winner():
    x, names = clusters(h.COMPARE_FROM - 1, spread=0.05)
    model = h.fit(x, names)
    assert set(model.candidates) == set(h.HEADS)  # still measured, for the card
    assert model.head == h.HEAD_RIDGE and model.lam is not None
    # a class with 10 examples among smaller ones still keeps ridge: every class must reach the limit
    mixed_x, mixed_names = clusters(h.COMPARE_FROM, spread=0.05)
    keep = [i for i, name in enumerate(mixed_names) if name != "c2" or i % h.COMPARE_FROM < 5]
    small = h.fit(mixed_x[keep], [mixed_names[i] for i in keep])
    assert small.head == h.HEAD_RIDGE


def test_with_a_class_of_one_example_ridge_is_used_and_everything_is_uncertain():
    x, names = clusters(4)
    x, names = x[:9], names[:9]  # c0 x4, c1 x4, c2 x1
    model = h.fit(x, names)
    assert model.head == h.HEAD_RIDGE and model.lam == h.DEFAULT_LAMBDA
    assert model.candidates == {} and model.loo_accuracy is None
    assert model.margin_threshold == float("inf") and model.distance_threshold == float("inf")
    assert model.describe()["likely"]["status"] == h.LIKELY_TOO_FEW
    assert set(model.predict(x).level) == {h.UNCERTAIN}


def test_dont_know_needs_five_examples_per_class_and_follows_the_distance():
    x, names = clusters(6, spread=0.1)
    model = h.fit(x, names)
    assert np.isfinite(model.distance_threshold)
    assert model.predict(x).level.count(h.DONT_KNOW) <= 1  # the support itself is near
    stranger = unit(-np.mean(x, axis=0, keepdims=True))
    assert model.predict(stranger).level == [h.DONT_KNOW]
    chosen = [0, 1, 2, 6, 7, 8, 12, 13, 14]
    few = h.fit(x[chosen], [names[i] for i in chosen])
    assert few.distance_threshold == float("inf")
    assert few.predict(stranger).level != [h.DONT_KNOW]


def test_a_clear_answer_is_likely_when_the_support_is_big_enough():
    x, names = clusters(12, spread=0.05)
    model = h.fit(x, names)
    assert np.isfinite(model.margin_threshold)
    assert model.describe()["likely"]["status"] == h.LIKELY_OK
    assert model.predict(x[:1]).level == [h.LIKELY]
    few, few_names = clusters(6, spread=0.05)  # 18 examples: the calibration is not trusted
    assert h.fit(few, few_names).margin_threshold == float("inf")


def test_the_result_is_deterministic():
    x, names = clusters(7)
    first, second = h.fit(x, names), h.fit(x.copy(), list(names))
    assert first.describe() == second.describe()
    queries = unit(np.random.default_rng(4).normal(size=(20, 12)))
    a, b = first.predict(queries), second.predict(queries)
    np.testing.assert_array_equal(a.scores, b.scores)
    np.testing.assert_array_equal(a.near, b.near)
    assert a.level == b.level


def test_predictions_rank_the_classes_and_the_nearest_examples():
    x, names = clusters(5, spread=0.05)
    answer = h.fit(x, names).predict(x[5:7])
    assert answer.ranked(0)[0][0] == "c1" and len(answer.ranked(0)) == 3
    assert int(answer.near[0][0]) == 5 and answer.near.shape == (2, h.NEAR)
    assert answer.near_sim[0][0] == pytest.approx(1.0, abs=1e-5)


def test_a_big_batch_is_scored_in_chunks_and_an_empty_one_gives_nothing():
    x, names = clusters(5)
    model = h.fit(x, names)
    many = np.tile(x, (80, 1))  # 1200 rows: more than one chunk
    answer = model.predict(many)
    assert len(answer.level) == len(many) == len(answer.top)
    np.testing.assert_array_equal(answer.top[: len(x)], model.predict(x).top)
    assert model.predict(np.zeros((0, 12), dtype=np.float32)).scores.shape == (0, 3)


def test_unfit_supports_are_refused():
    x, names = clusters(3)
    with pytest.raises(ValueError):
        h.fit(x[:0], [])
    with pytest.raises(ValueError):
        h.fit(x, names[:-1])
    with pytest.raises(ValueError):
        h.fit(x, names, "forest")
    with pytest.raises(ValueError):
        h.fit(x[:3], ["a", "a", "a"])


@pytest.mark.parametrize("head", h.HEADS)
def test_every_head_can_be_asked_for(head):
    x, names = clusters(6, spread=0.05)
    model = h.fit(x, names, head)
    assert model.head == head
    assert (model.lam is not None) == (head == h.HEAD_RIDGE)
    assert model.describe()["head"] == head
    assert (model.predict(x).top == model.y).all()


def test_knn_k_depends_on_the_smallest_class():
    assert h.knn_k([10, 12], 22) == 5 and h.knn_k([3, 9], 12) == 2 and h.knn_k([2, 2], 4) == 1
    assert h.knn_k([1, 1], 2) == 1
    assert h.finite_or_none(float("inf")) is None and h.finite_or_none(2.5) == 2.5
