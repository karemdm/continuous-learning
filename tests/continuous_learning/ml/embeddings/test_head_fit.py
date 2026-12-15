import numpy as np
import pytest

from continuous_learning.ml.embeddings import head_fit as f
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


def test_the_leave_one_out_distance_is_the_mean_cosine_distance_to_the_nearest_others():
    x = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    np.testing.assert_allclose(f.loo_distance(x, np.arange(3)), [1.5, 1.0, 1.5])
    assert f.loo_distance(x[:1], np.arange(1)).tolist() == [0.0]


@pytest.mark.parametrize("lam", [0.01, 1.0, 100.0])
def test_ridge_leave_one_out_equals_refitting_without_each_example(lam):
    x, names = clusters(6, classes=3, dim=9)
    _, y = h.class_index(names)
    fast = f.ridge_loo_scores(x, y, 3, lam, np.arange(len(y)))
    slow = np.zeros_like(fast)
    for left in range(len(y)):
        keep = np.arange(len(y)) != left
        coef, intercept = h.ridge_fit(x[keep], y[keep], 3, lam)
        slow[left] = x[left].astype(np.float64) @ coef + intercept
    np.testing.assert_allclose(fast, slow, atol=1e-8)


def test_prototype_and_knn_leave_one_out_equal_a_refit():
    x, names = clusters(5, classes=3, dim=8)
    _, y = h.class_index(names)
    fast_proto = f.loo_prototype_scores(x, y, 3, np.arange(len(y)))
    fast_knn = f.loo_knn_scores(x, y, 3, 3, np.arange(len(y)))
    for left in range(len(y)):
        keep = np.arange(len(y)) != left
        proto = h.make_prototypes(x[keep], y[keep], 3)
        np.testing.assert_allclose(fast_proto[left], x[left].astype(np.float64) @ proto.T, atol=1e-6)
        sims = (x[left : left + 1] @ x[keep].T).astype(np.float64)
        np.testing.assert_allclose(fast_knn[left], h.knn_scores(sims, y[keep], 3, 3)[0], atol=1e-9)


def test_the_ridge_lambda_comes_from_the_grid():
    x, names = clusters(6)
    lam, scores = f.choose_lambda(x, h.class_index(names)[1], 3, np.arange(18))
    assert lam in h.LAMBDAS and scores.shape == (18, 3)


# --- automatic choice, levels, determinism ---------------------------------------------------------------


def test_the_automatic_head_is_the_one_with_the_best_leave_one_out():
    # class a sits on both sides of class b on a circle: its mean points at b, so the prototype fails
    degrees = list(range(60, 80, 2)) + list(range(-80, -60, 2)) + list(range(-9, 11, 2))
    degrees += list(range(175, 195, 2))
    names = ["a"] * 20 + ["b"] * 10 + ["c"] * 10
    assert len(degrees) == len(names)
    model = f.fit(angles(degrees, noise=1.0), names)
    assert set(model.candidates) == set(h.HEADS)
    best = max(model.candidates, key=lambda name: (model.candidates[name], -h.HEADS.index(name)))
    assert model.head == best and model.loo_accuracy == model.candidates[best]
    assert model.candidates[h.HEAD_KNN] > model.candidates[h.HEAD_PROTOTYPE]
    assert model.head != h.HEAD_PROTOTYPE


def test_a_tie_goes_to_the_simplest_head():
    x, names = clusters(h.COMPARE_FROM, spread=0.05)
    model = f.fit(x, names)
    assert set(model.candidates.values()) == {1.0} and model.head == h.HEAD_PROTOTYPE


def test_below_ten_examples_in_a_class_the_automatic_head_is_always_ridge_without_a_comparison_winner():
    x, names = clusters(h.COMPARE_FROM - 1, spread=0.05)
    model = f.fit(x, names)
    assert set(model.candidates) == set(h.HEADS)  # still measured, for the card
    assert model.head == h.HEAD_RIDGE and model.lam is not None
    # a class with 10 examples among smaller ones still keeps ridge: every class must reach the limit
    mixed_x, mixed_names = clusters(h.COMPARE_FROM, spread=0.05)
    keep = [i for i, name in enumerate(mixed_names) if name != "c2" or i % h.COMPARE_FROM < 5]
    small = f.fit(mixed_x[keep], [mixed_names[i] for i in keep])
    assert small.head == h.HEAD_RIDGE


def test_with_a_class_of_one_example_ridge_is_used_and_everything_is_uncertain():
    x, names = clusters(4)
    x, names = x[:9], names[:9]  # c0 x4, c1 x4, c2 x1
    model = f.fit(x, names)
    assert model.head == h.HEAD_RIDGE and model.lam == h.DEFAULT_LAMBDA
    assert model.candidates == {} and model.loo_accuracy is None
    assert model.margin_threshold == float("inf") and model.distance_threshold == float("inf")
    assert model.describe()["likely"]["status"] == h.LIKELY_TOO_FEW
    assert set(model.predict(x).level) == {h.UNCERTAIN}


def test_dont_know_needs_five_examples_per_class_and_follows_the_distance():
    x, names = clusters(6, spread=0.1)
    model = f.fit(x, names)
    assert np.isfinite(model.distance_threshold)
    assert model.predict(x).level.count(h.DONT_KNOW) <= 1  # the support itself is near
    stranger = unit(-np.mean(x, axis=0, keepdims=True))
    assert model.predict(stranger).level == [h.DONT_KNOW]
    chosen = [0, 1, 2, 6, 7, 8, 12, 13, 14]
    few = f.fit(x[chosen], [names[i] for i in chosen])
    assert few.distance_threshold == float("inf")
    assert few.predict(stranger).level != [h.DONT_KNOW]


def test_a_clear_answer_is_likely_when_the_support_is_big_enough():
    x, names = clusters(12, spread=0.05)
    model = f.fit(x, names)
    assert np.isfinite(model.margin_threshold)
    assert model.describe()["likely"]["status"] == h.LIKELY_OK
    assert model.predict(x[:1]).level == [h.LIKELY]
    few, few_names = clusters(6, spread=0.05)  # 18 examples: the calibration is not trusted
    assert f.fit(few, few_names).margin_threshold == float("inf")


def test_the_result_is_deterministic():
    x, names = clusters(7)
    first, second = f.fit(x, names), f.fit(x.copy(), list(names))
    assert first.describe() == second.describe()
    queries = unit(np.random.default_rng(4).normal(size=(20, 12)))
    a, b = first.predict(queries), second.predict(queries)
    np.testing.assert_array_equal(a.scores, b.scores)
    np.testing.assert_array_equal(a.near, b.near)
    assert a.level == b.level


def test_unfit_supports_are_refused():
    x, names = clusters(3)
    with pytest.raises(ValueError):
        f.fit(x[:0], [])
    with pytest.raises(ValueError):
        f.fit(x, names[:-1])
    with pytest.raises(ValueError):
        f.fit(x, names, "forest")
    with pytest.raises(ValueError):
        f.fit(x[:3], ["a", "a", "a"])


@pytest.mark.parametrize("head", h.HEADS)
def test_every_head_can_be_asked_for(head):
    x, names = clusters(6, spread=0.05)
    model = f.fit(x, names, head)
    assert model.head == head
    assert (model.lam is not None) == (head == h.HEAD_RIDGE)
    assert model.describe()["head"] == head
    assert (model.predict(x).top == model.y).all()


# --- near-duplicate groups are left out whole --------------------------------------------------------


def scenes(scenes_per_class, frames, classes=3, dim=64, seed=0):
    centres = np.random.default_rng(0).normal(size=(classes, dim))
    rng = np.random.default_rng(seed)
    rows, names, groups = [], [], []
    for label in range(classes):
        for scene in range(scenes_per_class):
            base = centres[label] + 2.5 * rng.normal(size=dim)
            for _ in range(frames):
                rows.append(base + 0.05 * rng.normal(size=dim))
                names.append(f"c{label}")
                groups.append(f"c{label}-s{scene}")
    return unit(rows), names, groups


@pytest.mark.parametrize("lam", [0.01, 1.0])
def test_grouped_leave_one_out_equals_refitting_without_each_group(lam):
    x, names, groups = scenes(3, 3, dim=9)
    _, y = h.class_index(names)
    group = f.group_index(groups, len(y))
    ridge = f.ridge_loo_scores(x, y, 3, lam, group)
    proto = f.loo_prototype_scores(x, y, 3, group)
    knn = f.loo_knn_scores(x, y, 3, 2, group)
    for left in range(len(y)):
        keep = group != group[left]
        coef, intercept = h.ridge_fit(x[keep], y[keep], 3, lam)
        np.testing.assert_allclose(ridge[left], x[left].astype(np.float64) @ coef + intercept, atol=1e-8)
        prototypes = h.make_prototypes(x[keep], y[keep], 3)
        np.testing.assert_allclose(proto[left], x[left].astype(np.float64) @ prototypes.T, atol=1e-6)
        sims = (x[left : left + 1] @ x[keep].T).astype(np.float64)
        np.testing.assert_allclose(knn[left], h.knn_scores(sims, y[keep], 3, 2)[0], atol=1e-9)


def test_the_distance_skips_the_own_group_and_an_example_without_other_groups_gives_zero():
    x = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    np.testing.assert_allclose(f.loo_distance(x, np.array([0, 0, 1])), [1.0, 1.0, 1.0])
    np.testing.assert_allclose(f.loo_distance(x[:2], np.array([0, 0])), [0.0, 0.0])


def test_frames_of_a_few_scenes_give_the_accuracy_of_new_scenes_not_of_their_copies():
    x, names, groups = scenes(12, 5, seed=5)
    fresh, fresh_names, _ = scenes(40, 1, seed=105)
    alone = f.fit(x, names, h.HEAD_RIDGE)
    grouped = f.fit(x, names, h.HEAD_RIDGE, groups)
    answers = [alone.classes[index] for index in alone.predict(fresh).top]
    new = float(np.mean([answer == name for answer, name in zip(answers, fresh_names, strict=True)]))
    assert alone.loo_accuracy > new + 0.1  # one frame left out still has its copies
    assert abs(grouped.loo_accuracy - new) < 0.1
    assert grouped.distance_threshold > alone.distance_threshold


def test_a_class_with_a_single_group_has_no_leave_one_out():
    x, names, groups = scenes(1, 10)
    model = f.fit(x, names, groups=groups)
    assert model.loo_accuracy is None and model.likely["status"] == h.LIKELY_TOO_FEW
    with pytest.raises(ValueError):
        f.fit(x, names, groups=groups[:3])
