import numpy as np

from continuous_learning.ml.embeddings.heads import LIKELY_MIN_ANSWERS
from continuous_learning.ml.measure import coverage as cov


def ranked(count=200, seed=1):
    """Confidence tells the truth most of the time: the higher the score, the likelier a right answer."""
    rng = np.random.default_rng(seed)
    scores = rng.uniform(0, 1, count)
    right = rng.uniform(0, 1, count) < 0.5 + 0.5 * scores
    groups = [f"g{n}" for n in range(count)]
    return scores, right, groups


def test_the_coverage_never_falls_as_the_level_goes_down():
    scores, right, groups = ranked()
    found = cov.coverage_curve(scores, right, groups, True, 0.5)
    curve = found["curve"]
    levels = [row["level"] for row in curve]
    assert found["status"] == "measured" and levels == sorted(levels, reverse=True)
    coverage = [row["coverage"] for row in curve]
    assert coverage == sorted(coverage) and len(curve) <= cov.MAX_POINTS
    assert all(row["n"] >= LIKELY_MIN_ANSWERS and row["enough"] for row in curve)
    assert curve[0]["accuracy"]["value"] >= curve[-1]["accuracy"]["value"]
    assert all(row["accuracy"]["low"] <= row["accuracy"]["value"] <= row["accuracy"]["high"] for row in curve)


def test_a_target_gives_the_lowest_level_that_surely_reaches_it():
    scores, right, groups = ranked(400)
    found = cov.coverage_curve(scores, right, groups, True, 0.5, target=0.8)["target"]
    assert found["reachable"] and found["level"]["accuracy"]["low"] >= 0.8
    below = [row for row in found_curve(scores, right, groups) if row["level"] < found["level"]["level"]]
    assert all(row["accuracy"]["low"] < 0.8 for row in below)


def found_curve(scores, right, groups):
    return cov.coverage_curve(scores, right, groups, True, None)["curve"]


def test_a_target_that_no_level_reaches_is_not_reachable():
    scores, right, groups = ranked()
    found = cov.coverage_curve(scores, right, groups, True, None, target=1.0)["target"]
    assert found == {"target": 1.0, "reachable": False, "level": None}


def test_below_the_floor_there_is_no_curve_and_no_number():
    scores, right, groups = ranked(30)
    found = cov.coverage_curve(scores, right, groups, False, 0.5, target=0.9)
    assert found == {"source": "reference", "n": 30, "min_answers": 10, "status": "not_enough_data"}
    assert cov.coverage_curve([], [], [], True, None)["status"] == "none"


def test_a_level_that_keeps_too_few_images_shows_no_percentage():
    scores, right, groups = ranked()
    row = cov.coverage_curve(scores, right, groups, True, 2.0)["current"]
    assert row["n"] == 0 and row["enough"] is False and "accuracy" not in row and row["level"] == 2.0
    few = cov.coverage_curve(scores, right, groups, True, float(np.sort(scores)[-3]))["current"]
    assert few["n"] == 3 and "accuracy" not in few
    never = cov.coverage_curve(scores, right, groups, True, None)["current"]
    assert never["level"] is None and never["n"] == 0 and never["coverage"] == 0.0


def test_an_answer_that_is_never_likely_stays_out_of_every_level():
    scores, right, groups = ranked(100)
    scores[:50] = cov.NEVER
    found = cov.coverage_curve(scores, right, groups, True, None)
    assert max(row["coverage"] for row in found["curve"]) <= 0.5


def test_perfect_answers_get_the_wilson_interval_not_a_certain_one():
    scores = np.linspace(0, 1, 40)
    groups = [f"g{n // 2}" for n in range(40)]
    row = cov.coverage_curve(scores, [True] * 40, groups, True, None)["curve"][-1]
    assert row["accuracy"]["value"] == 1.0 and row["accuracy"]["bound"] == "wilson"
    assert row["accuracy"]["low"] < 1.0


def test_the_same_answers_give_the_same_curve():
    scores, right, groups = ranked()
    first = cov.coverage_curve(scores, right, groups, True, 0.4, 0.8)
    assert first == cov.coverage_curve(scores, right, groups, True, 0.4, 0.8)
    assert first["seed"] == 0 and first["resamples"] == 1000
    other = cov.coverage_curve(scores, right, groups, True, 0.4, 0.8, seed=7)
    assert other["curve"] != first["curve"]
