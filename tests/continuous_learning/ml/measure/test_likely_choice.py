import pytest
from tests.continuous_learning.ml.measure.test_coverage import ranked

from continuous_learning.core.errors_ml import CoverageNotAvailable, LikelyLevelNotOnCurve
from continuous_learning.ml.measure import likely_choice as lc
from continuous_learning.ml.measure.coverage import coverage_curve
from continuous_learning.ml.versions.models import read_card, reserve_number, write_card


def drawn(target=None):
    scores, right, groups = ranked()
    return coverage_curve(scores, right, groups, True, 0.5, target=target)


def test_a_choice_is_a_level_of_the_curve_with_enough_answers():
    found = drawn()
    row = found["curve"][3]
    assert lc.choice_row(found, row["level"] + 1e-9, 7) == row
    with pytest.raises(LikelyLevelNotOnCurve) as raised:
        lc.choice_row(found, 123.0, 7)
    levels = [round(row["level"], 4) for row in found["curve"] if row["enough"]]
    assert (raised.value.params["low"], raised.value.params["high"]) == (min(levels), max(levels))
    assert "coverage" not in raised.value.translate("en")  # the level is named, not an undrawn curve


def test_no_choice_without_a_curve():
    found = coverage_curve([0.1] * 4, [True] * 4, ["a"] * 4, False, 0.5)
    with pytest.raises(CoverageNotAvailable) as raised:
        lc.choice_row(found, 0.1, 7)
    assert raised.value.params["reason"] == "not_enough_data"


def test_make_choice_keeps_what_was_measured_at_the_level():
    found = drawn(0.8)
    row = found["curve"][2]
    choice = lc.make_choice(found, row, 0.8)
    assert choice["level"] == row["level"] and choice["n"] == row["n"] and choice["target"] == 0.8
    assert choice["accuracy"] == row["accuracy"] and choice["measured"] == found["n"] and choice["chosen_at"]


def test_a_choice_is_written_read_with_the_card_and_cleared(tmp_path):
    number = reserve_number(tmp_path)
    write_card(tmp_path, number, {"type": "classification"})
    assert "likely_choice" not in read_card(tmp_path, number) and not lc.clear_choice(tmp_path, number)
    found = drawn()
    choice = lc.make_choice(found, found["curve"][1], None)
    lc.write_choice(tmp_path, number, choice)
    assert read_card(tmp_path, number)["likely_choice"] == choice
    assert lc.clear_choice(tmp_path, number) and "likely_choice" not in read_card(tmp_path, number)


def test_a_choice_is_kept_as_a_target_share_right():
    row = {"accuracy": {"value": 0.97, "low": 0.9178, "high": 0.99}}
    assert lc.target_of(row, 0.95) == 0.95 and lc.target_of(row, None) == 0.917
    found = drawn()
    assert lc.make_choice(found, found["curve"][1], None)["target"] <= found["curve"][1]["accuracy"]["low"]
