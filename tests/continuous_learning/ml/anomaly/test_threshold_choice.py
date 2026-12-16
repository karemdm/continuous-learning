"""Tests of threshold_choice."""

import numpy as np
import pytest

from continuous_learning.ml.anomaly import threshold_choice
from continuous_learning.ml.anomaly.threshold_choice import (
    DEFECTS,
    FALSE_ALARMS,
    enough,
    preview,
    saved_goal,
    sides_of,
    threshold_for,
    threshold_used,
)
from continuous_learning.ml.versions.models import reserve_number, write_card

NORMAL = "normal"


def sides(normal, defects):
    """Make the sides of a set of scores.

    Args:
        normal: the scores of the Normal images.
        defects: the scores of the defect images.

    Returns:
        ``sides_of`` of them.
    """
    kept = {f"n{i}": value for i, value in enumerate(normal)} | {f"d{i}": v for i, v in enumerate(defects)}
    reference = {key: NORMAL if key.startswith("n") else "defect" for key in kept}
    return sides_of(kept, reference, NORMAL)


def test_a_defect_goal_catches_at_least_its_share_of_the_defect_images():
    both = sides([0.1, 0.2, 0.3, 0.4], [0.25, 0.5, 0.6, 0.7])
    assert threshold_for(both, DEFECTS, 0.75) == pytest.approx(0.45)  # halfway below the third defect
    found = preview(both, DEFECTS, 1.0)
    assert found["defects_found"]["hits"] == 4 and found["normal_flagged"]["hits"] == 2


def test_a_false_alarm_goal_flags_at_most_its_share_of_the_normal_images():
    both = sides([0.1, 0.2, 0.3, 0.4], [0.25, 0.5, 0.6, 0.7])
    assert threshold_for(both, FALSE_ALARMS, 0.0) == 0.4
    assert preview(both, FALSE_ALARMS, 0.5)["normal_flagged"]["hits"] == 2
    assert preview(both, FALSE_ALARMS, 0.99)["normal_flagged"]["hits"] == 3
    assert threshold_for(both, FALSE_ALARMS, 1.0) < 0.1  # every image is above it


def test_a_goal_on_an_empty_side_has_no_threshold():
    only_normal = sides([0.1, 0.2], [])
    assert threshold_for(only_normal, DEFECTS, 0.9) is None
    assert preview(only_normal, DEFECTS, 0.9) == {"goal": DEFECTS, "target": 0.9, "threshold": None}
    assert threshold_for(sides([], [0.5]), DEFECTS, 0.9) == float(np.nextafter(0.5, -np.inf))


def test_the_goal_chosen_last_sets_the_threshold_of_the_next_version(tmp_path, monkeypatch):
    assert saved_goal(tmp_path) is None
    for goal, when in ((DEFECTS, "2026-01-02"), (FALSE_ALARMS, "2026-01-01")):
        number = reserve_number(tmp_path)
        write_card(tmp_path, number, {"type": "anomaly"})
        threshold_choice.write_choice(tmp_path, number, {"goal": goal, "target": 0.8, "chosen_at": when})
    assert saved_goal(tmp_path) == {"goal": DEFECTS, "target": 0.8, "model": 1}
    many = sides(list(np.linspace(0, 1, 10)), list(np.linspace(0.5, 1.5, 10)))
    assert enough(many) and not enough(sides([0.1], [0.9]))
    value, used = threshold_used(saved_goal(tmp_path), many)
    assert used["source"] == "target" and preview(many, DEFECTS, 0.8)["threshold"] == value
    assert threshold_used(saved_goal(tmp_path), sides([0.1], [0.9]))[1]["reason"] == "not_enough_data"
    assert threshold_used(None, many) == (None, None)
    assert threshold_choice.clear_choice(tmp_path, 1) and not threshold_choice.clear_choice(tmp_path, 1)


def test_two_scores_a_rounding_apart_still_keep_the_defect_above_the_threshold():
    close = sides([0.59], [0.3 + 0.25 + 0.04])  # 0.5900000000000001
    assert preview(close, DEFECTS, 1.0)["defects_found"]["hits"] == 1
