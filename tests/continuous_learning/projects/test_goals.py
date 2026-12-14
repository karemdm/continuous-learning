import json

import pytest

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.projects.goals import DEFAULT_PER_CLASS, goal_path, read_goal, write_goal


def test_the_default_is_ten_per_class(tmp_path):
    assert read_goal(tmp_path, "classification") == DEFAULT_PER_CLASS == 10
    assert not goal_path(tmp_path).exists()


def test_a_goal_round_trips_per_type(tmp_path):
    write_goal(tmp_path, "classification", 25)
    write_goal(tmp_path, "detection", 5)
    assert read_goal(tmp_path, "classification") == 25
    assert read_goal(tmp_path, "detection") == 5
    assert read_goal(tmp_path, "anomaly") == 10


@pytest.mark.parametrize("value", [0, -1, 10001])
def test_a_goal_out_of_range_is_not_written(tmp_path, value):
    with pytest.raises(ValueError):
        write_goal(tmp_path, "classification", value)
    assert not goal_path(tmp_path).exists()


@pytest.mark.parametrize("value", [0, 10001, "5", True, None, 2.5])
def test_a_damaged_value_is_reported(tmp_path, value):
    goal_path(tmp_path).write_text(
        json.dumps({"format_version": 1, "types": {"classification": {"per_class": value}}}), encoding="utf-8"
    )
    with pytest.raises(DamagedFile):
        read_goal(tmp_path, "classification")
