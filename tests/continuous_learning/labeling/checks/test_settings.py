"""Tests of labeling.checks.settings."""

import json

import pytest

from continuous_learning.core.workspace import Workspace
from continuous_learning.labeling.checks.issues import Limits
from continuous_learning.labeling.checks.settings import SETTINGS_FILE, CheckSettings, limits_of
from continuous_learning.projects.projects import Projects


@pytest.fixture
def stores(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        yield projects, projects.create("Parts", types=["detection"]).id


def test_a_project_without_settings_uses_the_defaults(stores):
    projects, pid = stores
    assert CheckSettings(projects).limits(pid) == Limits()
    assert not (projects.path_of(pid) / SETTINGS_FILE).exists()


def test_saved_thresholds_are_read_back_and_the_defaults_remove_the_file(stores):
    projects, pid = stores
    settings = CheckSettings(projects)
    chosen = Limits(min_area=0.01, duplicate_iou=0.8, island_pixels=30, island_count=3)
    assert settings.save(pid, chosen) == chosen
    assert CheckSettings(projects).limits(pid) == chosen
    settings.save(pid, Limits())
    assert not (projects.path_of(pid) / SETTINGS_FILE).exists()


def test_a_damaged_file_gives_the_defaults(stores):
    projects, pid = stores
    (projects.path_of(pid) / SETTINGS_FILE).write_text("{not json", encoding="utf-8")
    assert CheckSettings(projects).limits(pid) == Limits()


def test_a_missing_or_wrong_value_takes_its_default():
    assert limits_of({"min_area": 0.2, "island_count": True, "island_pixels": "9"}) == Limits(min_area=0.2)
    assert limits_of({"island_pixels": 12.0}).island_pixels == 12
    assert limits_of([1, 2]) == Limits()
    out_of_range = {"min_area": 5, "duplicate_iou": -0.1, "island_pixels": 0, "island_count": float("nan")}
    assert limits_of(out_of_range) == Limits()
    assert json.loads(json.dumps(limits_of({}).__dict__))["duplicate_iou"] == 0.9
