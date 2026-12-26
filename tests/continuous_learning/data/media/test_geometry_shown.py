from types import SimpleNamespace

import pytest

from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media import geometry_shown
from continuous_learning.data.media.geometry_ignores import GeometryIgnores
from continuous_learning.data.media.geometry_shown import shown_issues
from continuous_learning.labeling.checks.issues import Issue, Limits
from continuous_learning.projects.projects import Projects

TYPE = "detection"
FOUND = {
    "a": [Issue("o1", "tiny")],
    "b": [Issue("o1", "tiny"), Issue("o2", "tiny")],
    "c": [Issue("o1", "tiny")],
}
ASKED: list[object] = []
DRAWN = "2026-01-01T10:00:00+00:00"  # before any ignore of a test


class FakeLabels:
    """The labels of the images of ``FOUND``: every object drawn at ``DRAWN`` unless a test redraws it."""

    def __init__(self):
        self.at: dict[tuple[str, str], str] = {}

    def get(self, project_id, image_id, annotation_type):
        objects = [
            {"id": item.object_id, "at": self.at.get((image_id, item.object_id), DRAWN)}
            for item in FOUND[image_id]
        ]
        return SimpleNamespace(objects=objects)


def fake_project_issues(labels, project_id, annotation_type, limits, only):
    """Stand in for the checks: the fixed findings of ``FOUND``, of the images asked for."""
    ASKED.append(only)
    return {image: issues for image, issues in FOUND.items() if only is None or image in only}


@pytest.fixture
def world(tmp_path, monkeypatch):
    ASKED.clear()
    monkeypatch.setattr(geometry_shown, "project_issues", fake_project_issues)
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P").id
        yield FakeLabels(), GeometryIgnores(projects), project


def test_the_issues_shown_leave_out_the_ignored_objects(world):
    labels, ignores, project = world
    ignores.ignore(project, TYPE, "b", "o1")
    ignores.ignore(project, TYPE, "c", "o1")
    shown = shown_issues(labels, ignores, (project, TYPE), Limits())
    assert list(shown) == ["a", "b"]
    assert [(item.issue.object_id, item.ignored) for item in shown["b"]] == [("o2", False)]


def test_the_ignored_issues_are_kept_and_marked_when_asked(world):
    labels, ignores, project = world
    ignores.ignore(project, TYPE, "c", "o1")
    shown = shown_issues(labels, ignores, (project, TYPE), Limits(), include_ignored=True)
    assert list(shown) == ["a", "b", "c"]
    assert [item.ignored for item in shown["c"]] == [True]


def test_only_the_images_asked_for_are_looked_at(world):
    labels, ignores, project = world
    assert list(shown_issues(labels, ignores, (project, TYPE), Limits(), only={"c"})) == ["c"]
    assert ASKED == [{"c"}]


def test_an_object_drawn_or_changed_after_its_ignore_shows_its_issues_again(world):
    labels, ignores, project = world
    ignores.ignore(project, TYPE, "b", "o1")
    ignores.ignore(project, TYPE, "c", "o1")
    labels.at[("c", "o1")] = "2999-01-01T00:00:00+00:00"  # a new o1 after the old one was deleted
    shown = shown_issues(labels, ignores, (project, TYPE), Limits(), include_ignored=True)
    assert [item.ignored for item in shown["b"]] == [True, False]
    assert [item.ignored for item in shown["c"]] == [False]
