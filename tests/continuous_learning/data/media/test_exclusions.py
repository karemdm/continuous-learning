import json

import pytest

from continuous_learning.core.errors_projects import DamagedFile, UnsupportedFormatVersion
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.exclusions import (
    EXCLUSIONS_FILE,
    Exclusions,
    excluded_in,
    exclusion_fingerprint,
)
from continuous_learning.projects.projects import Projects

UNREADABLE = pytest.mark.parametrize(
    ("content", "error"),
    [("{not json", DamagedFile), (json.dumps({"format_version": 99}), UnsupportedFormatVersion)],
)


@pytest.fixture
def world(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project = projects.create("P").id
        yield projects, Exclusions(projects), project


def test_a_project_without_exclusions_hides_nothing(world):
    _, exclusions, project = world
    assert exclusions.excluded_ids(project) == frozenset()


def test_exclude_records_the_reason_and_role_and_keeps_the_first_entry(world):
    projects, exclusions, project = world
    assert exclusions.exclude(project, ["a", "b", "a"], "duplicate", roles={"a": "measure"}) == ["a", "b"]
    assert exclusions.exclude(project, ["a", "c"], "blurry") == ["c"]
    entry = exclusions.entries(project)["a"]
    assert (entry.reason, entry.by, entry.role_before) == ("duplicate", "human", "measure")
    assert exclusions.excluded_ids(project) == {"a", "b", "c"}
    saved = json.loads((projects.path_of(project) / EXCLUSIONS_FILE).read_text(encoding="utf-8"))
    assert set(saved["images"]) == {"a", "b", "c"} and saved["format_version"] == 1


def test_restore_and_discard_forget_entries_and_an_empty_file_is_removed(world):
    projects, exclusions, project = world
    exclusions.exclude(project, ["a", "b"])
    assert exclusions.restore(project, ["a", "z"]) == ["a"]
    exclusions.discard(project, ["b"])
    assert exclusions.excluded_ids(project) == frozenset()
    assert not (projects.path_of(project) / EXCLUSIONS_FILE).exists()


@UNREADABLE
def test_an_unreadable_file_hides_nothing_and_is_never_replaced(world, content, error):
    projects, exclusions, project = world
    path = projects.path_of(project) / EXCLUSIONS_FILE
    path.write_text(content, encoding="utf-8")
    assert exclusions.excluded_ids(project) == frozenset()
    with pytest.raises(error):
        exclusions.exclude(project, ["a"], "duplicate")
    assert path.read_text(encoding="utf-8") == content


def test_the_fingerprint_of_no_exclusion_is_empty_and_of_a_set_ignores_the_order(world):
    projects, exclusions, project = world
    assert exclusion_fingerprint([]) == "" and excluded_in(projects.path_of(project)) == frozenset()
    exclusions.exclude(project, ["b", "a"])
    assert excluded_in(projects.path_of(project)) == {"a", "b"}
    assert exclusion_fingerprint(["b", "a"]) == exclusion_fingerprint(["a", "b", "a"]) != ""
    assert exclusion_fingerprint(["a"]) != exclusion_fingerprint(["a", "b"])
