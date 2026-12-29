import json

import pytest

from continuous_learning.core.errors_data import FlagNoteTooLong
from continuous_learning.core.errors_projects import DamagedFile, HiddenCharacter, UnsupportedFormatVersion
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_marks import (
    MARKS_FILE,
    NOTE_MAX,
    Check,
    ImageMarks,
    current_checks,
    flag_note,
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
        yield projects, ImageMarks(projects), project


def test_a_note_is_one_clean_line_and_has_a_limit():
    assert flag_note("  wrong\n  class ") == "wrong class"
    assert flag_note("   ") == ""
    assert flag_note("x" * NOTE_MAX) == "x" * NOTE_MAX
    with pytest.raises(FlagNoteTooLong) as long:
        flag_note("x" * (NOTE_MAX + 1))
    assert long.value.code == "flag_note_too_long"
    assert long.value.params == {"length": NOTE_MAX + 1, "max": NOTE_MAX}
    with pytest.raises(HiddenCharacter):
        flag_note("a\u202eb")


def test_only_checks_at_the_current_rev_count():
    found = {"a": Check(2, "t1"), "b": Check(1, "t2"), "c": Check(1, "t3")}
    assert current_checks(found, {"a": 2, "b": 3}) == {"a": Check(2, "t1")}


def test_a_flag_has_a_note_and_keeps_its_time_when_the_note_changes(world):
    _, marks, project = world
    assert marks.flags(project) == {}
    assert marks.flag(project, ["a", "b", "a"], " fix later ") == ["a", "b"]
    first = marks.flags(project)["a"]
    assert first.note == "fix later" and first.at
    assert marks.flag(project, ["a"], "fix later") == []
    assert marks.flag(project, ["a"], "") == ["a"]
    assert marks.flags(project)["a"].note == "" and marks.flags(project)["a"].at == first.at


def test_a_flag_comes_off(world):
    projects, marks, project = world
    marks.flag(project, ["a", "b"])
    assert marks.unflag(project, ["b", "z"]) == ["b"]
    assert list(marks.flags(project)) == ["a"]
    marks.unflag(project, ["a"])
    assert not (projects.path_of(project) / MARKS_FILE).exists()


def test_a_check_holds_until_the_label_changes_and_is_then_dropped(world):
    projects, marks, project = world
    revisions = {"a": 1, "b": 4}
    assert marks.check(project, "classification", ["a", "b", "z"], revisions) == ["a", "b"]
    assert set(marks.checked(project, "classification", revisions)) == {"a", "b"}
    assert marks.checked(project, "detection", revisions) == {}
    changed = {"a": 2, "b": 4}
    assert list(marks.checked(project, "classification", changed)) == ["b"]
    assert marks.check(project, "classification", ["b"], changed) == []
    data = json.loads((projects.path_of(project) / MARKS_FILE).read_text(encoding="utf-8"))
    assert list(data["checked"]["classification"]) == ["b"]
    assert marks.check(project, "classification", ["a"], changed) == ["a"]


def test_a_check_comes_off(world):
    _, marks, project = world
    marks.check(project, "classification", ["a", "b"], {"a": 1, "b": 1})
    assert marks.uncheck(project, "classification", ["a", "z"]) == ["a"]
    assert list(marks.checked(project, "classification", {"a": 1, "b": 1})) == ["b"]


def test_images_deleted_for_good_lose_their_marks(world):
    _, marks, project = world
    marks.flag(project, ["a", "b"])
    marks.check(project, "classification", ["a", "b"], {"a": 1, "b": 1})
    marks.discard(project, ["a"])
    assert list(marks.flags(project)) == ["b"]
    assert list(marks.checked(project, "classification", {"a": 1, "b": 1})) == ["b"]


@UNREADABLE
def test_an_unreadable_file_reads_as_no_marks_and_is_never_replaced(world, content, error):
    projects, marks, project = world
    path = projects.path_of(project) / MARKS_FILE
    path.write_text(content, encoding="utf-8")
    assert marks.flags(project) == {}
    assert marks.checked(project, "classification", {"a": 1}) == {}
    with pytest.raises(error):
        marks.flag(project, ["a"], "check")
    assert path.read_text(encoding="utf-8") == content
