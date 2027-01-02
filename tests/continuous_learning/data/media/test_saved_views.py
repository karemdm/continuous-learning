import json

import pytest

from continuous_learning.core.errors_data import ViewNameEmpty, ViewNameTaken, ViewNameTooLong, ViewNotFound
from continuous_learning.core.errors_projects import (
    DamagedFile,
    HiddenCharacter,
    ProjectNotFound,
    UnsupportedFormatVersion,
)
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.saved_views import (
    NAME_MAX,
    VIEWS_FILE,
    View,
    add_view,
    list_views,
    remove_view,
    rename_tag_in_views,
    rename_view,
    view_name,
)
from continuous_learning.projects.projects import Projects

NIGHT = {"kind": "review", "tags": ["night"]}

UNREADABLE = pytest.mark.parametrize(
    ("content", "error"),
    [("{not json", DamagedFile), (json.dumps({"format_version": 99}), UnsupportedFormatVersion)],
)


@pytest.fixture
def world(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        yield projects, projects.create("P").id


def test_a_view_name_is_cleaned_and_checked():
    assert view_name("  night   review ") == "night review"
    assert view_name("x" * NAME_MAX) == "x" * NAME_MAX
    with pytest.raises(ViewNameEmpty):
        view_name("  ")
    with pytest.raises(ViewNameTooLong) as long:
        view_name("x" * (NAME_MAX + 1))
    assert long.value.params == {"length": NAME_MAX + 1, "max": NAME_MAX}
    assert view_name("cafe\u0301") == "caf\u00e9"
    for name in ["a\u202eb", "a\u200bb", "a\u0000b"]:
        with pytest.raises(HiddenCharacter):
            view_name(name)


def test_views_are_saved_renamed_and_deleted_in_order(world):
    projects, project = world
    assert list_views(projects, project) == []
    first = add_view(projects, project, " Night ", NIGHT)
    second = add_view(projects, project, "Roses", {"kind": "class", "class_ids": ["c001"]})
    assert [first.id, second.id] == ["v001", "v002"]
    assert rename_view(projects, project, "v001", "NIGHT shift") == View("v001", "NIGHT shift", NIGHT)
    assert remove_view(projects, project, "v002").name == "Roses"
    assert add_view(projects, project, "Roses", {}).id == "v003"  # an id is never given twice
    assert [view.name for view in list_views(projects, project)] == ["NIGHT shift", "Roses"]


def test_a_view_gets_new_filters_and_keeps_its_name(world):
    projects, project = world
    add_view(projects, project, "Night", {"class_ids": ["c001", "c002"]})
    kept = rename_view(projects, project, "v001", None, {"class_ids": ["c001"]})
    assert kept == View("v001", "Night", {"class_ids": ["c001"]})
    assert list_views(projects, project) == [kept]


def test_a_renamed_tag_follows_in_the_views_that_use_it(world):
    projects, project = world
    add_view(projects, project, "Night", {"tags": ["Night", "dim"]})
    add_view(projects, project, "Both", {"tags": ["night", "Dark"]})
    add_view(projects, project, "Other", {"tags": ["day"]})
    assert rename_tag_in_views(projects, project, "NIGHT", "dark") == 2
    assert [view.filter["tags"] for view in list_views(projects, project)] == [
        ["dark", "dim"],
        ["dark"],
        ["day"],
    ]
    assert rename_tag_in_views(projects, project, "gone", "x") == 0


def test_a_name_taken_or_a_missing_view_is_refused(world):
    projects, project = world
    add_view(projects, project, "Night", NIGHT)
    add_view(projects, project, "Day", {})
    with pytest.raises(ViewNameTaken):
        add_view(projects, project, "night", {})
    with pytest.raises(ViewNameTaken):
        rename_view(projects, project, "v002", "NIGHT")
    assert rename_view(projects, project, "v001", "night").name == "night"  # its own name, another case
    with pytest.raises(ViewNotFound):
        rename_view(projects, project, "v009", "x")
    with pytest.raises(ViewNotFound):
        remove_view(projects, project, "v009")
    with pytest.raises(ProjectNotFound):
        list_views(projects, "p9999")


def test_a_damaged_file_gives_no_views(world):
    projects, project = world
    (projects.path_of(project) / VIEWS_FILE).write_text(json.dumps({"format_version": 1, "views": 3}))
    assert list_views(projects, project) == []
    assert add_view(projects, project, "Night", NIGHT).id == "v001"


@UNREADABLE
def test_an_unreadable_file_gives_no_views_and_is_never_replaced(world, content, error):
    projects, project = world
    path = projects.path_of(project) / VIEWS_FILE
    path.write_text(content, encoding="utf-8")
    assert list_views(projects, project) == []
    with pytest.raises(error):
        add_view(projects, project, "Night", NIGHT)
    assert path.read_text(encoding="utf-8") == content
