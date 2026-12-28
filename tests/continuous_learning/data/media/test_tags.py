import json

import pytest

from continuous_learning.core.errors_data import TagNameEmpty, TagNameSeparator, TagNameTooLong, TagNotFound
from continuous_learning.core.errors_projects import DamagedFile, HiddenCharacter, UnsupportedFormatVersion
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.tags import NAME_MAX, TAGS_FILE, Tags, tag_key, tag_name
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
        yield projects, Tags(projects), project


def test_a_tag_is_cleaned_and_checked():
    assert tag_name("  bad   lighting ") == "bad lighting"
    assert tag_key("Bad Lighting") == tag_key("bad lighting")
    assert tag_name("x" * NAME_MAX) == "x" * NAME_MAX
    with pytest.raises(TagNameEmpty):
        tag_name("   ")
    with pytest.raises(TagNameTooLong) as long:
        tag_name("x" * (NAME_MAX + 1))
    assert long.value.params == {"length": NAME_MAX + 1, "max": NAME_MAX}


def test_a_tag_with_the_csv_separator_is_refused():
    with pytest.raises(TagNameSeparator) as error:
        tag_name("a;b")
    assert error.value.code == "tag_name_separator" and error.value.params == {"character": ";"}


@pytest.mark.parametrize("tag", ["a\u202eb", "a\u200bb", "a\u0000b"])
def test_a_new_tag_with_an_invisible_or_control_character_is_refused(world, tag):
    _, tags, project = world
    with pytest.raises(HiddenCharacter):
        tags.add(project, ["a"], tag)
    tags.add(project, ["a"], "night")
    with pytest.raises(HiddenCharacter):
        tags.rename(project, "night", tag)
    assert tags.counts(project) == [("night", 1)]


def test_a_tag_written_with_a_combining_accent_is_the_same_tag(world):
    _, tags, project = world
    tags.add(project, ["a"], "caf\u00e9")
    assert tags.add(project, ["b"], "cafe\u0301") == ["b"]
    assert tags.counts(project) == [("caf\u00e9", 2)]
    assert tags.matching(project, ["CAFE\u0301"]) == {"a", "b"}


def test_a_project_without_tags_lists_none(world):
    _, tags, project = world
    assert tags.counts(project) == [] and tags.of_images(project) == {}


def test_add_keeps_the_first_case_and_counts_each_image_once(world):
    projects, tags, project = world
    assert tags.add(project, ["a", "b", "a"], "Night") == ["a", "b"]
    assert tags.add(project, ["b", "c"], " night ") == ["c"]
    tags.add(project, ["a"], "blurry")
    assert tags.counts(project) == [("blurry", 1), ("Night", 3)]
    assert tags.of_images(project)["a"] == ["blurry", "Night"]
    saved = json.loads((projects.path_of(project) / TAGS_FILE).read_text(encoding="utf-8"))
    assert saved["format_version"] == 1 and saved["names"] == {"blurry": "blurry", "night": "Night"}


def test_remove_and_discard_forget_tags_and_an_empty_file_is_removed(world):
    projects, tags, project = world
    tags.add(project, ["a", "b"], "Night")
    assert tags.remove(project, ["a", "z"], "NIGHT") == ["a"]
    assert tags.counts(project) == [("Night", 1)]
    tags.discard(project, ["b"])
    assert tags.counts(project) == []
    assert not (projects.path_of(project) / TAGS_FILE).exists()


def test_rename_changes_the_case_or_joins_another_tag(world):
    _, tags, project = world
    tags.add(project, ["a", "b"], "night")
    assert tags.rename(project, "NIGHT", "Night") == ("Night", 2)
    tags.add(project, ["b", "c"], "Dark")
    assert tags.rename(project, "night", "dark") == ("Dark", 2)
    assert tags.counts(project) == [("Dark", 3)]
    assert tags.of_images(project)["b"] == ["Dark"]
    with pytest.raises(TagNotFound):
        tags.rename(project, "night", "x")


@UNREADABLE
def test_an_unreadable_file_lists_no_tag_and_is_never_replaced(world, content, error):
    projects, tags, project = world
    path = projects.path_of(project) / TAGS_FILE
    path.write_text(content, encoding="utf-8")
    assert tags.counts(project) == []
    with pytest.raises(error):
        tags.add(project, ["a"], "night")
    assert path.read_text(encoding="utf-8") == content


def test_matching_finds_the_images_with_any_or_all_of_the_tags(world):
    _, tags, project = world
    tags.add(project, ["a", "b"], "Night")
    tags.add(project, ["b", "c"], "blurry")
    assert tags.matching(project, ["  NIGHT "]) == {"a", "b"}
    assert tags.matching(project, ["night", "Blurry"]) == {"a", "b", "c"}
    assert tags.matching(project, ["night", "blurry"], every=True) == {"b"}
    assert tags.matching(project, ["nope"]) == set()
