import json

import pytest

from continuous_learning.core.errors_data import NoteEmpty, NoteNotFound, NoteTooLong
from continuous_learning.core.errors_projects import DamagedFile, HiddenCharacter, UnsupportedFormatVersion
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.image_notes import NOTES_FILE, TEXT_MAX, ImageNotes, note_text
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
        yield projects, ImageNotes(projects), project


def test_a_note_is_one_clean_line_with_a_limit():
    assert note_text("  box\n  too  wide ") == "box too wide"
    assert note_text("x" * TEXT_MAX) == "x" * TEXT_MAX
    with pytest.raises(NoteEmpty):
        note_text("  \n ")
    with pytest.raises(NoteTooLong) as long:
        note_text("x" * (TEXT_MAX + 1))
    assert long.value.params == {"length": TEXT_MAX + 1, "max": TEXT_MAX}


def test_a_note_refuses_hidden_characters():
    for text in ("x\x00y", "a\u202eb", "\u200b\u200b"):
        with pytest.raises(HiddenCharacter):
            note_text(text)


def test_notes_are_listed_by_type_image_and_state(world):
    _, notes, project = world
    first = notes.add(project, "a", "detection", "unsure", shape="b1")
    second = notes.add(project, "b", "detection", "blurry")
    notes.add(project, "a", "segmentation", "edge")
    assert (first.id, second.id, first.shape, first.author, first.resolved) == (1, 2, "b1", "you", None)
    assert [note.id for note in notes.notes(project, "detection")] == [1, 2]
    assert [note.id for note in notes.notes(project, "detection", {"b"})] == [2]
    notes.resolve(project, 1)
    assert [note.id for note in notes.notes(project, "detection", state="open")] == [2]
    assert [note.id for note in notes.notes(project, "detection", state="resolved")] == [1]
    assert notes.open_images(project, "detection") == {"b": 1}
    assert notes.open_images(project, "segmentation") == {"a": 1}
    with pytest.raises(ValueError):
        notes.notes(project, "detection", state="closed")


def test_resolve_keeps_its_time_and_can_open_again(world):
    _, notes, project = world
    notes.add(project, "a", "detection", "unsure")
    resolved = notes.resolve(project, 1)
    assert resolved.resolved is not None
    assert notes.resolve(project, 1).resolved == resolved.resolved
    assert notes.resolve(project, 1, resolved=False).resolved is None
    with pytest.raises(NoteNotFound):
        notes.resolve(project, 9)
    with pytest.raises(NoteNotFound):
        notes.resolve(project, 1, annotation_type="segmentation")


def test_ids_are_never_reused_and_discard_drops_the_notes_of_deleted_images(world):
    projects, notes, project = world
    notes.add(project, "a", "detection", "one")
    notes.add(project, "b", "detection", "two")
    notes.discard(project, ["a", "b"])
    assert notes.notes(project, "detection") == []
    assert notes.add(project, "c", "detection", "three").id == 3
    stored = json.loads((projects.path_of(project) / NOTES_FILE).read_text(encoding="utf-8"))
    assert stored["next_id"] == 4 and [item["image"] for item in stored["notes"]] == ["c"]


@UNREADABLE
def test_an_unreadable_file_reads_as_no_notes_and_is_never_replaced(world, content, error):
    projects, notes, project = world
    path = projects.path_of(project) / NOTES_FILE
    path.write_text(content, encoding="utf-8")
    assert notes.notes(project, "detection") == []
    with pytest.raises(error):
        notes.add(project, "a", "detection", "again")
    assert path.read_text(encoding="utf-8") == content
