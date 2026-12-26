"""The trash of deleted projects: list, restore, delete for good."""

import shutil
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from continuous_learning.core.errors_projects import (
    CacheBusy,
    NameTaken,
    ProjectInList,
    TrashCopyNotFound,
    WriteFailed,
)
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.ml.core import project_trash, purge
from continuous_learning.projects.projects import Projects

IDLE = SimpleNamespace(list=lambda *_: [], hold=nullcontext)
RUNNING = SimpleNamespace(
    list=lambda *_: [SimpleNamespace(kind="ml_embed", state="running")], hold=nullcontext
)


@pytest.fixture
def images(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        yield Images(Projects(workspace))


def test_the_list_names_each_copy_the_last_deleted_first(images):
    root = images.projects.workspace.root
    first = images.projects.create("First").id
    second = images.projects.create("Second").id
    images.projects.delete(first)
    images.projects.delete(second)
    (root / "trash" / "notes.txt").write_text("not a copy")
    (root / "trash" / "loose").mkdir()
    listed = project_trash.list_trash(root)
    assert [(item.project_id, item.name) for item in listed] == [(second, "Second"), (first, "First")]
    assert listed[0].deleted_at.endswith("Z") and listed[0].to_json()["id"] == listed[0].id


def test_a_damaged_copy_is_listed_by_its_project_id(images):
    root = images.projects.workspace.root
    project = images.projects.create("Broken").id
    (images.projects.path_of(project) / "project.json").write_text("{not json")
    images.projects.delete(project)
    assert project_trash.list_trash(root)[0].name == project


def test_restore_puts_the_project_back_under_its_own_id(images):
    root = images.projects.workspace.root
    project = images.projects.create("Back").id
    images.projects.delete(project)
    copy = project_trash.list_trash(root)[0].id
    assert project_trash.restore(root, images, copy) == {"id": project, "name": "Back"}
    assert images.projects.get(project).name == "Back" and project_trash.list_trash(root) == []
    with pytest.raises(TrashCopyNotFound):
        project_trash.restore(root, images, copy)


def test_a_project_id_finds_its_copy_unless_the_trash_holds_several(images):
    root = images.projects.workspace.root
    project = images.projects.create("Twin").id
    images.projects.delete(project)
    assert project_trash.find_copy(root, project).project_id == project
    assert project_trash.restore(root, images, project) == {"id": project, "name": "Twin"}
    images.projects.delete(project)
    only = root / "trash" / project_trash.list_trash(root)[0].id
    shutil.copytree(only, root / "trash" / f"{project}-20200101T000000000000")
    assert len(project_trash.list_trash(root)) == 2
    with pytest.raises(TrashCopyNotFound):
        project_trash.find_copy(root, project)


def test_restore_refuses_a_taken_name_or_an_id_in_the_list(images):
    root = images.projects.workspace.root
    project = images.projects.create("Twice").id
    images.projects.delete(project)
    images.projects.create("twice")
    copy = project_trash.list_trash(root)[0].id
    with pytest.raises(NameTaken):
        project_trash.restore(root, images, copy)
    images.projects.path_of(project).mkdir()
    with pytest.raises(ProjectInList):
        project_trash.restore(root, images, copy)
    assert project_trash.list_trash(root)[0].id == copy  # nothing moved


def test_delete_for_good_waits_for_the_queue_then_removes_the_copy(images):
    root = images.projects.workspace.root
    images.projects.delete(images.projects.create("Gone").id)
    copy = project_trash.list_trash(root)[0].id
    with pytest.raises(CacheBusy):
        project_trash.delete_copy(RUNNING, root, images, copy)
    project_trash.delete_copy(IDLE, root, images, copy)
    assert project_trash.list_trash(root) == [] and not (root / "trash" / copy).exists()
    with pytest.raises(TrashCopyNotFound):
        project_trash.delete_copy(IDLE, root, images, "../projects")


def test_a_copy_that_cannot_be_removed_stays_in_the_trash(images, monkeypatch):
    root = images.projects.workspace.root
    images.projects.delete(images.projects.create("Held").id)
    copy = project_trash.list_trash(root)[0].id
    monkeypatch.setattr(purge.shutil, "rmtree", lambda *_, **__: None)  # a file held open keeps the folder
    with pytest.raises(WriteFailed):
        project_trash.delete_copy(IDLE, root, images, copy)
    assert project_trash.list_trash(root)[0].id == copy
