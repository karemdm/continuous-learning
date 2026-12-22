"""Tests of core.folder_create."""

import errno

import pytest

from continuous_learning.core import folder_create
from continuous_learning.core.errors_data import (
    ExportFolderInsideWorkspace,
    ExportFolderNotWritable,
    FolderExists,
    FolderNameInvalid,
    FolderNotFound,
)
from continuous_learning.core.folder_create import MAX_NAME, clean_folder_name, create_folder


@pytest.fixture
def places(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    exports = tmp_path / "exports"
    exports.mkdir()
    return exports, workspace


def test_a_new_folder_is_made_in_the_folder_browsed_and_its_path_returned(places):
    exports, workspace = places
    made = create_folder(str(exports), "  run 1  ", workspace)
    assert made == str(exports.resolve() / "run 1") and (exports / "run 1").is_dir()


@pytest.mark.parametrize(
    "name",
    [
        "",
        "   ",
        ".",
        "..",
        "../escape",
        "a/b",
        "a\\b",
        "C:",
        "what?",
        "x" * (MAX_NAME + 1),
        "dot.",
        "NUL",
        "com1.txt",
    ],
)
def test_a_name_that_is_not_one_plain_folder_name_is_refused(name):
    with pytest.raises(FolderNameInvalid):
        clean_folder_name(name)


def test_nothing_is_made_outside_the_folder_browsed(places):
    exports, workspace = places
    with pytest.raises(FolderNameInvalid):
        create_folder(str(exports), "../outside", workspace)
    assert not (exports.parent / "outside").exists()


def test_a_relative_missing_or_file_parent_is_not_found(places):
    exports, workspace = places
    (exports / "a.txt").write_text("x", encoding="utf-8")
    for bad in ("relative", str(exports / "missing"), str(exports / "a.txt")):
        with pytest.raises(FolderNotFound):
            create_folder(bad, "new", workspace)


def test_nothing_is_made_in_the_data_folder_of_the_app(places):
    _, workspace = places
    (workspace / "projects").mkdir()
    for parent in (workspace, workspace / "projects"):
        with pytest.raises(ExportFolderInsideWorkspace):
            create_folder(str(parent), "new", workspace)
    with pytest.raises(ExportFolderInsideWorkspace):
        create_folder(str(workspace.parent), workspace.name, workspace)


def test_an_existing_folder_or_file_is_never_replaced(places):
    exports, workspace = places
    (exports / "taken").mkdir()
    (exports / "taken" / "keep.txt").write_text("x", encoding="utf-8")
    (exports / "file").write_text("x", encoding="utf-8")
    for name in ("taken", "file"):
        with pytest.raises(FolderExists):
            create_folder(str(exports), name, workspace)
    assert (exports / "taken" / "keep.txt").read_text(encoding="utf-8") == "x"


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (PermissionError(errno.EACCES, "denied"), ExportFolderNotWritable),
        (OSError(errno.ENOSPC, "full"), ExportFolderNotWritable),
        (OSError(errno.EINVAL, "bad name"), FolderNameInvalid),
    ],
)
def test_a_refusal_of_the_system_is_a_clear_error(places, monkeypatch, raised, expected):
    exports, workspace = places

    def refuse(self, *args, **kwargs):
        raise raised

    monkeypatch.setattr(folder_create.Path, "mkdir", refuse)
    with pytest.raises(expected):
        create_folder(str(exports), "new", workspace)
