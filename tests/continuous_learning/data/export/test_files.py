"""Tests of export.files."""

import tempfile
from pathlib import Path

import pytest
from PIL import Image
from tests.continuous_learning.data.export.test_upright import turned_picture

from continuous_learning.core.errors_data import (
    ExportFolderInsideWorkspace,
    ExportFolderNotEmpty,
    ExportFolderNotWritable,
    ExportParentNotFound,
    FolderNotAbsolute,
    FolderNotFound,
)
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.export.files import Written, _copy_file, check_export_folder
from continuous_learning.data.export.upright import ORIENTATION_TAG


@pytest.fixture
def workspace(tmp_path):
    with Workspace.open(tmp_path / "ws") as opened:
        yield opened


def test_the_export_folder_must_be_new_or_empty_and_outside_the_workspace(tmp_path, workspace):
    new = check_export_folder(str(tmp_path / "out"), workspace.root)
    assert new == (tmp_path / "out").resolve()
    (tmp_path / "empty").mkdir()
    assert check_export_folder(str(tmp_path / "empty"), workspace.root).is_dir()
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ExportFolderNotEmpty):
        check_export_folder(str(tmp_path / "full"), workspace.root)
    with pytest.raises(FolderNotFound):
        check_export_folder(str(tmp_path / "full" / "x.txt"), workspace.root)
    with pytest.raises(ExportParentNotFound) as caught:
        check_export_folder(str(tmp_path / "nope" / "out"), workspace.root)
    assert caught.value.params["path"] == str(tmp_path / "nope" / "out")
    assert caught.value.params["parent"] == str((tmp_path / "nope").resolve())
    with pytest.raises(ExportFolderInsideWorkspace):
        check_export_folder(str(workspace.root / "projects" / "out"), workspace.root)
    with pytest.raises(ExportFolderInsideWorkspace):
        check_export_folder(str(workspace.root), workspace.root)


def test_a_folder_the_program_may_not_create_is_refused_before_the_job(tmp_path, workspace, monkeypatch):
    real = Path.mkdir

    def refuse(self, *args, **kwargs):
        if self.name == "locked":
            raise PermissionError(13, "denied")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", refuse)
    with pytest.raises(ExportFolderNotWritable) as caught:
        check_export_folder(str(tmp_path / "locked"), workspace.root)
    assert caught.value.params["path"] == str(tmp_path / "locked")
    assert not (tmp_path / "locked").exists()


def test_an_empty_folder_that_cannot_be_written_in_is_refused(tmp_path, workspace, monkeypatch):
    (tmp_path / "empty").mkdir()

    def refuse(*args, **kwargs):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(tempfile, "TemporaryFile", refuse)
    with pytest.raises(ExportFolderNotWritable):
        check_export_folder(str(tmp_path / "empty"), workspace.root)


def test_another_failure_while_probing_is_left_to_the_job(tmp_path, workspace, monkeypatch):
    (tmp_path / "empty").mkdir()

    def fail(*args, **kwargs):
        raise OSError(5, "io")

    monkeypatch.setattr(tempfile, "TemporaryFile", fail)
    assert check_export_folder(str(tmp_path / "empty"), workspace.root).is_dir()


def test_a_picture_with_an_exif_turn_is_exported_upright_and_a_mask_as_is(tmp_path):
    picture = turned_picture(tmp_path / "a.jpg", 6)
    written = Written(tmp_path / "out", root_is_new=True)
    written.root.mkdir()
    _copy_file(written, picture, written.root / "images" / "a.jpg", upright=True)
    _copy_file(written, picture, written.root / "masks" / "a.jpg")
    with Image.open(written.root / "images" / "a.jpg") as exported:
        assert exported.size == (100, 200) and exported.getexif().get(ORIENTATION_TAG, 1) == 1
    assert (written.root / "masks" / "a.jpg").read_bytes() == picture.read_bytes()
    assert written.files == [written.root / "images" / "a.jpg", written.root / "masks" / "a.jpg"]


def test_a_relative_export_folder_is_refused(tmp_path):
    with pytest.raises(FolderNotAbsolute):
        check_export_folder("relative-export", tmp_path / "workspace")
