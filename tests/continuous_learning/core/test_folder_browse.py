import os

import pytest

from continuous_learning.core import folder_browse
from continuous_learning.core.errors_data import FolderNotFound, FolderNotReadable, PathUnreachable
from continuous_learning.core.folder_browse import FILE_KINDS, MAX_ENTRIES, browse
from continuous_learning.data.importing.video_ingest import VIDEO_EXTENSIONS
from continuous_learning.projects.image_records import EXTENSIONS


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "Beta").mkdir()
    (tmp_path / "alpha").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "labels.CSV").write_text("a,b\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    (tmp_path / "boxes.json").write_text("{}", encoding="utf-8")
    return tmp_path


def names(listing):
    return [(item.name, item.kind) for item in listing.entries]


def test_only_subfolders_are_listed_by_default_sorted_without_case_and_hidden_ones_left_out(tree):
    listing = browse(str(tree), home=tree)
    assert names(listing) == [("alpha", "folder"), ("Beta", "folder")]
    assert listing.path == os.path.normpath(str(tree)) and listing.parent == str(tree.parent)


def test_files_of_the_wanted_kind_follow_the_folders(tree):
    listed = names(browse(str(tree), "csv", home=tree))
    assert listed == [("alpha", "folder"), ("Beta", "folder"), ("labels.CSV", "file")]
    assert names(browse(str(tree), "json", home=tree))[-1] == ("boxes.json", "file")


def test_no_path_starts_at_the_home_folder(tree):
    listing = browse(None, home=tree)
    assert listing.path == os.path.normpath(str(tree)) and listing.home == str(tree)


def test_a_relative_path_a_missing_folder_and_a_file_are_not_found(tree):
    for bad in ("relative/dir", str(tree / "missing"), str(tree / "notes.txt")):
        with pytest.raises(FolderNotFound):
            browse(bad, home=tree)


def test_a_share_that_does_not_answer_is_told_before_the_folder_is_read(tree, monkeypatch):
    asked = []

    def silent(path, typed):
        asked.append(typed)
        raise PathUnreachable(typed)

    monkeypatch.setattr(folder_browse, "require_reachable", silent)
    monkeypatch.setattr(folder_browse.os.path, "isabs", lambda path: True)  # a UNC path on any system
    monkeypatch.setattr(folder_browse.os.path, "isdir", lambda path: pytest.fail("the folder was read"))
    with pytest.raises(PathUnreachable):
        browse(r"\\10.255.255.8\share", home=tree)
    assert asked == [r"\\10.255.255.8\share"]


def test_dots_in_a_path_are_resolved_not_listed_relative_to_something_else(tree):
    assert browse(str(tree / "alpha" / ".."), home=tree).path == os.path.normpath(str(tree))


def test_an_unreadable_folder_is_a_clear_error(tree, monkeypatch):
    def refuse(path):
        raise PermissionError(path)

    monkeypatch.setattr(folder_browse.os, "scandir", refuse)
    with pytest.raises(FolderNotReadable):
        browse(str(tree), home=tree)


def test_the_root_has_no_parent(tree):
    assert browse(tree.anchor, home=tree).parent is None


def test_a_system_folder_is_left_out(tree, monkeypatch):
    monkeypatch.setattr(folder_browse, "system_roots", lambda: [tree / "alpha"])
    assert names(browse(str(tree), home=tree)) == [("Beta", "folder")]


def test_a_folder_with_too_many_entries_is_cut_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(folder_browse, "MAX_ENTRIES", 2)
    for name in "abc":
        (tmp_path / name).mkdir()
    listing = browse(str(tmp_path), home=tmp_path)
    assert len(listing.entries) == 2 and listing.truncated
    assert MAX_ENTRIES == 2000


def test_drives_are_listed_when_asked_on_a_system_that_has_them(tree, monkeypatch):
    monkeypatch.setattr(folder_browse, "list_drives", lambda: ["C:\\", "D:\\"])
    listing = browse(None, drives=True, home=tree)
    assert listing.path == "" and listing.parent is None
    assert names(listing) == [("C:\\", "folder"), ("D:\\", "folder")]
    assert browse(str(tree), home=tree).drives == ["C:\\", "D:\\"]


def test_without_drives_the_request_for_them_lists_the_home_folder(tree, monkeypatch):
    monkeypatch.setattr(folder_browse, "list_drives", lambda: [])
    assert browse(None, drives=True, home=tree).path == os.path.normpath(str(tree))


def test_list_drives_is_empty_off_windows(monkeypatch):
    monkeypatch.setattr(folder_browse.os, "name", "posix")
    assert folder_browse.list_drives() == []


def test_a_listing_says_whether_the_folder_has_anything_in_it(tmp_path):
    (tmp_path / "empty").mkdir()
    (tmp_path / "files").mkdir()
    (tmp_path / "files" / ".hidden").write_text("x", encoding="utf-8")
    assert browse(str(tmp_path / "empty"), home=tmp_path).empty is True
    assert browse(str(tmp_path / "files"), home=tmp_path).empty is False


def test_folders_and_files_carry_the_time_they_changed(tree):
    listing = browse(str(tree), "csv", home=tree)
    assert all(entry.modified.endswith("+00:00") for entry in listing.entries)


def test_images_are_the_ones_an_import_reads_and_all_lists_every_file(tree):
    (tree / "photo.JPG").write_bytes(b"x")
    assert names(browse(str(tree), "images", home=tree))[-1] == ("photo.JPG", "file")
    assert FILE_KINDS["images"] == EXTENSIONS
    assert FILE_KINDS["videos"] == VIDEO_EXTENSIONS
    listed = [name for name, kind in names(browse(str(tree), "all", home=tree)) if kind == "file"]
    assert listed == ["boxes.json", "labels.CSV", "notes.txt", "photo.JPG"]
