"""Tests of media.image_collect."""

import errno
import hashlib
import os

import pytest

from continuous_learning.core.errors_data import FolderNotAbsolute, FolderNotFound, FolderNotReadable
from continuous_learning.data.media import image_collect
from continuous_learning.data.media.image_collect import (
    batch_size,
    check_folder,
    clean_upload_name,
    collect,
    common_folder,
    hash_file,
    inner_path,
    upload_folder,
)
from continuous_learning.projects.image_records import BATCH, Candidate


def test_collect_is_sorted_and_counts_other_files(src, make_image):
    make_image(src / "b.png", seed=1)
    make_image(src / "a.png", seed=2)
    make_image(src / "sub" / "c.png", seed=3)
    (src / "x.txt").write_text("x", encoding="utf-8")
    found = collect([src])
    assert [c.name for c in found.candidates] == ["a.png", "b.png", "c.png"]
    assert found.ignored == 1 and found.ignored_names == ("x.txt",)


def test_collect_stops_at_the_next_folder_when_asked_and_tells_the_images_found(src, make_image, monkeypatch):
    for number in range(3):
        make_image(src / f"d{number}" / "a.png", seed=number)
    monkeypatch.setattr(image_collect, "LISTING_EVERY", 0)
    told: list[int] = []
    assert len(collect([src], listed=told.append).candidates) == 3 and told[-1] == 3
    checks = iter([False, False, True])
    stopped = collect([src], lambda: next(checks))
    assert stopped.cancelled and len(stopped.candidates) == 1  # the top folder, then d0, then stop


def test_collect_leaves_out_a_data_folder_of_the_app_and_names_it(src, make_image):
    make_image(src / "a.png", seed=1)
    make_image(src / "home" / "projects" / "p0001" / "store" / "b.png", seed=2)
    (src / "home" / "workspace.json").write_text("{}", encoding="utf-8")
    found = collect([src])
    assert [c.name for c in found.candidates] == ["a.png"] and found.data_folders == ("home",)


def test_collect_of_a_single_file_uses_its_folder_as_group(src, make_image):
    path = make_image(src / "a.png")
    assert collect([path]).candidates == [Candidate(path, "a.png", str(src))]


def test_hash_is_the_start_of_the_sha256(tmp_path):
    path = tmp_path / "big.bin"
    path.write_bytes(bytes(range(256)) * 20)
    assert hash_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def test_check_folder(tmp_path, src, monkeypatch):
    assert check_folder(str(src)) == src.resolve()
    with pytest.raises(FolderNotFound):
        check_folder(str(tmp_path / "nowhere"))
    with pytest.raises(FolderNotFound):
        check_folder(str(src / "file.txt"))
    (src / "file.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FolderNotFound):
        check_folder(str(src / "file.txt"))

    def deny(path):
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(os, "scandir", deny)
    with pytest.raises(FolderNotReadable):
        check_folder(str(src))


def test_clean_upload_name_and_batch_size():
    assert clean_upload_name("a/b\\c d.png") == "c d.png"
    assert clean_upload_name("   ") == "image"
    assert clean_upload_name("x.jpg\x00\u202e.png") == "x.jpg.png"
    assert clean_upload_name("\u200b") == "image"
    assert len(clean_upload_name("x" * 400 + ".png")) == 255
    assert batch_size(10) == BATCH
    assert batch_size(10_000) == 500


@pytest.mark.parametrize(
    ("path", "folder"),
    [
        ("a.jpg", ""),
        ("set/masks/a.png", "set/masks"),
        ("set\\masks\\a.png", "set/masks"),
        ("../../x//./a.png", "x"),
        ("/abs/a.png", "abs"),
        ("", ""),
    ],
)
def test_upload_folder_keeps_only_safe_folder_parts(path, folder):
    assert upload_folder(path) == folder


def test_a_relative_import_folder_is_refused():
    with pytest.raises(FolderNotAbsolute):
        image_collect.check_folder(".")


def test_a_file_is_named_by_its_path_inside_the_folder_that_holds_the_import(tmp_path):
    files = [
        Candidate(tmp_path / "a" / "x.jpg", "x.jpg", ""),
        Candidate(tmp_path / "b" / "c" / "x.jpg", "x.jpg", ""),
    ]
    upload = Candidate(tmp_path / "spool" / "1.jpg", "1.jpg", "upload-1", "day/1.jpg")
    root = common_folder(
        [*files, upload]
    )  # an upload names its files itself: its spool is not a folder of the import
    assert root == str(tmp_path)
    assert [inner_path(item, root) for item in (*files, upload)] == ["a/x.jpg", "b/c/x.jpg", "day/1.jpg"]
    assert common_folder([upload]) == ""
    assert inner_path(files[0], "") == "x.jpg"
    assert inner_path(files[0], str(tmp_path / "b")) == "x.jpg"  # not inside: the name alone
