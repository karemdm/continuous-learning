import errno

import pytest

from continuous_learning.core.errors_projects import DiskFull
from continuous_learning.labeling.shapes import mask_files
from continuous_learning.labeling.shapes.mask_files import (
    prune,
    relative_path,
    remove_image,
    resolve,
    write_mask,
)

IMAGE = "a1b2c3d4e5f60718"


def test_relative_path_and_resolve(tmp_path):
    stored = relative_path(IMAGE, "o1-abc.png")
    assert stored == f"masks/{IMAGE}/o1-abc.png"
    assert resolve(tmp_path, IMAGE, stored) == tmp_path / "masks" / IMAGE / "o1-abc.png"
    for bad in (
        f"masks/{IMAGE}/../x.png",
        "masks/other/o1.png",
        f"masks/{IMAGE}/o1.jpg",
        f"masks/{IMAGE}/.hidden.png",
        "o1.png",
        f"masks/{IMAGE}/a\\b.png",
    ):
        assert resolve(tmp_path, IMAGE, bad) is None, bad


def test_write_mask_is_atomic_and_keeps_an_existing_file(tmp_path):
    write_mask(tmp_path, IMAGE, "o1-a.png", b"first")
    path = tmp_path / "masks" / IMAGE / "o1-a.png"
    assert path.read_bytes() == b"first"
    mtime = path.stat().st_mtime_ns
    write_mask(tmp_path, IMAGE, "o1-a.png", b"first")  # the same bytes: nothing written
    assert path.stat().st_mtime_ns == mtime
    assert [item.name for item in path.parent.iterdir()] == ["o1-a.png"]


def test_write_mask_replaces_an_empty_or_different_file_of_the_same_name(tmp_path):
    path = tmp_path / "masks" / IMAGE / "o1-a.png"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    write_mask(tmp_path, IMAGE, "o1-a.png", b"pixels")
    assert path.read_bytes() == b"pixels"
    write_mask(tmp_path, IMAGE, "o1-a.png", b"other")
    assert path.read_bytes() == b"other"


def test_write_mask_cleans_up_on_failure(tmp_path, monkeypatch):
    def full(source, target):
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(mask_files, "replace_file", full)
    with pytest.raises(DiskFull):
        write_mask(tmp_path, IMAGE, "o1-a.png", b"x")
    assert list((tmp_path / "masks" / IMAGE).iterdir()) == []

    def broken(source, target):
        raise OSError(errno.EIO, "io")

    monkeypatch.setattr(mask_files, "replace_file", broken)
    with pytest.raises(OSError):
        write_mask(tmp_path, IMAGE, "o1-a.png", b"x")

    def stop(source, target):
        raise KeyboardInterrupt

    monkeypatch.setattr(mask_files, "replace_file", stop)
    with pytest.raises(KeyboardInterrupt):
        write_mask(tmp_path, IMAGE, "o1-a.png", b"x")
    assert list((tmp_path / "masks" / IMAGE).iterdir()) == []


def test_prune_removes_orphans_and_the_empty_folder(tmp_path):
    for name in ("o1-a.png", "o1-b.png", "o2-c.png"):
        write_mask(tmp_path, IMAGE, name, b"x")
    (tmp_path / "masks" / IMAGE / "sub").mkdir()
    assert prune(tmp_path, IMAGE, {relative_path(IMAGE, "o1-b.png")}) == 2
    assert sorted(item.name for item in (tmp_path / "masks" / IMAGE).iterdir()) == ["o1-b.png", "sub"]
    (tmp_path / "masks" / IMAGE / "sub").rmdir()
    assert prune(tmp_path, IMAGE, set()) == 1
    assert not (tmp_path / "masks" / IMAGE).exists()
    assert prune(tmp_path, IMAGE, set()) == 0


def test_prune_leaves_a_file_it_cannot_remove(tmp_path, monkeypatch):
    write_mask(tmp_path, IMAGE, "o1-a.png", b"x")

    def locked(self, missing_ok=False):
        raise PermissionError("in use")

    monkeypatch.setattr(type(tmp_path), "unlink", locked)
    assert prune(tmp_path, IMAGE, set()) == 0
    assert (tmp_path / "masks" / IMAGE / "o1-a.png").exists()


def test_remove_image(tmp_path):
    write_mask(tmp_path, IMAGE, "o1-a.png", b"x")
    remove_image(tmp_path, IMAGE)
    assert not (tmp_path / "masks" / IMAGE).exists()
    remove_image(tmp_path, IMAGE)  # nothing there: no error
