"""Tests for ``ml/core/file_counts.py``: counts that follow the folder, listed only when it changed."""

import os
from pathlib import Path

import pytest

from continuous_learning.ml.core import file_counts
from continuous_learning.ml.core.file_counts import count_files


@pytest.fixture(autouse=True)
def settled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Treat every change as old enough to be kept, and start with nothing known."""
    monkeypatch.setattr(file_counts, "SETTLE_NS", -1)
    file_counts.KNOWN.clear()


def make(folder: Path, names: list[str]) -> None:
    """Create empty files in a folder."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"x")


def bump(folder: Path) -> None:
    """Move the modification time of a folder forward, as the clock does between two requests."""
    stat = folder.stat()
    os.utime(folder, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))


def test_counts_nested_files(tmp_path: Path) -> None:
    make(tmp_path / "a", ["1", "2"])
    make(tmp_path / "a" / "b", ["3"])
    make(tmp_path, ["4"])
    assert count_files(tmp_path) == 4


def test_missing_folder_counts_zero(tmp_path: Path) -> None:
    assert count_files(tmp_path / "none") == 0


def test_added_and_removed_files_are_seen(tmp_path: Path) -> None:
    make(tmp_path / "a", ["1"])
    assert count_files(tmp_path) == 1
    make(tmp_path / "a", ["2", "3"])
    bump(tmp_path / "a")
    assert count_files(tmp_path) == 3
    (tmp_path / "a" / "1").unlink()
    bump(tmp_path / "a")
    assert count_files(tmp_path) == 2


def test_unchanged_folder_is_not_listed_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make(tmp_path / "a", ["1"])
    count_files(tmp_path)
    calls: list[str] = []
    original = file_counts.list_folder
    monkeypatch.setattr(
        file_counts, "list_folder", lambda folder, mtime: calls.append(folder) or original(folder, mtime)
    )
    assert count_files(tmp_path) == 1
    assert calls == []


def test_recent_change_is_listed_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_counts, "SETTLE_NS", 10**18)
    make(tmp_path, ["1"])
    assert count_files(tmp_path) == 1
    (tmp_path / "2").write_bytes(b"x")
    assert count_files(tmp_path) == 2
    assert file_counts.KNOWN == {}


def test_removed_folder_is_forgotten(tmp_path: Path) -> None:
    make(tmp_path / "a", ["1"])
    assert count_files(tmp_path) == 1
    (tmp_path / "a" / "1").unlink()
    (tmp_path / "a").rmdir()
    assert count_files(tmp_path) == 0
    assert str(tmp_path / "a") not in file_counts.KNOWN
