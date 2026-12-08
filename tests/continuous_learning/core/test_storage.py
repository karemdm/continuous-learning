import errno
import json
import os
import threading
import time
from pathlib import Path

import pytest

from continuous_learning.core import storage
from continuous_learning.core.errors_projects import (
    DamagedFile,
    DiskFull,
    UnsupportedFormatVersion,
    WriteFailed,
)

RACE_SECONDS = 3
PAD = "x" * 20000  # a card is some kilobytes: the replace takes a moment


def rewrite(target: Path, stop: threading.Event) -> None:
    """Replace the file again and again, as a card is written while the server reads it."""
    number = 0
    while not stop.is_set():
        number += 1
        try:
            storage.write_json(target, {"format_version": 1, "number": number, "pad": PAD})
        except WriteFailed:
            pass  # a reader held the file through every retry: not what this test looks at


def read_again(target: Path, stop: threading.Event, seen: list[str]) -> None:
    """Read the file again and again; every failure is noted."""
    while not stop.is_set():
        time.sleep(0.0005)
        try:
            assert storage.read_json(target, 1)["pad"] == PAD
        except DamagedFile as error:
            seen.append(repr(error.__cause__))


BUSY: list[PermissionError] = []  # the refusals left for ``busy_then_free``
READ_TEXT = Path.read_text


def busy_then_free(self: Path, *args: object, **kwargs: object) -> str:
    """Stand in for ``Path.read_text``: refuse as long as ``BUSY`` has refusals, then read."""
    if BUSY:
        raise BUSY.pop()
    return READ_TEXT(self, *args, **kwargs)  # type: ignore[arg-type]


def leftovers(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.name.endswith(".tmp"))


def test_write_then_read_round_trip(tmp_path):
    target = tmp_path / "deep" / "folder" / "a.json"
    data = {"format_version": 1, "name": "açaí", "items": [1, 2]}
    storage.write_json(target, data)
    assert storage.read_json(target, 1) == data
    assert "açaí" in target.read_text(encoding="utf-8")
    assert leftovers(target.parent) == []


def test_write_replaces_an_existing_file(tmp_path):
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 1, "n": 1})
    storage.write_json(target, {"format_version": 1, "n": 2})
    assert storage.read_json(target, 1)["n"] == 2


@pytest.mark.parametrize("data", [{}, {"format_version": "1"}, {"format_version": True}])
def test_write_requires_an_integer_format_version(tmp_path, data):
    with pytest.raises(ValueError, match="format_version"):
        storage.write_json(tmp_path / "a.json", data)
    assert list(tmp_path.iterdir()) == []


def test_interruption_before_replace_keeps_the_original_and_leaves_no_temp(tmp_path, monkeypatch):
    target = tmp_path / "a.json"
    original = {"format_version": 1, "n": "old"}
    storage.write_json(target, original)

    def interrupted(source, destination):
        assert Path(source).exists()  # the temp file was fully written
        raise KeyboardInterrupt

    monkeypatch.setattr(storage.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        storage.write_json(target, {"format_version": 1, "n": "new"})
    assert json.loads(target.read_text(encoding="utf-8")) == original
    assert leftovers(tmp_path) == []


def test_failure_while_writing_the_temp_file_keeps_the_original(tmp_path, monkeypatch):
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 1, "n": "old"})

    def broken_fsync(descriptor):
        raise OSError(errno.EIO, "disk error")

    monkeypatch.setattr(storage.os, "fsync", broken_fsync)
    with pytest.raises(OSError, match="disk error"):
        storage.write_json(target, {"format_version": 1, "n": "new"})
    assert storage.read_json(target, 1)["n"] == "old"
    assert leftovers(tmp_path) == []


def test_disk_full_becomes_an_app_error(tmp_path, monkeypatch):
    def full(descriptor):
        raise OSError(errno.ENOSPC, "no space")

    monkeypatch.setattr(storage.os, "fsync", full)
    with pytest.raises(DiskFull) as raised:
        storage.write_json(tmp_path / "a.json", {"format_version": 1})
    assert raised.value.code == "disk_full"
    assert leftovers(tmp_path) == []


def test_replace_is_retried_with_a_growing_delay(tmp_path, monkeypatch):
    real_replace = os.replace
    calls: list[int] = []
    sleeps: list[float] = []

    def flaky(source, destination):
        calls.append(1)
        if len(calls) < 4:
            raise PermissionError(13, "in use")
        real_replace(source, destination)

    monkeypatch.setattr(storage.os, "replace", flaky)
    monkeypatch.setattr(storage.time, "sleep", sleeps.append)
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 1})
    assert len(calls) == 4
    assert sleeps == [storage.REPLACE_DELAY, storage.REPLACE_DELAY * 2, storage.REPLACE_DELAY * 4]
    assert storage.read_json(target, 1) == {"format_version": 1}


def test_replace_gives_up_after_the_last_attempt(tmp_path, monkeypatch):
    calls: list[int] = []
    sleeps: list[float] = []

    def locked(source, destination):
        calls.append(1)
        raise PermissionError(13, "in use")

    monkeypatch.setattr(storage.os, "replace", locked)
    monkeypatch.setattr(storage.time, "sleep", sleeps.append)
    with pytest.raises(WriteFailed) as raised:
        storage.write_json(tmp_path / "a.json", {"format_version": 1})
    assert raised.value.code == "write_failed"
    assert len(calls) == storage.REPLACE_ATTEMPTS
    assert len(sleeps) == storage.REPLACE_ATTEMPTS - 1
    assert leftovers(tmp_path) == []


def test_read_missing_file_is_damaged(tmp_path):
    with pytest.raises(DamagedFile) as raised:
        storage.read_json(tmp_path / "nope.json", 1)
    assert raised.value.params == {"path": str(tmp_path / "nope.json")}


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"{not json",
        b'{"format_version": 1',
        bytes([0xFF, 0xFE, 0x00]),
        b"[1, 2]",
        b"{}",
        b'{"format_version": "1"}',
        b'{"format_version": 0}',
        b'{"format_version": true}',
    ],
)
def test_read_damaged_content(tmp_path, content):
    target = tmp_path / "a.json"
    target.write_bytes(content)
    with pytest.raises(DamagedFile) as raised:
        storage.read_json(target, 1)
    assert raised.value.code == "damaged_file"
    assert str(target) in raised.value.params["path"]


def test_read_newer_file_is_unsupported(tmp_path):
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 3})
    with pytest.raises(UnsupportedFormatVersion) as raised:
        storage.read_json(target, 2)
    assert raised.value.params == {"path": str(target), "found": 3, "supported": 2}


def test_migrations_run_in_order_up_to_the_current_version(tmp_path):
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 1, "name": "x"})
    migrations = {
        1: lambda data: {**data, "title": data["name"]},
        2: lambda data: {**data, "tags": []},
    }
    result = storage.read_json(target, 3, migrations)
    assert result == {"format_version": 3, "name": "x", "title": "x", "tags": []}
    assert json.loads(target.read_text(encoding="utf-8"))["format_version"] == 1  # the file is untouched


def test_migration_result_gets_the_new_version_even_if_the_function_forgets(tmp_path):
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 1})
    assert storage.read_json(target, 2, {1: lambda data: {}})["format_version"] == 2


def test_missing_migration_is_unsupported(tmp_path):
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 1})
    with pytest.raises(UnsupportedFormatVersion):
        storage.read_json(target, 3, {2: lambda data: data})
    with pytest.raises(UnsupportedFormatVersion):
        storage.read_json(target, 2)


def test_current_version_needs_no_migration(tmp_path):
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 2, "a": 1})
    assert storage.read_json(target, 2, {1: lambda data: {}}) == {"format_version": 2, "a": 1}


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (("Users", "ana", "OneDrive", "docs"), "OneDrive"),
        (("Users", "ana", "OneDrive - Company Ltd", "x"), "OneDrive"),
        (("Users", "ana", "Dropbox"), "Dropbox"),
        (("Users", "ana", "Google Drive", "x"), "Google Drive"),
        (("Users", "ana", "iCloudDrive"), "iCloud"),
        (("Users", "ana", "Nextcloud", "x"), "Nextcloud"),
        (("Users", "ana", ".continuous-learning"), None),
    ],
)
def test_sync_provider_by_folder_name(tmp_path, parts, expected):
    assert storage.sync_provider(tmp_path.joinpath(*parts), {}) == expected


def test_sync_provider_by_onedrive_variable(tmp_path):
    root = tmp_path / "Cloud"
    env = {"OneDriveCommercial": str(root)}
    assert storage.sync_provider(root / "ws", env) == "OneDrive"
    assert storage.sync_provider(tmp_path / "other", env) is None


def test_sync_provider_reads_os_environ_by_default(tmp_path, monkeypatch):
    for name in storage.ONEDRIVE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OneDrive", str(tmp_path / "Cloud"))
    assert storage.sync_provider(tmp_path / "Cloud" / "ws") == "OneDrive"


def test_a_read_during_a_replace_never_calls_the_file_damaged(tmp_path):
    target = tmp_path / "card.json"
    storage.write_json(target, {"format_version": 1, "number": 0, "pad": PAD})
    stop = threading.Event()
    seen: list[str] = []
    threads = [
        threading.Thread(target=rewrite, args=(target, stop)),
        threading.Thread(target=read_again, args=(target, stop, seen)),
    ]
    for thread in threads:
        thread.start()
    stop.wait(RACE_SECONDS)
    stop.set()
    for thread in threads:
        thread.join()
    assert seen == []  # on Windows the open of a file being replaced is refused for an instant


def test_a_read_refused_for_a_moment_is_retried(tmp_path, monkeypatch):
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 1, "n": 1})
    BUSY.clear()
    BUSY.extend([PermissionError(errno.EACCES, "busy")] * 3)
    monkeypatch.setattr(Path, "read_text", busy_then_free)
    monkeypatch.setattr(storage.time, "sleep", lambda seconds: None)
    assert storage.read_json(target, 1)["n"] == 1 and BUSY == []


def test_a_read_refused_every_time_is_a_damaged_file(tmp_path, monkeypatch):
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 1})
    BUSY.clear()
    BUSY.extend([PermissionError(errno.EACCES, "busy")] * (storage.READ_ATTEMPTS + 5))
    monkeypatch.setattr(Path, "read_text", busy_then_free)
    monkeypatch.setattr(storage.time, "sleep", lambda seconds: None)
    with pytest.raises(DamagedFile):
        storage.read_json(target, 1)
    assert len(BUSY) == 5  # it tried 1 times and no more
