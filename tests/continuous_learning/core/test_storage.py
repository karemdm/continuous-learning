import errno
import json
import os
from pathlib import Path

import pytest

from continuous_learning.core import storage
from continuous_learning.core.errors import DamagedFile, DiskFull, UnsupportedFormatVersion, WriteFailed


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
