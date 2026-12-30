import errno
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timedelta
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


BUSY: list[OSError] = []  # the refusals left for ``busy_then_free``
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


def test_a_compact_file_is_smaller_reads_the_same_and_its_backup_is_copied_as_it_is(tmp_path):
    target = tmp_path / "a.json"
    data = {"format_version": 1, "name": "açaí", "items": [1, 2]}
    storage.write_json(target, data, backup=True)
    indented = target.read_bytes()
    storage.write_json(target, data, backup=True, compact=True)
    assert target.read_text(encoding="utf-8") == '{"format_version":1,"name":"açaí","items":[1,2]}\n'
    assert storage.read_json(target, 1) == data
    assert target.stat().st_size < len(indented)
    assert storage.backup_of(target).read_bytes() == indented
    storage.write_json(target, {**data, "n": 1}, backup=True)  # an indented write reads over a compact file
    assert storage.read_json(target, 1)["n"] == 1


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


def test_write_bytes_puts_the_content_in_place_and_leaves_no_temp(tmp_path):
    target = tmp_path / "sub" / "a.bin"
    storage.write_bytes(target, lambda handle: handle.write(b"abc"))
    assert target.read_bytes() == b"abc"
    assert leftovers(tmp_path / "sub") == []


def test_write_bytes_failing_writer_keeps_the_original_and_leaves_no_temp(tmp_path):
    target = tmp_path / "a.bin"
    target.write_bytes(b"old")

    def broken(handle):
        handle.write(b"half")
        raise ValueError("cannot encode")

    with pytest.raises(ValueError, match="cannot encode"):
        storage.write_bytes(target, broken)
    assert target.read_bytes() == b"old"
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


def test_a_file_missing_while_a_writer_replaces_it_is_read_again_on_windows(tmp_path, monkeypatch):
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 1, "n": 1})
    (tmp_path / "a.json.x1y2.tmp").write_text("", encoding="utf-8")  # the copy a writer is moving over it
    BUSY.clear()
    BUSY.extend([FileNotFoundError(errno.ENOENT, "gone")] * 3)
    monkeypatch.setattr(Path, "read_text", busy_then_free)
    monkeypatch.setattr(storage, "WINDOWS", True)
    monkeypatch.setattr(storage.time, "sleep", lambda seconds: None)
    assert storage.read_json(target, 1)["n"] == 1 and BUSY == []


@pytest.mark.parametrize("windows", [True, False])
def test_a_file_never_written_is_damaged_without_waiting_for_a_writer(tmp_path, monkeypatch, windows):
    waits: list[float] = []
    monkeypatch.setattr(storage, "WINDOWS", windows)
    monkeypatch.setattr(storage.time, "sleep", waits.append)
    with pytest.raises(DamagedFile):
        storage.read_json(tmp_path / "a.json", 1)
    assert len(waits) == (1 if windows else 0)  # one short wait in case the replace was just ending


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


def test_identity_migration_returns_the_same_content():
    data = {"format_version": 1, "items": [1]}
    assert storage.identity_migration(data) is data


def test_utc_now_is_iso_utc_to_the_second():
    stamp = storage.utc_now()
    parsed = datetime.fromisoformat(stamp)
    assert parsed.utcoffset() == timedelta(0) and parsed.microsecond == 0


def test_backup_keeps_the_copy_being_replaced(tmp_path):
    target = tmp_path / "images.json"
    storage.write_json(target, {"format_version": 1, "n": 1}, backup=True)
    assert not storage.backup_of(target).exists()
    storage.write_json(target, {"format_version": 1, "n": 2}, backup=True)
    assert json.loads(storage.backup_of(target).read_text(encoding="utf-8"))["n"] == 1
    assert storage.read_json(target, 1)["n"] == 2
    assert leftovers(tmp_path) == []


def test_write_without_backup_keeps_no_copy(tmp_path):
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 1, "n": 1})
    storage.write_json(target, {"format_version": 1, "n": 2})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"]


def test_backup_falls_back_to_a_copy_when_links_are_refused(tmp_path, monkeypatch):
    def refuse(*_: object) -> None:
        raise OSError(errno.EPERM, "no links here")

    monkeypatch.setattr(storage.os, "link", refuse)
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 1, "n": 1}, backup=True)
    storage.write_json(target, {"format_version": 1, "n": 2}, backup=True)
    assert json.loads(storage.backup_of(target).read_text(encoding="utf-8"))["n"] == 1


def test_a_damaged_file_is_restored_from_its_previous_copy(tmp_path):
    target = tmp_path / "tasks.json"
    storage.write_json(target, {"format_version": 1, "n": 1}, backup=True)
    storage.write_json(target, {"format_version": 1, "n": 2}, backup=True)
    target.write_text("{broken", encoding="utf-8")
    assert storage.read_json(target, 1, backup=True)["n"] == 1
    assert storage.read_json(target, 1)["n"] == 1
    assert (tmp_path / "tasks.json.damaged").read_text(encoding="utf-8") == "{broken"
    assert leftovers(tmp_path) == []


def test_a_damaged_file_stays_damaged_without_the_backup_option(tmp_path):
    target = tmp_path / "a.json"
    storage.write_json(target, {"format_version": 1, "n": 1}, backup=True)
    storage.write_json(target, {"format_version": 1, "n": 2}, backup=True)
    target.write_text("{broken", encoding="utf-8")
    with pytest.raises(DamagedFile):
        storage.read_json(target, 1)


@pytest.mark.parametrize("previous", [None, "{also broken"])
def test_a_damaged_file_without_a_good_copy_is_reported(tmp_path, previous):
    target = tmp_path / "a.json"
    target.write_text("{broken", encoding="utf-8")
    if previous is not None:
        storage.backup_of(target).write_text(previous, encoding="utf-8")
    with pytest.raises(DamagedFile):
        storage.read_json(target, 1, backup=True)
    assert target.read_text(encoding="utf-8") == "{broken"


def test_a_missing_file_is_not_brought_back_from_its_copy(tmp_path):
    target = tmp_path / "a.json"
    storage.backup_of(target).write_text('{"format_version": 1}', encoding="utf-8")
    with pytest.raises(DamagedFile):
        storage.read_json(target, 1, backup=True)
    assert not target.exists()


def test_a_damaged_file_without_a_copy_logs_only_the_file_itself(tmp_path, caplog):
    target = tmp_path / "a.json"
    target.write_text("{broken", encoding="utf-8")
    with pytest.raises(DamagedFile):
        storage.read_json(target, 1, backup=True)
    assert ".bak" not in caplog.text


def test_read_types_gives_the_types_object_and_refuses_another_value(tmp_path):
    path = tmp_path / "settings.json"
    assert storage.read_types(path, 1) == {}
    storage.write_json(path, {"format_version": 1, "types": {"detection": 3}})
    assert storage.read_types(path, 1) == {"detection": 3}
    storage.write_json(path, {"format_version": 1, "types": [3]})
    with pytest.raises(DamagedFile):
        storage.read_types(path, 1)


def test_write_type_sets_one_type_and_keeps_the_others(tmp_path):
    path = tmp_path / "settings.json"
    storage.write_type(path, 1, "detection", 3)
    storage.write_type(path, 1, "classification", {"on": True})
    storage.write_type(path, 1, "detection", 4)
    assert storage.read_json(path, 1) == {
        "format_version": 1,
        "types": {"detection": 4, "classification": {"on": True}},
    }


def test_the_hash_of_a_file_bigger_than_a_chunk_is_the_hash_of_its_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "HASH_CHUNK", 4)
    path = tmp_path / "f.bin"
    path.write_bytes(b"0123456789")
    assert storage.file_sha256(path) == hashlib.sha256(b"0123456789").hexdigest()
