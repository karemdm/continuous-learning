"""Tests of ml.catalog.weights_check: a cached file is hashed again once it changed, and repaired on use."""

import hashlib
import os

from tests.continuous_learning.ml.catalog.test_weights import PAYLOAD, catalogue, hub  # noqa: F401

from continuous_learning.ml.catalog.weights import ensure_weights
from continuous_learning.ml.catalog.weights_check import VERIFIED_FILE, file_sha256, is_intact, read_records

SHA = hashlib.sha256(b"abc").hexdigest()


def flip_one_byte(path):
    data = bytearray(path.read_bytes())
    data[0] ^= 0xFF
    path.write_bytes(bytes(data))
    status = path.stat()
    os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns + 1_000_000_000))  # a write a second later


def test_a_matching_file_is_recorded_and_not_hashed_again_while_unchanged(tmp_path, monkeypatch):
    path = tmp_path / "w.bin"
    path.write_bytes(b"abc")
    assert file_sha256(path) == SHA and is_intact(tmp_path, path, SHA)
    assert read_records(tmp_path)["w.bin"][0] == SHA
    monkeypatch.setattr("continuous_learning.ml.catalog.weights_check.file_sha256", lambda _: "other")
    assert is_intact(tmp_path, path, SHA)  # the record stands
    assert not is_intact(tmp_path, path, SHA, force=True)


def test_a_changed_file_is_hashed_again_and_a_missing_one_is_not_intact(tmp_path):
    path = tmp_path / "w.bin"
    path.write_bytes(b"abc")
    assert is_intact(tmp_path, path, SHA)
    flip_one_byte(path)
    assert path.stat().st_size == 3 and not is_intact(tmp_path, path, SHA)
    assert not is_intact(tmp_path, tmp_path / "missing.bin", SHA)
    (tmp_path / VERIFIED_FILE).write_text("not json", encoding="utf-8")
    assert read_records(tmp_path) == {}


def test_a_damaged_cached_file_of_the_same_size_is_downloaded_again(tmp_path, component_kit, hub):  # noqa: F811
    component, variant = catalogue(tmp_path, component_kit)
    root = tmp_path / "ws"
    path = ensure_weights(root, component, variant, True, lambda *_: None, lambda: False, hub)
    flip_one_byte(path)
    assert path.read_bytes() != PAYLOAD
    again = ensure_weights(root, component, variant, False, lambda *_: None, lambda: False, hub)
    assert again == path and path.read_bytes() == PAYLOAD
