import hashlib
import json
import zipfile
import zlib

import pytest

from continuous_learning.archive import reader
from continuous_learning.archive.manifest import ARCHIVE_FORMAT, ARCHIVE_FORMAT_VERSION, ArchiveEntry
from continuous_learning.archive.reader import (
    exported_name,
    named_after_hash,
    read_manifest,
    safe_name,
    verify,
)
from continuous_learning.core.errors_archive import ArchiveDamaged, ArchiveInvalid, ArchiveNewerFormat
from continuous_learning.core.errors_data import FileNotFound

PROJECT = b'{"format_version": 1, "id": "p0001", "name": "Flowers"}'


def manifest_of(entries, **changes):
    data = {
        "format": ARCHIVE_FORMAT,
        "format_version": ARCHIVE_FORMAT_VERSION,
        "project": {"name": "Flowers", "types": ["classification"]},
        "content": {"images": True},
        "files": [ArchiveEntry.of(name, data).to_json() for name, data in entries.items()],
    }
    data.update(changes)
    return json.dumps(data).encode()


def build(path, files, manifest=None, extra=None):
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in {**files, **(extra or {})}.items():
            archive.writestr(name, data)
        if manifest is not False:
            archive.writestr("manifest.json", manifest or manifest_of(files))
    return path


def image(data):
    return f"images/{hashlib.sha256(data).hexdigest()[:16]}.png", data


def ok_files():
    name, data = image(b"pixels")
    return {"project/project.json": PROJECT, "project/labels/a.json": b"{}", name: data}


def never():
    return False


def test_a_good_archive_is_read_and_verified(tmp_path):
    path = build(tmp_path / "a.zip", ok_files())
    manifest = read_manifest(path)
    assert manifest.project["name"] == "Flowers" and manifest.has_images
    seen = []
    assert verify(path, lambda done, total: seen.append((done, total)), never).files == manifest.files
    assert seen[-1] == (3, 3)


def test_a_manifest_larger_than_the_limit_is_refused_before_it_is_read(tmp_path, monkeypatch):
    path = build(tmp_path / "a.zip", ok_files())
    monkeypatch.setattr(reader, "MANIFEST_MAX", len(manifest_of(ok_files())) - 1)
    with pytest.raises(ArchiveInvalid):
        read_manifest(path)


def test_a_cancel_stops_the_check(tmp_path):
    assert verify(build(tmp_path / "a.zip", ok_files()), lambda *_: None, lambda: True) is None


@pytest.mark.parametrize(
    "manifest",
    [
        b"not json",
        b"[]",
        b"[" * 100_000 + b"]" * 100_000,
        json.dumps({"format": "other", "format_version": 1, "files": []}).encode(),
        manifest_of({}, format_version=0),
        manifest_of({}, files={}),
        manifest_of({"project/labels/a.json": b"{}"}),  # no project.json
        manifest_of({"project/project.json": PROJECT}, files=[{"path": "../x", "sha256": "0", "bytes": 1}]),
        manifest_of({"project/project.json": PROJECT, "other/x": b""}),
        manifest_of({"project/project.json": PROJECT}, files=[1]),
        manifest_of({"project/project.json": PROJECT}, project="Flowers"),
        manifest_of({"project/project.json": PROJECT}, project={"types": "detection"}),
        manifest_of({"project/project.json": PROJECT}, project={"types": [1]}),
        manifest_of({"project/project.json": PROJECT}, skipped=["cache"]),
        manifest_of({"project/project.json": PROJECT}, skipped={"cache": "1"}),
    ],
)
def test_what_is_not_a_project_archive_is_refused(tmp_path, manifest):
    with pytest.raises(ArchiveInvalid):
        read_manifest(build(tmp_path / "a.zip", {"project/project.json": PROJECT}, manifest))


@pytest.mark.parametrize(
    "name",
    [
        "images/3ab0345d2e91deda.bat",
        "images/zz/yy/3ab0345d2e91deda.png",
        "images/masks/x/3ab0345d2e91deda.png",
        "images/3AB0345D2E91DEDA.png",
        "images/3ab0345d2e91deda",
        "project/evil.exe",
        "project/sub/deep/x.json",
        "project/models/m1/weights/evil.exe",
        "project/cache/a.json",
        "project/run.log",
        "project/models/m1/spec.json",
        "project/labels/a.json.bak",
        "project/videos/sub/clip.mp4",
        "project/models/clip.mp4",
        "project/videos/clip.exe",
    ],
)
def test_a_manifest_listing_a_file_an_export_never_writes_is_refused(tmp_path, name):
    files = {"project/project.json": PROJECT, name: b"x"}
    with pytest.raises(ArchiveInvalid):
        read_manifest(build(tmp_path / "a.zip", files))


def test_the_files_an_export_writes_are_accepted():
    for name in (
        "images/3ab0345d2e91deda.png",
        "images/masks/3ab0345d2e91deda.tiff",
        "project/images.json",
        "project/labels/a.json",
        "project/masks/a/b.png",
        "project/curation/groups.json",
        "project/models/m1/card.json",
        "project/models/m1/weights/best.pt",
        "project/models/m2/model.safetensors",
        "project/models/m3/bank.npz",
        "project/videos/0123456789abcdef.json",
        "project/videos/0123456789abcdef.MP4",
    ):
        assert exported_name(name), name
    assert not exported_name("project/model.safetensors")


def test_files_that_are_not_archives_are_refused(tmp_path):
    with pytest.raises(FileNotFound):
        read_manifest(tmp_path / "missing.zip")
    (tmp_path / "a.zip").write_bytes(b"plain text")
    with pytest.raises(ArchiveInvalid):
        read_manifest(tmp_path / "a.zip")
    with pytest.raises(ArchiveInvalid):
        read_manifest(build(tmp_path / "b.zip", {"project/project.json": PROJECT}, manifest=False))


def test_a_newer_format_is_refused_and_says_the_versions(tmp_path):
    files = {"project/project.json": PROJECT}
    path = build(tmp_path / "a.zip", files, manifest_of(files, format_version=ARCHIVE_FORMAT_VERSION + 1))
    with pytest.raises(ArchiveNewerFormat) as raised:
        read_manifest(path)
    assert raised.value.params == {"found": ARCHIVE_FORMAT_VERSION + 1, "supported": ARCHIVE_FORMAT_VERSION}


def test_damaged_archives_are_refused(tmp_path):
    files = ok_files()
    changed = build(tmp_path / "a.zip", {**files, "project/labels/a.json": b"{ }"}, manifest_of(files))
    unlisted = build(tmp_path / "b.zip", files, extra={"project/extra.json": b"{}"})
    listed_only = build(tmp_path / "c.zip", {"project/project.json": PROJECT}, manifest_of(files))
    misnamed = {"project/project.json": PROJECT, "images/0000000000000000.png": b"pixels"}
    wrong_id = build(tmp_path / "d.zip", misnamed)
    for path in (changed, unlisted, listed_only, wrong_id):
        with pytest.raises(ArchiveDamaged):
            verify(path, lambda *_: None, never)


def test_names_and_hashes():
    assert safe_name("project/labels/a.json")
    assert safe_name("project/labels/console.json") and safe_name("project/com10.json")
    for name in (
        "",
        "/abs",
        "a//b",
        "a/../b",
        "./a",
        "c:/x",
        "a\\b",
        "m1/card.json.",
        "m1 /card.json",
        "project/CON",
        "a/nul.txt",
        "Com1.json",
        "images/LPT9",
    ):
        assert not safe_name(name)
    digest = hashlib.sha256(b"x").hexdigest()
    assert named_after_hash(f"images/{digest[:16]}.png", digest)
    assert named_after_hash(f"images/masks/{digest[:16]}.png", digest)
    assert not named_after_hash("images/0000000000000000.png", digest)
    assert named_after_hash("project/a.json", digest)


def test_a_file_that_cannot_be_inflated_is_damaged(tmp_path):
    files = {**ok_files(), "project/labels/a.json": json.dumps({"label": "x" * 4000}).encode()}
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("manifest.json", manifest_of(files))
        start = archive.getinfo("project/labels/a.json").header_offset + 30 + len("project/labels/a.json")
    raw = bytearray(path.read_bytes())
    raw[start + 2] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises(ArchiveDamaged) as raised:
        verify(path, lambda *_: None, never)
    assert raised.value.params == {"path": "project/labels/a.json"}
    assert isinstance(raised.value.__cause__, zlib.error)
