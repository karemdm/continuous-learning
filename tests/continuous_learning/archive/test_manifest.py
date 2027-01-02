import hashlib

from continuous_learning import __version__
from continuous_learning.archive.manifest import (
    ARCHIVE_FORMAT,
    ARCHIVE_FORMAT_VERSION,
    COUNT_KEYS,
    ArchiveEntry,
    Counter,
    Manifest,
    has_label,
    has_reference,
    json_object,
    label_blocks,
)


def test_an_entry_hashes_its_bytes():
    entry = ArchiveEntry.of("project/project.json", b"abc")
    assert entry.to_json() == {
        "path": "project/project.json",
        "sha256": hashlib.sha256(b"abc").hexdigest(),
        "bytes": 3,
    }


def test_the_manifest_says_format_app_version_and_every_count():
    manifest = Manifest({"id": "p0001", "name": "Flowers"}, counts={"labels": 4})
    manifest.skip("cache", 2)
    manifest.skip("cache")
    manifest.skip("log", 0)
    manifest.files.append(ArchiveEntry.of("project/a.json", b"{}"))
    data = manifest.to_json(created="2026-12-14T10:00:00+00:00")
    assert data["format"] == ARCHIVE_FORMAT
    assert data["format_version"] == ARCHIVE_FORMAT_VERSION
    assert data["app_version"] == __version__
    assert data["created"] == "2026-12-14T10:00:00+00:00"
    assert list(data["counts"]) == list(COUNT_KEYS)
    assert data["counts"]["labels"] == 4 and data["counts"]["images"] == 0
    assert data["skipped"] == {"cache": 3}
    assert data["files"][0]["path"] == "project/a.json"
    assert data["weights"] == []


def test_labels_and_references_are_found_in_every_annotation_type():
    empty = {"image_classes": [], "objects": []}
    boxes = {**empty, "types": {"detection": {"objects": [{"id": "o1"}]}}}
    kept = {**empty, "types": {"detection": {"reference": {"objects": []}}}}
    assert len(label_blocks(boxes)) == 2
    assert not has_label(empty) and has_label(boxes) and has_label({"image_classes": [{"class": "c001"}]})
    assert has_label({**empty, "complete": True})  # "None of these"
    assert not has_reference(boxes) and has_reference(kept)
    assert has_reference({"reference": {"class": "c001"}})


def test_the_counter_counts_snapshots_labels_and_references_and_skips_what_is_not_json():
    counter = Counter()
    counter.see("snapshots/s1.json", b"{}")
    counter.see("labels/x.json", b"not json")
    counter.see("models/m1/answers.json", b"{}")
    assert counter.counts == {"snapshots": 1, "labels": 0, "references": 0}


def test_bytes_that_are_not_a_json_object_read_as_empty():
    assert json_object(b'{"a": 1}') == {"a": 1}
    assert json_object(b"[]") == json_object(b"nope") == json_object(b"[" * 100_000 + b"]" * 100_000) == {}
