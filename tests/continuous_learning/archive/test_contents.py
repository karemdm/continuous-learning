import json
import os
import time

from continuous_learning.archive import contents
from continuous_learning.archive.contents import (
    CACHE,
    DATA,
    EMBEDDINGS,
    LOG,
    STAMP_TICK_NS,
    UNFINISHED,
    UNKNOWN,
    VIDEOS,
    WEIGHTS,
    MaskFolders,
    cache_count,
    file_reason,
    image_of,
    plan_project,
    plan_videos,
    plan_weights,
    read_image_files,
    relative_parts,
    version_of,
    weight_files,
)


def write(path, text="{}"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def project_folder(root):
    for name in (
        "project.json",
        "images.json",
        "tags.json",
        "labels/0000000000000001.json",
        "masks/a/o1-x.png",
    ):
        write(root / name)
    write(root / "labels.index.json")
    write(root / "curation" / "map-abc.npz")
    write(root / "curation" / "pca-abc.npz")
    write(root / "curation" / "regions.json")
    write(root / "cache" / "thumbs" / "x.webp")
    write(root / "project.log", "log")
    write(root / "notes.xml", "<x/>")
    write(root / "sub" / "deep" / "x.json")
    card = {"format_version": 1, "number": 1, "artefact": {"files": ["head.npz"]}}
    write(root / "models" / "m1" / "card.json", json.dumps(card))
    for name in ("check.json", "head.npz", "weights/model.pt", "vectors.npy", "spec.json", "x.json.tmp"):
        write(root / "models" / "m1" / name)
    write(root / "models" / "m2" / "reserved.json")
    write(root / "models" / "m2" / "answers.json")
    write(root / "models" / "runs" / "j0001.json")
    write(root / "models" / "current.json")
    return root


def test_the_plan_keeps_what_people_and_versions_made(tmp_path):
    plan = plan_project(project_folder(tmp_path / "p0001"))
    roles = {item.relative: item.role for item in plan.files}
    assert roles == {
        "images.json": DATA,
        "curation/regions.json": DATA,
        "labels/0000000000000001.json": DATA,
        "masks/a/o1-x.png": DATA,
        "models/current.json": DATA,
        "models/m1/card.json": DATA,
        "models/m1/check.json": DATA,
        "models/m1/head.npz": WEIGHTS,
        "models/m1/weights/model.pt": WEIGHTS,
        "models/runs/j0001.json": DATA,
        "project.json": DATA,
        "tags.json": DATA,
    }
    assert [item.relative for item in plan.files] == sorted(roles, key=lambda name: tuple(name.split("/")))
    assert plan.skipped == {CACHE: 4, LOG: 1, UNKNOWN: 2, EMBEDDINGS: 1, UNFINISHED: 4}


def test_reasons_of_single_files(tmp_path):
    assert file_reason(tmp_path / "labels.index.json") == CACHE
    assert file_reason(tmp_path / "normal_vectors.npy") == EMBEDDINGS
    assert file_reason(tmp_path / "cancel") == UNFINISHED
    assert file_reason(tmp_path / ".hidden") == UNFINISHED
    assert file_reason(tmp_path / "a.part") == UNFINISHED
    assert file_reason(tmp_path / "worker.log") == LOG
    assert file_reason(tmp_path / "card.json") is None


def test_versions_and_their_weights(tmp_path):
    assert version_of(("models", "m3", "card.json")) == "m3"
    assert version_of(("models", "runs", "j1.json")) is None
    assert version_of(("models", "m3")) is None
    assert weight_files(tmp_path) == frozenset()
    write(tmp_path / "card.json", "[1]")
    assert weight_files(tmp_path) == frozenset()
    write(tmp_path / "card.json", json.dumps({"artefact": {"files": ["a.bin", "weights/b.pt"]}}))
    assert weight_files(tmp_path) == {"a.bin", "weights/b.pt"}


def test_the_card_of_a_version_is_read_once_whatever_its_number_of_files(tmp_path, monkeypatch):
    root = project_folder(tmp_path / "p")
    for number in range(20):
        write(root / "models" / "m1" / f"extra{number}.json")
    reads = []
    monkeypatch.setattr(contents, "weight_files", lambda folder: reads.append(folder.name) or frozenset())
    plan_project(root)
    assert reads == ["m1"]


def test_the_weights_are_those_of_the_plan_and_only_the_folder_of_the_versions_is_walked(
    tmp_path, monkeypatch
):
    root = project_folder(tmp_path / "p")
    expected = [item for item in plan_project(root).files if item.role == WEIGHTS]
    walked = []
    real = contents.walk
    monkeypatch.setattr(contents, "walk", lambda folder: walked.append(folder) or real(folder))
    assert plan_weights(root) == expected
    assert walked[0] == root / "models"
    assert plan_weights(tmp_path / "empty") == []


def test_the_videos_keep_what_was_read_of_them_and_the_originals_are_their_own_role(tmp_path):
    root = tmp_path / "p"
    for name in ("videos/v.json", "videos/v.MP4", "videos/notes.xml", "videos/sub/w.mp4", "videos/x.log"):
        write(root / name)
    plan = plan_project(root)
    assert {item.relative: item.role for item in plan.files} == {
        "videos/v.json": DATA,
        "videos/v.MP4": VIDEOS,
    }
    assert plan.skipped == {UNKNOWN: 2, LOG: 1}
    assert [item.relative for item in plan_videos(root)] == ["videos/v.MP4"]
    assert plan_videos(tmp_path / "empty") == []


def test_the_cache_folders_are_counted_at_any_depth(tmp_path):
    for name in ("cache/a.webp", "cache/deep/b.webp", "models/m1/tmp/c.bin", "labels/d.json"):
        write(tmp_path / name)
    assert cache_count(tmp_path) == 3


def test_the_files_of_one_image_are_its_label_and_its_masks():
    assert image_of("labels/00ab.json") == "00ab"
    assert image_of("masks/00ab/o1-x.png") == "00ab"
    assert [image_of(name) for name in ("labels/00ab.json.bak", "images.json", "masks/x.png")] == [None] * 3


def test_the_files_of_an_image_are_listed_as_they_are_now(tmp_path):
    write(tmp_path / "labels" / "00ab.json")
    write(tmp_path / "labels" / "00ab.json.bak")
    write(tmp_path / "masks" / "00ab" / "o2-new.png")
    assert [(item.relative, data) for item, data in read_image_files(tmp_path, "00ab")] == [
        ("labels/00ab.json", (tmp_path / "labels" / "00ab.json").read_bytes()),
        ("masks/00ab/o2-new.png", (tmp_path / "masks" / "00ab" / "o2-new.png").read_bytes()),
    ]
    assert read_image_files(tmp_path, "ffff") == []
    write(tmp_path / "masks" / "0cde" / "o1-x.png")
    assert [item.relative for item, _ in read_image_files(tmp_path, "0cde")] == ["masks/0cde/o1-x.png"]


def test_a_relative_path_is_read_from_the_text_as_relative_to_would(tmp_path):
    inside = tmp_path / "masks" / "00ab" / "o1-x.png"
    assert relative_parts(tmp_path, inside) == inside.relative_to(tmp_path).parts
    assert relative_parts(tmp_path, inside) == ("masks", "00ab", "o1-x.png")


def test_the_mask_folders_are_listed_again_once_one_is_added(tmp_path):
    folders = MaskFolders(tmp_path)
    assert folders.now() == frozenset()
    write(tmp_path / "masks" / "00ab" / "o1-x.png")
    assert folders.now() == {"00ab"}
    write(tmp_path / "masks" / "0cde" / "o1-x.png")
    assert folders.now() == {"00ab", "0cde"}


def test_a_mask_folder_time_is_trusted_only_once_it_is_older_than_a_clock_tick(tmp_path):
    write(tmp_path / "masks" / "00ab" / "o1-x.png")
    folders = MaskFolders(tmp_path)
    assert folders.now() == {"00ab"}
    assert folders.stamp is None
    os.utime(tmp_path / "masks", ns=(time.time_ns() - 10 * STAMP_TICK_NS,) * 2)
    assert folders.now() == {"00ab"}
    assert folders.stamp == (tmp_path / "masks").stat().st_mtime_ns
