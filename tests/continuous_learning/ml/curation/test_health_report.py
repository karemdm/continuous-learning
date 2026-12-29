import os
from types import SimpleNamespace

from continuous_learning.ml.curation import health_report
from continuous_learning.ml.curation.health import Thresholds, write_health
from continuous_learning.ml.curation.health_report import (
    build_health,
    folder_files,
    health_flags,
    present_files,
)

GOOD = {
    "readable": True,
    "intact": True,
    "width": 200,
    "height": 100,
    "aspect": 2.0,
    "brightness": 0.5,
    "contrast": 0.2,
    "sharpness": 300.0,
}

TASKS = SimpleNamespace(membership=lambda _: {"a": 1, "b": 2})


def world(tmp_path, measures, present=("a", "b", "c", "d"), hidden=()):
    folder = tmp_path / "project"
    folder.mkdir()
    write_health(folder, measures) if measures else None
    disk = tmp_path / "files"
    disk.mkdir()
    for name in present:
        (disk / name).write_bytes(b"x")
    records = {item: SimpleNamespace(name=f"{item}.jpg", extension="") for item in "abcd"}
    return SimpleNamespace(
        projects=SimpleNamespace(path_of=lambda _: folder, get=lambda _: None),
        load=lambda _: records,
        original_files=lambda extensions: {image_id: str(disk / image_id) for image_id in extensions},
        exclusions=SimpleNamespace(excluded_ids=lambda _: frozenset(hidden)),
    )


def test_before_the_job_nothing_is_ready_but_a_missing_file_is_already_known(tmp_path):
    images = world(tmp_path, {}, present=("a", "b", "c"))
    data = build_health(images, TASKS, "p1", Thresholds(), page=("unusable", 0, 10))
    assert data["ready"] is False and data["measured"] == 0 and data["total"] == 4
    assert [(item["id"], item["issue"]) for item in data["rows"]] == [("d", "missing")]


def test_findings_follow_the_thresholds_and_carry_the_measures_and_the_state(tmp_path):
    measures = {
        "a": GOOD,
        "b": {**GOOD, "sharpness": 5.0},
        "c": {"readable": False, "intact": True},
        "d": {**GOOD, "brightness": 0.02},
    }
    images = world(tmp_path, measures, hidden=["b"])
    data = build_health(images, TASKS, "p1", Thresholds(), page=("blurry", 0, 10))
    assert data["ready"] and data["measured"] == 4
    assert data["counts"]["blurry"] == 1 and data["counts"]["unreadable"] == 1 and data["counts"]["dark"] == 1
    blurry = data["rows"][0]
    assert (
        blurry["id"] == "b" and blurry["image_state"] == "excluded" and blurry["measures"]["sharpness"] == 5.0
    )
    assert build_health(images, TASKS, "p1", Thresholds(min_sharpness=1.0))["counts"]["blurry"] == 0
    assert data["thresholds"]["min_side"] == 64
    assert blurry["task"] == 2


def test_present_files_lists_each_folder_once_and_skips_folders_and_missing_ones(tmp_path):
    (tmp_path / "ab").mkdir()
    (tmp_path / "ab" / "ab1.jpg").write_bytes(b"x")
    (tmp_path / "ab" / "ab2.jpg").mkdir()  # a folder is not a file
    wanted = [tmp_path / "ab" / "ab1.jpg", tmp_path / "ab" / "ab2.jpg", tmp_path / "ab" / "ab3.jpg"]
    wanted.append(tmp_path / "cd" / "cd1.jpg")  # a folder that does not exist holds nothing
    assert present_files(str(path) for path in wanted) == {str(tmp_path / "ab" / "ab1.jpg")}


def test_a_settled_folder_is_listed_once_until_a_file_comes_or_goes(tmp_path, monkeypatch):
    (tmp_path / "a.jpg").write_bytes(b"x")
    os.utime(tmp_path, ns=(0, 10**18))  # settled long ago
    assert folder_files(str(tmp_path)) == {"a.jpg"}
    monkeypatch.setattr(health_report.os, "scandir", None)  # a second listing would fail
    assert folder_files(str(tmp_path)) == {"a.jpg"}
    monkeypatch.undo()
    (tmp_path / "a.jpg").unlink()  # the folder changes: listed again, and not kept while it is this recent
    assert folder_files(str(tmp_path)) == frozenset()
    (tmp_path / "b.jpg").write_bytes(b"x")
    assert folder_files(str(tmp_path)) == {"b.jpg"}


def test_the_scope_narrows_the_counts_and_tiles_while_the_chips_of_given_images_cover_any_task(tmp_path):
    measures = {
        "a": {**GOOD, "width": 10, "aspect": 9.0},  # tiny and odd shape: one image of the tile
        "b": {**GOOD, "sharpness": 5.0, "brightness": 0.02},
        "c": GOOD,
        "d": {**GOOD, "sharpness": 1.0},
    }
    images = world(tmp_path, measures)
    whole = build_health(images, TASKS, "p1", Thresholds())
    assert whole["task"] is None and whole["tiles"] == {"unusable": 0, "odd": 1, "exposure": 1, "blurry": 2}
    assert whole["counts"]["tiny"] == 1 and whole["counts"]["odd_shape"] == 1
    assert "flagged" not in whole  # the chips are asked for the images shown only
    scoped = build_health(images, TASKS, "p1", Thresholds(), task=2, page=("blurry", 0, 10))
    assert scoped["tiles"] == {"unusable": 0, "odd": 0, "exposure": 1, "blurry": 1}
    assert [item["id"] for item in scoped["rows"]] == ["b"] and scoped["total"] == 4
    flags = health_flags(images, "p1", ["d", "b", "c", "zz", "a"], Thresholds())
    assert flags == {"d": ["blurry"], "b": ["exposure", "blurry"], "a": ["odd"]}  # unknown and clean left out
    assert health_flags(images, "p1", ["b"], Thresholds(dark=0.0, min_sharpness=0.0)) == {}


def test_rows_come_a_page_at_a_time_each_image_once_under_its_first_issue(tmp_path):
    odd = {**GOOD, "width": 10, "aspect": 9.0}  # tiny and odd shape, listed once as tiny
    measures = {"a": odd, "b": {**GOOD, "aspect": 9.0}, "c": {**GOOD, "width": 10}, "d": GOOD}
    images = world(tmp_path, measures)
    first = build_health(images, TASKS, "p1", Thresholds(), page=("odd", 0, 2))
    rest = build_health(images, TASKS, "p1", Thresholds(), page=("odd", 2, 2))
    assert first["rows_total"] == 3 and rest["rows_total"] == 3 and first["tiles"]["odd"] == 3
    issues = [(item["id"], item["issue"]) for item in first["rows"] + rest["rows"]]
    assert sorted(issues) == [("a", "tiny"), ("b", "odd_shape"), ("c", "tiny")]
    assert len(first["rows"]) == 2 and len(rest["rows"]) == 1
    assert build_health(images, TASKS, "p1", Thresholds())["rows"] == []  # no tile asked, no rows


def test_the_ids_of_every_row_of_a_tile_are_given_when_asked(tmp_path):
    measures = {item: {**GOOD, "sharpness": 5.0} for item in "abcd"}
    images = world(tmp_path, measures)
    page = ("blurry", 0, 1)
    data = build_health(images, TASKS, "p1", Thresholds(), page=page, with_ids=True)
    assert len(data["rows"]) == 1 and data["ids"] == ["a", "b", "c", "d"]
    assert "ids" not in build_health(images, TASKS, "p1", Thresholds(), page=page)


def test_the_files_on_disk_are_kept_for_the_same_index_and_looked_at_again_after_a_while(
    tmp_path, monkeypatch
):
    (tmp_path / "a.jpg").write_bytes(b"x")
    records = {"a": None}
    originals = {"a": str(tmp_path / "a.jpg")}
    assert health_report.files_on_disk("p9", records, originals) == {originals["a"]}
    (tmp_path / "a.jpg").unlink()  # outside the app
    assert health_report.files_on_disk("p9", records, originals) == {originals["a"]}
    assert health_report.files_on_disk("p9", {"a": None}, originals) == frozenset()  # another index
    (tmp_path / "a.jpg").write_bytes(b"x")
    assert health_report.files_on_disk("p9", records, {}) == frozenset()  # some images only: never kept
    monkeypatch.setattr(health_report, "RECHECK_NS", 0)
    assert health_report.files_on_disk("p9", records, originals) == {originals["a"]}
