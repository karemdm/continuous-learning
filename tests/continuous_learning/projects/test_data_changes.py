"""Tests of projects.data_changes."""

import os
from datetime import UTC, datetime

from continuous_learning.projects.data_changes import folder_entries, index_name, last_data_change


def stamp(path, moment):
    os.utime(path, (moment, moment))


def test_a_folder_without_data_files_has_no_change(tmp_path):
    assert last_data_change(folder_entries(tmp_path)) is None
    assert last_data_change(folder_entries(tmp_path / "missing")) is None


def test_the_newest_data_file_and_the_labels_folder_give_the_time(tmp_path):
    (tmp_path / "images.json").write_text("{}", encoding="utf-8")
    (tmp_path / "labels").mkdir()
    stamp(tmp_path / "images.json", 1_800_000_000)
    stamp(tmp_path / "labels", 1_800_000_500)
    assert last_data_change(folder_entries(tmp_path)) == datetime.fromtimestamp(1_800_000_500, UTC).isoformat(
        timespec="seconds"
    )


def test_caches_and_leftovers_of_a_write_do_not_count(tmp_path):
    (tmp_path / "images.json").write_text("{}", encoding="utf-8")
    stamp(tmp_path / "images.json", 1_800_000_000)
    for name in (
        "labels.index.json",
        "labels.detection.index.json",
        "images.json.bak",
        "images.json.abc.tmp",
        "notes.txt",
    ):
        (tmp_path / name).write_text("x", encoding="utf-8")
        stamp(tmp_path / name, 1_900_000_000)
    assert last_data_change(folder_entries(tmp_path)) == datetime.fromtimestamp(1_800_000_000, UTC).isoformat(
        timespec="seconds"
    )


def test_the_label_index_of_classification_keeps_its_released_name():
    assert index_name("classification") == "labels.index.json"
    assert index_name("anomaly") == "labels.anomaly.index.json"


def test_the_project_file_does_not_count_since_it_has_its_own_time(tmp_path):
    (tmp_path / "images.json").write_text("{}", encoding="utf-8")
    (tmp_path / "project.json").write_text("{}", encoding="utf-8")
    stamp(tmp_path / "images.json", 1_800_000_000)
    stamp(tmp_path / "project.json", 1_900_000_000)
    assert last_data_change(folder_entries(tmp_path)) == datetime.fromtimestamp(1_800_000_000, UTC).isoformat(
        timespec="seconds"
    )
