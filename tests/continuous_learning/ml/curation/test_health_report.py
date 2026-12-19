from types import SimpleNamespace

from continuous_learning.ml.curation.health import Thresholds, write_health
from continuous_learning.ml.curation.health_report import build_health, present_files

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
        original_path=lambda image_id, _ext: disk / image_id,
        exclusions=SimpleNamespace(excluded_ids=lambda _: frozenset(hidden)),
    )


def test_before_the_job_nothing_is_ready_but_a_missing_file_is_already_known(tmp_path):
    data = build_health(world(tmp_path, {}, present=("a", "b", "c")), TASKS, "p1", Thresholds())
    assert data["ready"] is False and data["measured"] == 0 and data["total"] == 4
    assert [item["id"] for item in data["findings"]["missing"]] == ["d"]


def test_findings_follow_the_thresholds_and_carry_the_measures_and_the_state(tmp_path):
    measures = {
        "a": GOOD,
        "b": {**GOOD, "sharpness": 5.0},
        "c": {"readable": False, "intact": True},
        "d": {**GOOD, "brightness": 0.02},
    }
    images = world(tmp_path, measures, hidden=["b"])
    data = build_health(images, TASKS, "p1", Thresholds())
    assert data["ready"] and data["measured"] == 4
    assert data["counts"]["blurry"] == 1 and data["counts"]["unreadable"] == 1 and data["counts"]["dark"] == 1
    blurry = data["findings"]["blurry"][0]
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
    assert present_files(wanted) == {tmp_path / "ab" / "ab1.jpg"}
