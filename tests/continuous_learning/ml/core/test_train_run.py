"""Tests of train_run."""

import json
from pathlib import Path
from types import SimpleNamespace

from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.protocol import Message
from continuous_learning.ml.core.split import split_support
from continuous_learning.ml.core.train_run import (
    TrainRun,
    lines_by_image,
    load_groups_by_image,
    settings_text,
    start_log,
)
from continuous_learning.ml.versions.versions import run_path
from continuous_learning.projects.image_records import IMAGES_FILE


def test_a_run_knows_its_root_and_its_project_folder_and_when_it_started():
    projects = SimpleNamespace(
        workspace=SimpleNamespace(root=Path("root")), path_of=lambda pid: Path("p") / pid
    )
    images = SimpleNamespace(projects=projects)
    run = TrainRun(images, None, Path("python"), "p1", "detection", None, None, None, False, "train")  # type: ignore[arg-type]
    assert run.root == Path("root") and run.project_dir == Path("p") / "p1"
    assert run.started > 0 and run.origin == "train"


def test_a_training_log_starts_running_and_keeps_each_epoch(tmp_path):
    choice = SimpleNamespace(
        family=Families().get("fake-detect"), variant={"id": "mean"}, device="cpu", params={"epochs": 2}
    )
    log = start_log(tmp_path, "j1", "detection", choice, {"train": 3}, {"images": 4}, {"step": "reading"})
    written = json.loads(run_path(tmp_path, "j1").read_text(encoding="utf-8"))
    assert (written["state"], written["step"], written["support"], written["model"]) == (
        "running",
        "reading",
        {"images": 4},
        None,
    )
    log(Message("hello", "j1", "t", {}))
    log(Message("epoch", "j1", "t", {"epoch": 1, "epochs": 2, "metrics": {"loss": 0.5}}))
    written = json.loads(run_path(tmp_path, "j1").read_text(encoding="utf-8"))
    assert written["history"] == [{"epoch": 1, "loss": 0.5}] and written["epochs"] == 2


def test_a_training_lengthened_to_its_minimum_of_steps_logs_its_epochs_before_the_first(tmp_path):
    choice = SimpleNamespace(
        family=Families().get("fake-detect"), variant={"id": "mean"}, device="cpu", params={"epochs": 3}
    )
    log = start_log(tmp_path, "j1", "detection", choice, {}, {}, {"step": "reading"})
    log(Message("warning", "j1", "t", {"code": "batch_reduced", "message": "m", "params": {"epochs": 9}}))
    assert "epochs" not in json.loads(run_path(tmp_path, "j1").read_text(encoding="utf-8"))
    log(Message("warning", "j1", "t", {"code": "epochs_extended", "message": "m", "params": {"epochs": 60}}))
    written = json.loads(run_path(tmp_path, "j1").read_text(encoding="utf-8"))
    assert (written["epochs"], written["history"], written["params"]) == (60, [], {"epochs": 3})


def test_a_training_that_resumes_keeps_its_number_and_replaces_the_epochs_it_logs_again(tmp_path):
    choice = SimpleNamespace(
        family=Families().get("fake-detect"), variant={"id": "mean"}, device="cpu", params={"epochs": 3}
    )
    first = start_log(tmp_path, "j1", "detection", choice, {}, {}, {"step": "reading"})
    for epoch in (1, 2):
        first(Message("epoch", "j1", "t", {"epoch": epoch, "epochs": 3, "metrics": {"loss": 1.0 / epoch}}))
    again = start_log(tmp_path, "j1", "detection", choice, {}, {}, {"step": "reading"})  # the app restarted
    assert again.run["seq"] == first.run["seq"] and len(again.history) == 2
    again(Message("epoch", "j1", "t", {"epoch": 2, "epochs": 3, "metrics": {"loss": 0.4}}))  # from epoch 1
    again(Message("epoch", "j1", "t", {"epoch": 3, "epochs": 3, "metrics": {"loss": 0.3}}))
    written = json.loads(run_path(tmp_path, "j1").read_text(encoding="utf-8"))
    assert written["history"] == [
        {"epoch": 1, "loss": 1.0},
        {"epoch": 2, "loss": 0.4},
        {"epoch": 3, "loss": 0.3},
    ]
    again(Message("epoch", "j1", "t", {"epoch": 1, "epochs": 3, "metrics": {"loss": 0.9}}))  # from the start
    assert json.loads(run_path(tmp_path, "j1").read_text(encoding="utf-8"))["history"] == [
        {"epoch": 1, "loss": 0.9}
    ]


def test_a_training_that_resumes_keeps_the_epochs_its_first_batch_says_it_went_on_from(tmp_path):
    choice = SimpleNamespace(
        family=Families().get("fake-detect"), variant={"id": "mean"}, device="cpu", params={"epochs": 3}
    )
    first = start_log(tmp_path, "j1", "detection", choice, {}, {})
    first(Message("warning", "j1", "t", {"code": "epochs_extended", "message": "m", "params": {"epochs": 6}}))
    for epoch in (1, 2, 3):
        first(Message("epoch", "j1", "t", {"epoch": epoch, "epochs": 6, "metrics": {"loss": 1.0}}))
    batch = {"phase": "train", "done": 9, "total": 24}  # 4 batches per epoch
    again = start_log(tmp_path, "j1", "detection", choice, {}, {})  # the checkpoint has 2 epochs
    assert again.run["epochs"] == 6 and len(again.history) == 3
    again(Message("progress", "j1", "t", {**batch, "phase": "validate", "kept": 8}))  # not a batch
    assert len(again.history) == 3
    again(Message("progress", "j1", "t", {**batch, "kept": 8}))
    written = json.loads(run_path(tmp_path, "j1").read_text(encoding="utf-8"))
    assert [row["epoch"] for row in written["history"]] == [1, 2] and written["kept_epochs"] == 2
    again(Message("progress", "j1", "t", {**batch, "done": 1}))  # later batches change nothing
    assert len(again.history) == 2
    over = start_log(tmp_path, "j1", "detection", choice, {}, {})  # the examples changed: from the start
    over(Message("progress", "j1", "t", {**batch, "done": 1}))
    written = json.loads(run_path(tmp_path, "j1").read_text(encoding="utf-8"))
    assert (written["history"], written["kept_epochs"]) == ([], 0)


def test_a_training_that_resumes_tells_its_job_the_epochs_it_went_on_from_out_of_all_it_runs(tmp_path):
    choice = SimpleNamespace(
        family=Families().get("fake-detect"), variant={"id": "mean"}, device="cpu", params={"epochs": 6}
    )
    first = start_log(tmp_path, "j1", "detection", choice, {}, {})
    first(
        Message("warning", "j1", "t", {"code": "epochs_extended", "message": "m", "params": {"epochs": 60}})
    )
    first(Message("epoch", "j1", "t", {"epoch": 1, "epochs": 60, "metrics": {"loss": 1.0}}))
    told: list[dict] = []
    context = SimpleNamespace(describe=lambda **params: told.append(params))
    again = start_log(tmp_path, "j1", "detection", choice, {}, {}, None, context)  # type: ignore[arg-type]
    again(Message("progress", "j1", "t", {"phase": "train", "done": 1300, "total": 1860, "kept": 1147}))
    assert told == [{"kept_epochs": 37, "run_epochs": 60}]  # not 3 of the 6 asked


def test_the_groups_of_a_project_are_empty_until_it_has_looked_for_near_duplicates(tmp_path):
    assert load_groups_by_image(tmp_path) == {}


def test_the_frames_of_a_video_are_one_group_of_the_fine_tuning_split(tmp_path):
    entry = {"name": "x.jpg", "ext": ".jpg", "bytes": 1, "w": 1, "h": 1, "added": "", "group": "video:v"}
    images = {"f1": entry, "f2": entry, "f3": entry}
    (tmp_path / IMAGES_FILE).write_text(json.dumps({"format_version": 1, "images": images}), encoding="utf-8")
    groups = load_groups_by_image(tmp_path)
    assert groups == dict.fromkeys(images, "video:v")
    split = split_support({**dict.fromkeys(images, "A"), "a": "A", "b": "A"}, groups, 0.4, seed=0)
    assert set(images) <= set(split.train) or set(images) <= set(split.validation)


def test_the_support_lines_are_indexed_by_the_text_of_their_image_id():
    lines = [{"image_id": 1, "x": "a"}, {"image_id": "2", "x": "b"}]
    assert lines_by_image(lines) == {"1": lines[0], "2": lines[1]}


def test_equal_settings_make_equal_text_whatever_their_order():
    assert settings_text({"b": 1, "a": 0.5}) == settings_text({"a": 0.5, "b": 1}) == '{"a": 0.5, "b": 1}'
    assert settings_text({"a": 1}) != settings_text({"a": 2})


def test_a_paused_training_tells_the_epochs_it_kept_out_of_the_whole_training(tmp_path):
    choice = SimpleNamespace(
        family=Families().get("fake-detect"), variant={"id": "mean"}, device="cpu", params={"epochs": 20}
    )
    log = start_log(tmp_path, "j1", "detection", choice, {}, {})
    for epoch in (1, 2, 3):
        log(Message("epoch", "j1", "t", {"epoch": epoch, "epochs": 20, "metrics": {"loss": 0.5}}))
    told: list[tuple] = []
    paused = SimpleNamespace(
        keeps_files=lambda: True, resumes_later=lambda: False, progress=lambda *args: told.append(args)
    )
    log.tell_kept(paused)  # type: ignore[arg-type]
    assert told == [(3, 20, "epochs", "train")]
    for keeps, later in ((False, False), (True, True)):  # nothing kept, or the app sends it back to the queue
        other = SimpleNamespace(
            keeps_files=lambda k=keeps: k,
            resumes_later=lambda r=later: r,
            progress=lambda *args: told.append(args),
        )
        log.tell_kept(other)  # type: ignore[arg-type]
    assert len(told) == 1
