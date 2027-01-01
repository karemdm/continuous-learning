import json
import shutil

import pytest

from continuous_learning.core.errors_ml import ModelFilesMissing, ModelNotCurrent, NoVersionYet
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.ml.versions.models import reserve_number, retire_number, write_card
from continuous_learning.ml.versions.versions import (
    RunLog,
    best_of,
    clear_deleted_runs,
    close_run,
    current_path,
    earlier_run,
    list_runs,
    next_seq,
    predicting_version,
    read_answers,
    read_current,
    read_order,
    rebuild_runs,
    reconcile_runs,
    record_reference_look,
    run_of,
    run_path,
    run_summary,
    runs_page,
    settle_runs,
    started_before,
    suggesting_version,
    write_answers,
    write_current,
    write_order,
    write_run,
    writes_suggestions,
)


def test_one_current_version_per_type_and_the_live_loop_before_any(tmp_path):
    assert read_current(tmp_path, "classification") is None
    assert writes_suggestions(tmp_path, "classification", 7)
    write_current(tmp_path, "classification", 2)
    write_current(tmp_path, "detection", 5)
    assert (read_current(tmp_path, "classification"), read_current(tmp_path, "detection")) == (2, 5)
    assert writes_suggestions(tmp_path, "classification", 2)
    assert not writes_suggestions(tmp_path, "classification", 3)
    current_path(tmp_path).write_text(json.dumps({"format_version": 1, "types": {"classification": "x"}}))
    with pytest.raises(DamagedFile):
        read_current(tmp_path, "classification")


def test_the_answers_of_a_version_are_kept(tmp_path):
    number = reserve_number(tmp_path)
    assert read_answers(tmp_path, number) is None
    write_answers(tmp_path, number, {"i1": {"class": "c001", "level": "likely"}})
    assert read_answers(tmp_path, number) == {"i1": {"class": "c001", "level": "likely"}}
    path = tmp_path / "models" / f"m{number}" / "answers.json"
    path.write_text(json.dumps({"format_version": 1, "answers": []}))
    with pytest.raises(DamagedFile):
        read_answers(tmp_path, number)


def test_the_order_of_a_version_is_kept(tmp_path):
    number = reserve_number(tmp_path)
    assert read_order(tmp_path, number) is None
    write_order(tmp_path, number, [("i2", "unsure"), ("i1", None)])
    assert read_order(tmp_path, number) == [("i2", "unsure"), ("i1", None)]
    path = tmp_path / "models" / f"m{number}" / "order.json"
    path.write_text(json.dumps({"format_version": 1, "images": [["i1"]]}))
    with pytest.raises(DamagedFile):
        read_order(tmp_path, number)
    path.write_text(json.dumps({"format_version": 1, "images": {}}))
    with pytest.raises(DamagedFile):
        read_order(tmp_path, number)


def test_the_first_look_at_the_errors_of_a_version_is_recorded_once(tmp_path):
    number = reserve_number(tmp_path)
    first = record_reference_look(tmp_path, number)
    assert first and record_reference_look(tmp_path, number) == first
    assert (tmp_path / "models" / f"m{number}" / "looked.json").is_file()


def test_runs_are_listed_newest_first_by_type_and_a_damaged_one_is_left_out(tmp_path):
    write_run(tmp_path, "j2", {"type": "classification", "state": "done"})
    write_run(tmp_path, "j10", {"type": "classification", "state": "running"})
    write_run(tmp_path, "j3", {"type": "detection", "state": "done"})
    run_path(tmp_path, "j4").write_text("not json")
    (run_path(tmp_path, "j1").parent / "notes.json").write_text("{}")
    assert [run["job"] for run in list_runs(tmp_path, "classification")] == ["j10", "j2"]
    assert [run["job"] for run in list_runs(tmp_path)] == ["j10", "j3", "j2"]
    assert list_runs(tmp_path / "nothing") == []


def test_the_suggestions_come_from_the_current_version_else_the_newest(tmp_path):
    assert suggesting_version(tmp_path, "classification") is None
    write_card(tmp_path, 1, {"type": "classification"})
    write_card(tmp_path, 2, {"type": "detection"})
    write_card(tmp_path, 3, {"type": "classification"})
    reserve_number(tmp_path)  # a learning that has not written its card yet
    (tmp_path / "models" / "m5").mkdir()
    (tmp_path / "models" / "m5" / "card.json").write_text("not json")
    assert suggesting_version(tmp_path, "classification") == 3
    assert suggesting_version(tmp_path, "detection") == 2
    write_current(tmp_path, "classification", 1)  # pinned: a newer version does not change the suggestions
    write_card(tmp_path, 6, {"type": "classification"})
    assert suggesting_version(tmp_path, "classification") == 1


def test_after_the_newest_version_is_deleted_the_live_loop_suggests_from_none(tmp_path):
    write_card(tmp_path, 1, {"type": "classification"})
    write_card(tmp_path, 2, {"type": "classification"})
    write_card(tmp_path, 3, {"type": "detection"})
    retire_number(tmp_path, 1, "classification")  # an older one: the newest still suggests
    assert suggesting_version(tmp_path, "classification") == 2
    retire_number(tmp_path, 2, "classification")
    shutil.rmtree(tmp_path / "models" / "m2")
    assert suggesting_version(tmp_path, "classification") is None
    assert suggesting_version(tmp_path, "detection") == 3  # another type is not touched
    write_card(tmp_path, 4, {"type": "classification"})  # a new learning suggests again
    assert suggesting_version(tmp_path, "classification") == 4
    write_current(tmp_path, "classification", 1)
    assert suggesting_version(tmp_path, "classification") == 1


def test_the_version_to_predict_with_is_the_one_that_answers(tmp_path):
    with pytest.raises(NoVersionYet):
        predicting_version(tmp_path, "detection", None)
    write_card(tmp_path, 1, {"type": "detection"})
    write_card(tmp_path, 2, {"type": "detection"})
    assert predicting_version(tmp_path, "detection", None) == 2
    assert predicting_version(tmp_path, "detection", 2) == 2
    with pytest.raises(ModelNotCurrent) as live:  # none is current: only the newest answers
        predicting_version(tmp_path, "detection", 1)
    assert (live.value.code, live.value.params) == ("no_current_version", {"model": 1, "newest": 2})
    write_current(tmp_path, "detection", 1)
    assert predicting_version(tmp_path, "detection", None) == 1
    with pytest.raises(ModelNotCurrent) as pinned:
        predicting_version(tmp_path, "detection", 2)
    assert (pinned.value.code, pinned.value.params) == ("model_not_current", {"model": 2, "current": 1})


def test_a_version_without_the_files_of_its_model_is_refused_before_it_predicts(tmp_path):
    write_card(tmp_path, 1, {"type": "detection", "artefact": {"files": ["weights/model.json"]}})
    with pytest.raises(ModelFilesMissing):
        predicting_version(tmp_path, "detection", None)


def test_a_run_log_numbers_the_runs_of_a_type_and_never_reuses_a_number(tmp_path):
    assert next_seq(tmp_path, "classification") == 1
    first = RunLog(tmp_path, "j1", {"type": "classification", "state": "running"})
    first.write()
    RunLog(tmp_path, "j2", {"type": "detection", "state": "running"}).write()
    second = RunLog(tmp_path, "j3", {"type": "classification", "state": "running"})
    second.history.append({"epoch": 1})
    second.write(state="done", model=4)
    runs = list_runs(tmp_path, "classification")
    assert [(run["job"], run["seq"], run["origin"]) for run in runs] == [
        ("j3", 2, "train"),
        ("j1", 1, "train"),
    ]
    assert runs[0]["history"] == [{"epoch": 1}] and runs[0]["model"] == 4
    assert list_runs(tmp_path, "detection")[0]["seq"] == 1
    kept = RunLog(tmp_path, "j4", {"type": "classification", "seq": 9})
    assert kept.run["seq"] == 9 and next_seq(tmp_path, "classification") == 3  # j4 not written yet


def test_a_learning_that_resumes_keeps_its_number_epochs_and_first_start(tmp_path):
    first = RunLog(tmp_path, "j1", {"type": "classification", "started": "2026-01-01T10:00:00+00:00"})
    first.history.append({"epoch": 1})
    first.write(state="running", epochs=60)
    again = RunLog(tmp_path, "j1", {"type": "classification", "started": "2026-01-01T10:20:00+00:00"})
    assert again.run["seq"] == first.run["seq"] and again.history == [{"epoch": 1}]
    assert again.run["epochs"] == 60  # the epochs a small project runs, before the worker says them again
    assert again.run["started"] == "2026-01-01T10:00:00+00:00"  # the Runs row keeps the first attempt


def test_clearing_the_runs_of_deleted_versions_keeps_the_others_and_the_runs_without_a_version(tmp_path):
    RunLog(tmp_path, "j1", {"type": "classification"}).write(state="done", model=1)
    RunLog(tmp_path, "j2", {"type": "classification"}).write(state="done", model=2)
    RunLog(tmp_path, "j3", {"type": "classification"}).write(state="failed")
    RunLog(tmp_path, "j4", {"type": "detection"}).write(state="done", model=3)
    assert clear_deleted_runs(tmp_path, "classification", {2}) == 1
    assert [run["job"] for run in list_runs(tmp_path, "classification")] == ["j3", "j2"]
    assert [run["job"] for run in list_runs(tmp_path, "detection")] == ["j4"]


def test_old_versions_get_a_rebuilt_run_and_old_logs_a_number(tmp_path):
    number = reserve_number(tmp_path)
    card = {
        "type": "detection",
        "created": "2026-11-01T10:00:30+00:00",
        "timing": {"seconds": 30},
        "job": "j0002",
    }
    write_card(
        tmp_path, number, {**card, "approach": "finetune", "counts": {"instances": 40}, "support": {"n": 9}}
    )
    write_run(tmp_path, "j0001", {"type": "detection", "state": "done", "model": None})
    assert rebuild_runs(tmp_path, "detection") == 2
    old, rebuilt = sorted(list_runs(tmp_path, "detection"), key=lambda run: run["seq"])
    assert (old["job"], old["seq"], old["kind"], old["origin"]) == ("j0001", 1, "finetune", "train")
    assert (rebuilt["job"], rebuilt["seq"], rebuilt["origin"], rebuilt["model"]) == (
        "j0002",
        2,
        "rebuilt",
        number,
    )
    assert rebuilt["started"] == "2026-11-01T10:00:00+00:00" and rebuilt["support"] == {
        "images": 9,
        "boxes": 40,
    }
    assert started_before("not a date", 5) == "not a date"


def test_a_version_whose_job_still_runs_is_not_rebuilt(tmp_path):
    number = reserve_number(tmp_path)
    write_card(
        tmp_path, number, {"type": "detection", "created": "2026-12-01T10:00:30+00:00", "job": "j0007"}
    )
    assert rebuild_runs(tmp_path, "detection", {"j0007"}) == 0
    assert list_runs(tmp_path, "detection") == []
    assert rebuild_runs(tmp_path, "detection") == 1  # once the job is gone and left no log, the card gets one


def test_a_run_left_running_when_the_app_closed_is_failed_once(tmp_path):
    RunLog(tmp_path, "j1", {"type": "classification", "state": "running"}).write()
    RunLog(tmp_path, "j2", {"type": "classification", "state": "running"}).write()
    assert reconcile_runs(tmp_path, "classification", {"j2"}, "2026-12-01T00:00:00+00:00") == 1
    states = {run["job"]: (run["state"], run.get("error")) for run in list_runs(tmp_path, "classification")}
    assert states == {"j1": ("failed", "interrupted"), "j2": ("running", None)}
    assert reconcile_runs(tmp_path, "classification", {"j2"}, "later") == 0


def test_settling_a_project_gives_every_type_its_runs_and_ends_the_runs_left_running(tmp_path):
    write_card(
        tmp_path, reserve_number(tmp_path), {"type": "detection", "created": "2026-11-01T10:00:00+00:00"}
    )
    RunLog(tmp_path, "j2", {"type": "classification", "state": "running"}).write()
    RunLog(tmp_path, "j3", {"type": "classification", "state": "running"}).write()
    assert settle_runs(tmp_path, {"j3"}, "2026-12-01T00:00:00+00:00") == 2
    states = {run["job"]: run["state"] for run in list_runs(tmp_path)}
    assert states == {"m1": "done", "j2": "failed", "j3": "running"}
    assert settle_runs(tmp_path, {"j3"}, "later") == 0


@pytest.mark.parametrize(
    ("state", "error", "expected"),
    [
        ("failed", "unknown", ("failed", "unknown")),
        ("done", None, ("failed", "interrupted")),
        ("cancelled", None, ("cancelled", None)),
    ],
)
def test_a_run_whose_job_ended_without_writing_its_end_is_closed_once(tmp_path, state, error, expected):
    RunLog(tmp_path, "j1", {"type": "classification", "state": "running"}).write()
    assert close_run(tmp_path, "j1", state, error, "2026-12-01T00:00:00+00:00")
    run = list_runs(tmp_path)[0]
    assert (run["state"], run.get("error"), run["finished"]) == (*expected, "2026-12-01T00:00:00+00:00")
    assert not close_run(tmp_path, "j1", state, error, "later")
    assert not close_run(tmp_path, "j9", state, error, "later")  # a job without a run


def test_an_interrupted_run_ends_when_its_job_was_last_written_not_when_it_is_read(tmp_path):
    for job in ("j1", "j2"):
        RunLog(tmp_path, job, {"type": "classification", "state": "running"}).write()
    ends = {"j1": "2026-12-01T09:28:05+00:00"}
    assert reconcile_runs(tmp_path, "classification", set(), "2026-12-02T00:00:00+00:00", ends) == 2
    finished = {run["job"]: run["finished"] for run in list_runs(tmp_path, "classification")}
    assert finished == {"j1": "2026-12-01T09:28:05+00:00", "j2": "2026-12-02T00:00:00+00:00"}


def test_rows_carry_what_the_version_measured_and_pages_follow_the_run_numbers(tmp_path):
    for seq in range(1, 6):
        run = {"type": "classification", "seq": seq, "state": "done", "model": seq}
        log = RunLog(tmp_path, f"j{seq}", run)
        log.history.extend([{"epoch": 1, "val_macro_f1": 0.5}, {"epoch": 2, "val_macro_f1": 0.75}])
        log.write()
    runs = list_runs(tmp_path, "classification")
    cards = {5: {"measure": {"status": "measured"}, "suggested": {"n": 3}}, 4: {"measure": None}}
    first, following = runs_page(runs, cards, 2, None)
    assert [row["seq"] for row in first] == [5, 4] and following == 4
    assert "history" not in first[0] and first[0]["epochs"] == 2 and first[0]["best"] == 0.75
    assert first[0]["measure"] == {"status": "measured"} and first[0]["model_exists"] is True
    rest, end = runs_page(runs, cards, 10, following)
    assert [row["seq"] for row in rest] == [3, 2, 1] and end is None
    assert rest[0]["model_exists"] is False and rest[0]["measure"] is None
    assert run_of(runs)[5] == {"job": "j5", "seq": 5} and best_of([]) is None
    assert best_of([{"epoch": 1, "val_map50": 0.2}, {"epoch": 2, "val_map50": 0.4}]) == 0.4


def test_a_row_gives_the_warnings_of_its_version_and_the_batch_it_used(tmp_path):
    run = {"type": "classification", "seq": 1, "state": "done", "model": 2, "params": {"batch_size": 4}}
    warned = [{"code": "batch_reduced", "params": {"batch_size": 2, "asked": 4}, "count": 1}]
    cards = {2: {"params": {"batch_size": 4}, "warnings": 1, "warned": warned}}
    row = run_summary(run, cards)
    assert row["warned"] == warned and row["params_used"] == {"batch_size": 2}
    assert row["params"] == {"batch_size": 4}  # what was asked stays the record of the choice
    old = run_summary(
        run, {2: {"params": {"batch_size": 4}, "warnings": 1}}
    )  # an older card: the number of warnings alone
    assert old["warned"] == [] and old["params_used"] == {}
    none = run_summary({**run, "state": "cancelled", "model": None}, cards)
    assert none["warned"] == [] and none["params_used"] == {}


def test_a_run_file_that_cannot_be_read_is_not_resumed_or_closed(tmp_path):
    RunLog(tmp_path, "j1", {"type": "classification", "state": "running"}).write()
    assert earlier_run(tmp_path, "j1") is not None and earlier_run(tmp_path, "j9") is None
    run_path(tmp_path, "j1").write_text("{", encoding="utf-8")
    assert earlier_run(tmp_path, "j1") is None
    assert not close_run(tmp_path, "j1", "failed", "unknown", "2026-12-01T00:00:00+00:00")
