import json

import pytest

from continuous_learning.core.errors import DamagedFile
from continuous_learning.ml.models import reserve_number, write_card
from continuous_learning.ml.versions import (
    current_path,
    list_runs,
    read_answers,
    read_current,
    record_reference_look,
    run_path,
    suggesting_version,
    write_answers,
    write_current,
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
