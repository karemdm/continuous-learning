"""Tests of history: the events of the versions and the note of each version."""

import pytest

from continuous_learning.core.errors_projects import TextTooLong
from continuous_learning.ml.versions import history
from continuous_learning.ml.versions.history import (
    AUTO_LEARN_ON,
    CURRENT,
    DELETED,
    drop_note,
    history_path,
    read_events,
    read_notes,
    record_event,
    version_history,
    write_note,
)
from continuous_learning.ml.versions.models import write_card
from continuous_learning.ml.versions.versions import write_run

CARD = {
    "type": "classification",
    "family": "memory",
    "approach": "memory",
    "support": {"n": 1, "per_class": {}},
}


def test_events_are_kept_in_order_and_only_the_newest_stay(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_MAX", 3)
    for number in range(1, 5):
        record_event(tmp_path, CURRENT, "classification", number)
    assert [event["version"] for event in read_events(tmp_path)] == [2, 3, 4]


def test_a_damaged_history_starts_again_instead_of_stopping_the_action(tmp_path):
    path = history_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("not json", encoding="utf-8")
    record_event(tmp_path, DELETED, "classification", 2)
    assert [event["event"] for event in read_events(tmp_path)] == [DELETED]


def test_a_note_is_kept_trimmed_replaced_and_removed(tmp_path):
    assert write_note(tmp_path, 3, "  baseline ") == "baseline"
    write_note(tmp_path, 4, "after the cracks")
    assert read_notes(tmp_path) == {3: "baseline", 4: "after the cracks"}
    write_note(tmp_path, 3, "")
    drop_note(tmp_path, 4)
    assert read_notes(tmp_path) == {}
    with pytest.raises(TextTooLong):
        write_note(tmp_path, 3, "x" * 301)


def test_the_history_joins_the_making_of_each_version_newest_first(tmp_path):
    write_card(tmp_path, 1, {**CARD, "job": "j1", "created": "2026-01-01T10:00:00+00:00"})
    write_run(tmp_path, "j1", {"type": "classification", "origin": "auto"})
    write_card(tmp_path, 2, {**CARD, "job": "j2", "created": "2026-01-02T10:00:00+00:00"})
    record_event(tmp_path, AUTO_LEARN_ON, "classification")
    record_event(tmp_path, CURRENT, "detection", 7)
    events = version_history(tmp_path, "classification")
    assert [(event["event"], event["version"]) for event in events] == [
        (AUTO_LEARN_ON, None),
        ("made", 2),
        ("made", 1),
    ]
    assert [event["auto"] for event in events] == [False, False, True]
    assert len(version_history(tmp_path)) == 4
