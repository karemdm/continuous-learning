import json
import threading
from datetime import datetime, timedelta
from functools import partial

import pytest

from continuous_learning.core.errors import DamagedFile, NotEnoughExamples, ProjectNotFound
from continuous_learning.core.scheduler import FINISHED_STATES
from continuous_learning.ml import auto_learn
from continuous_learning.ml.auto_learn import (
    COOLDOWN,
    DEFAULT_EVERY,
    AutoLearnSetting,
    auto_learn_path,
    read_auto_learn,
    write_auto_learn,
)
from continuous_learning.ml.embed import EMBED
from continuous_learning.ml.learn import LEARN
from continuous_learning.ml.models import list_cards
from continuous_learning.ml.versions import list_runs, write_current

WAIT = 60

TYPE = "classification"


def test_a_type_without_a_file_is_off_and_counts_every_ten(tmp_path):
    assert read_auto_learn(tmp_path, TYPE) == AutoLearnSetting(enabled=False, every=DEFAULT_EVERY)
    assert DEFAULT_EVERY == 20


def test_the_setting_round_trips_and_keeps_the_other_types(tmp_path):
    write_auto_learn(tmp_path, TYPE, AutoLearnSetting(True, 35))
    write_auto_learn(tmp_path, "detection", AutoLearnSetting(False, 5))
    assert read_auto_learn(tmp_path, TYPE) == AutoLearnSetting(True, 35)
    assert read_auto_learn(tmp_path, "detection") == AutoLearnSetting(False, 5)
    stored = json.loads(auto_learn_path(tmp_path).read_text(encoding="utf-8"))
    assert stored["format_version"] == 1 and set(stored["types"]) == {TYPE, "detection"}


@pytest.mark.parametrize("every", [4, 1001, 0, -3])
def test_a_value_out_of_range_is_never_written(tmp_path, every):
    with pytest.raises(ValueError):
        write_auto_learn(tmp_path, TYPE, AutoLearnSetting(True, every))
    assert not auto_learn_path(tmp_path).exists()


@pytest.mark.parametrize(
    "value",
    [{"enabled": "yes", "every": 20}, {"enabled": True, "every": 2}, {"enabled": True, "every": True}, 7],
)
def test_a_damaged_value_is_reported(tmp_path, value):
    path = auto_learn_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"format_version": 1, "types": {TYPE: value}}), encoding="utf-8")
    with pytest.raises(DamagedFile):
        read_auto_learn(tmp_path, TYPE)


def states(kit):
    return kit.auto().state(kit.pid, TYPE)


def test_a_type_that_is_off_never_learns_on_its_own(auto_kit):
    auto_kit.ready()
    write_auto_learn(auto_kit.project_dir, TYPE, AutoLearnSetting(False, 5))
    auto_kit.label(10)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "off"
    assert auto_kit.started() == []


def test_before_the_first_version_nothing_starts_and_the_card_says_why(auto_kit):
    auto_kit.add(14)
    auto_kit.label(36)
    auto_kit.enable()
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "no_version"
    assert auto_kit.started() == []


def test_below_thirty_examples_nothing_starts(auto_kit):
    auto_kit.add(14)
    auto_kit.label(21)
    assert auto_kit.learn().state == "done"
    auto_kit.enable()
    auto_kit.label(6)  # 27 examples: more than N, still fewer than 30
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert (result.state, result.support, result.count) == ("below_min", 27, 6)
    assert auto_kit.started() == []


def test_fewer_new_examples_than_n_only_count(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(4)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert (result.state, result.count, result.every, result.since) == ("counting", 4, 5, 1)
    assert auto_kit.started() == []


def test_crossing_n_queues_exactly_one_light_job_with_origin_auto(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(5)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert result.state == "queued"
    (job,) = auto_kit.started()
    assert job.kind == LEARN and job.lane == "light" and job.params["origin"] == "auto"
    done = auto_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done" and done.result["support"] == 41
    cards = list_cards(auto_kit.project_dir, TYPE)
    assert [card["number"] for card in cards] == [1, 2] and cards[-1]["support"]["n"] == 41
    origins = sorted(run["origin"] for run in list_runs(auto_kit.project_dir, TYPE))
    assert origins == ["auto", "train"]


def test_two_quick_writes_give_one_job(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(6)
    checks = [threading.Thread(target=auto_kit.check_now) for _ in range(2)]
    for thread in checks:
        thread.start()
    for thread in checks:
        thread.join(WAIT)
    assert len(auto_kit.started()) == 1
    auto_kit.label(1)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state in ("queued", "running", "counting")
    assert len(auto_kit.started()) == 1


def test_a_learning_that_waits_or_runs_blocks_the_next_one(auto_kit):
    auto_kit.ready(every=5)
    release = threading.Event()
    held = auto_kit.scheduler.submit(
        LEARN, lambda context: release.wait(WAIT) and {}, auto_kit.pid, {"type": TYPE}, lane="light"
    )
    auto_kit.label(5)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert result.state in ("queued", "running") and result.next == 2
    assert result.since == 1  # the version it builds on, never the one it makes
    assert auto_kit.started() == []
    release.set()
    auto_kit.scheduler.wait(held.id, WAIT)


def test_a_pinned_version_pauses_it(auto_kit):
    auto_kit.ready(every=5)
    write_current(auto_kit.project_dir, TYPE, 1)
    auto_kit.label(10)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert (result.state, result.current) == ("pinned", 1)
    assert auto_kit.started() == []


def test_images_without_an_embedding_queue_no_embedding_and_pause(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.add(2, embed=False)
    auto_kit.label(5)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert (result.state, result.missing) == ("not_embedded", 6)
    assert [job for job in auto_kit.scheduler.list(auto_kit.pid) if job.kind == EMBED] == []
    assert auto_kit.started() == []


def test_without_the_weights_nothing_is_downloaded_and_it_pauses(auto_kit, monkeypatch):
    auto_kit.ready(every=5)
    monkeypatch.setattr(auto_learn, "is_cached", lambda *_: False)
    auto_kit.label(5)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "no_weights"
    assert auto_kit.started() == []


def test_a_cooldown_follows_an_automatic_learning(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(5)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "queued"
    (job,) = auto_kit.started()
    done = auto_kit.scheduler.wait(job.id, WAIT)
    assert done.state in FINISHED_STATES
    auto_kit.label(5)
    auto_kit.moment = datetime.fromisoformat(done.finished) + timedelta(seconds=COOLDOWN / 2)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "counting"
    assert len(auto_kit.started()) == 1
    auto_kit.moment += timedelta(seconds=COOLDOWN)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "queued"
    assert len(auto_kit.started()) == 2


def test_a_failure_does_not_loop_and_the_next_attempt_comes_after_n_more_examples(auto_kit, monkeypatch):
    auto_kit.ready(every=5)
    calls = []
    monkeypatch.setattr(auto_learn, "submit_learn", partial(refuse, calls))
    auto_kit.label(5)
    result = auto_kit.auto().check(auto_kit.pid, TYPE)
    assert (result.state, result.reason) == ("error", "not_enough_examples") and calls == ["auto"]
    auto_kit.label(4)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "error"
    assert len(calls) == 1
    auto_kit.label(1)
    assert auto_kit.auto().check(auto_kit.pid, TYPE).state == "error"
    assert len(calls) == 2


def refuse(calls, *args, origin, **kwargs):
    calls.append(origin)
    raise NotEnoughExamples(1, 2, 2)


def test_the_state_never_starts_anything(auto_kit):
    auto_kit.ready(every=5)
    auto_kit.label(12)
    assert states(auto_kit).state == "counting" and states(auto_kit).count == 12
    assert auto_kit.started() == []


def test_an_unknown_project_is_refused(auto_kit):
    with pytest.raises(ProjectNotFound):
        auto_kit.auto().check("p9999", TYPE)
