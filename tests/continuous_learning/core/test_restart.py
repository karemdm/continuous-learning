import os
import threading
from functools import partial

from continuous_learning.core.errors_projects import DiskFull
from continuous_learning.core.restart import (
    MAX_RESUMES,
    Remakes,
    Resume,
    goes_back,
    goes_on,
    ran_seconds,
    stored,
    written_at,
)

JOB = {"id": "j0001", "state": "running", "finished": None}


def remember(calls, remakes, **args):
    calls.append((args, remakes.making(), threading.get_ident()))


def refuse(**args):
    raise DiskFull("somewhere")


def crash(**args):
    raise RuntimeError("bug")


def test_a_resume_that_is_not_a_name_and_arguments_reads_as_none():
    assert Resume.from_json(None) is None and Resume.from_json({"name": 3, "args": {}}) is None
    assert Resume.from_json({"name": "x", "args": {"a": 1}}) == Resume("x", {"a": 1})
    assert Resume.from_json(Resume("x", {"a": 1}).to_json()) == Resume("x", {"a": 1})
    waiting_only = Resume("x", {}, midway=False)
    assert waiting_only.to_json() == {"name": "x", "args": {}, "midway": False}
    assert Resume.from_json(waiting_only.to_json()) == waiting_only


def test_the_resume_is_kept_in_the_queue_until_the_job_is_finished():
    resume = Resume("x", {"a": 1})
    assert stored(JOB, resume)["resume"] == {"name": "x", "args": {"a": 1}}
    assert stored({**JOB, "finished": "2026-01-01T00:00:00+00:00"}, resume)["resume"] is None
    ended = {**JOB, "finished": "2026-01-01T00:00:00+00:00", "resumable": True}  # a person may resume it
    assert stored(ended, resume)["resume"] == {"name": "x", "args": {"a": 1}}
    assert stored(JOB, None) == {**JOB, "resume": None}


def test_a_waiting_job_always_goes_back_and_a_running_one_only_until_the_limit():
    resume = Resume("x", {})
    assert goes_back(True, MAX_RESUMES, resume) and goes_back(False, MAX_RESUMES - 1, resume)
    assert not goes_back(False, MAX_RESUMES, resume)
    assert not goes_back(True, 0, None)  # a job queued without a resume never runs again by itself


def test_a_job_that_cannot_go_on_from_the_middle_goes_back_only_while_it_never_started():
    waiting_only = Resume("x", {}, midway=False)
    assert goes_back(True, 0, waiting_only) and not goes_back(False, 0, waiting_only)
    assert goes_on(Resume("x", {})) and not goes_on(waiting_only) and not goes_on(None)


def test_the_time_a_file_was_written_is_utc_to_the_second(tmp_path):
    path = tmp_path / "queue.json"
    path.write_text("{}", encoding="utf-8")
    os.utime(path, (1_767_240_000.7, 1_767_240_000.7))
    assert written_at(path) == "2026-01-01T04:00:00+00:00"
    assert written_at(tmp_path / "missing.json").endswith("+00:00")  # now


def test_a_call_runs_the_function_on_this_thread_with_the_job_marked_as_being_made_again():
    remakes = Remakes(threading.Condition())
    calls = []
    remakes.add("x", partial(remember, calls, remakes))
    assert remakes.call(Resume("x", {"a": 1}), "j0001") is None
    assert calls == [({"a": 1}, {"j0001"}, threading.get_ident())]
    assert remakes.making() == set() and remakes.claim() is None  # nothing left behind


def test_a_call_gives_the_app_error_and_swallows_any_other_failure():
    remakes = Remakes(threading.Condition())
    remakes.add("refuse", refuse)
    remakes.add("crash", crash)
    assert remakes.call(Resume("refuse", {}), "j0001").code == "disk_full"
    assert remakes.call(Resume("crash", {}), "j0001") is None
    assert remakes.call(Resume("unknown", {}), "j0001") is None and remakes.call(None, "j0001") is None


def test_the_first_submit_of_the_thread_claims_the_job_once():
    remakes = Remakes(threading.Condition())
    claims = []
    remakes.add("x", partial(claim_twice, claims, remakes))
    remakes.call(Resume("x", {}), "j0004")
    assert claims == ["j0004", None]


def claim_twice(claims, remakes):
    claims.extend([remakes.claim(), remakes.claim()])


def test_an_attempt_ran_the_seconds_between_its_start_and_its_stop():
    assert ran_seconds("2026-01-01T00:00:00+00:00", "2026-01-01T00:00:15+00:00") == 15
    assert ran_seconds(None, "2026-01-01T00:00:15+00:00") == 0  # never started
    assert ran_seconds("2026-01-01T00:01:00+00:00", "2026-01-01T00:00:15+00:00") == 0  # never negative
