import pytest

from continuous_learning.archive.jobs import EXPORT_PROJECT, IMPORT_PROJECT
from continuous_learning.cli import build_parser, main
from continuous_learning.cli_api import jobs_cmd
from continuous_learning.cli_api.jobs_cmd import (
    KINDS,
    MAX_LIMIT,
    cancel_job,
    cancel_text,
    clear_jobs,
    clear_text,
    job_text,
    list_jobs,
    list_text,
    pause_job,
    pause_text,
    resume_job,
    wait_job,
)
from continuous_learning.cli_api.runner import local_time
from continuous_learning.cli_api.transport import InProcessTransport
from continuous_learning.core.errors_projects import JobNeedsServer
from continuous_learning.data.importing.jobs import IMPORT_IMAGES
from continuous_learning.ml.core.train_run import TRAIN
from continuous_learning.ml.curation.map_job import MAP_JOB
from continuous_learning.ml.learning.learn import LEARN
from continuous_learning.web.api.system.jobs_api import LIMIT_MAX


class FakeTransport:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def call(self, method, path, body=None):
        self.calls.append((method, path))
        return self.answers.pop(0)


class FakeInProcess(FakeTransport, InProcessTransport):  # a command that runs the app inside itself
    pass


def job(job_id, state, **extra):
    return {
        "id": job_id,
        "kind": "import_images",
        "project": "p0001",
        "state": state,
        "created": "2026-12-15T10:00:00+00:00",
        "progress": {"done": 3, "total": 9},
        **extra,
    }


def test_list_sends_the_filters_and_the_limit():
    args = build_parser().parse_args(
        ["jobs", "list", "--project", "p1", "--state", "waiting", "--state", "done", "--kind", "ml_train"]
    )
    transport = FakeTransport([{}, {"jobs": [], "total": 0}])
    list_jobs(transport, args)
    assert transport.calls == [
        ("GET", "/api/projects/p1"),
        ("GET", "/api/jobs?limit=20&project=p1&state=queued&state=done&kind=ml_train"),
    ]


def test_list_takes_the_state_words_it_prints_and_the_api_names():
    args = build_parser().parse_args(
        ["jobs", "list", "--state", "waiting", "--state", "cancelled", "--state", "paused"]
    )
    assert args.state == ["waiting", "canceled", "paused"]
    transport = FakeTransport([{"jobs": [], "total": 0}])
    list_jobs(transport, args)
    assert transport.calls == [("GET", "/api/jobs?limit=20&state=queued&state=cancelled")]


def test_list_tells_a_paused_job_from_a_canceled_one():
    paused, canceled = job("j0002", "cancelled", resumable=True), job("j0001", "cancelled", resumable=False)
    args = build_parser().parse_args(["jobs", "list", "--state", "paused", "--limit", "1"])
    transport = FakeTransport([{"jobs": [paused, canceled, paused], "total": 4}])
    answer = list_jobs(transport, args)
    assert transport.calls == [("GET", "/api/jobs?limit=500&state=cancelled")]
    assert answer == {"jobs": [paused], "total": 3}  # one past the page of the API may be paused too


def test_list_tells_an_interrupted_job_from_a_failed_one():
    interrupted = job("j0002", "failed", resumable=True, error_code="interrupted")
    failed = job("j0001", "failed", resumable=False, error_code="interrupted")
    args = build_parser().parse_args(["jobs", "list", "--state", "interrupted"])
    transport = FakeTransport([{"jobs": [interrupted, failed], "total": 2}])
    assert list_jobs(transport, args) == {"jobs": [interrupted], "total": 1}
    assert transport.calls == [("GET", "/api/jobs?limit=500&state=failed")]


@pytest.mark.parametrize(
    "argv",
    [["jobs", "--port", "8126"], ["jobs", "--port", "8126", "list"], ["jobs", "list", "--port", "8126"]],
)
def test_jobs_alone_lists_and_takes_the_server_options_before_or_after_the_action(argv):
    args = build_parser().parse_args(argv)
    assert (args.action, args.port, args.limit, args.project) == ("list", 8126, 20, None)


@pytest.mark.parametrize(("option", "listed"), [("--state", "running"), ("--kind", "ml_train")])
def test_an_unknown_state_or_kind_is_refused_with_the_valid_ones(capsys, option, listed):
    with pytest.raises(SystemExit) as stopped:
        build_parser().parse_args(["jobs", "list", option, "lost"])
    assert stopped.value.code == 2 and listed in capsys.readouterr().err


def test_every_kind_the_app_queues_can_be_listed():
    assert {TRAIN, LEARN, IMPORT_IMAGES, EXPORT_PROJECT, MAP_JOB} <= set(KINDS)
    assert all("." not in kind for kind in KINDS)


def test_each_job_is_one_line_and_a_cut_list_says_how_many_more():
    made = job("j0003", "done", project=None, kind=IMPORT_PROJECT, result={"project": "p0004"})
    listed = [job("j0002", "running"), job("j0001", "failed", project=None), made]
    when = local_time("2026-12-15T10:00:00+00:00")
    lines = list_text({"jobs": listed, "total": 6}).splitlines()
    assert lines[:3] == [
        "ID     Project  State    Created           Activity",
        f"j0002  p0001    running  {when}  Importing images: 3 of 9",
        f"j0001  -        failed   {when}  Importing images",
    ]
    assert lines[3].startswith("j0003  p0004    done")  # an archive import names the project it made
    assert lines[4] == "... and 3 more (use --limit)"
    assert list_text({"jobs": [], "total": 0}) == "No jobs."


def test_pause_asks_the_api_and_says_whether_resume_goes_on_or_starts_again():
    args = build_parser().parse_args(["jobs", "pause", "j0007"])
    transport = FakeTransport([{**job("j0007", "running"), "pausable": True}])
    result = pause_job(transport, args)
    assert transport.calls == [("POST", "/api/jobs/j0007/cancel")]
    assert pause_text(result).splitlines()[1:] == [
        "It stops at its next check.",
        "jobs resume j0007 goes on from what it kept.",
    ]
    progress = {"done": 3, "total": 12, "unit": "batches"}
    training = {**job("j0007", "running"), "pausable": True, "progress": progress}
    assert pause_text({"job": training}).endswith(
        "jobs resume j0007 goes on from the last complete epoch: the epoch under way starts again."
    )
    paused = pause_text({"job": {**job("j0007", "cancelled"), "resumable": True, "pausable": True}})
    assert ": paused" in paused
    stopped = pause_text({"job": job("j0007", "cancelled")})
    assert ": canceled" in stopped and stopped.endswith("running it again starts from the beginning.")


def test_cancel_stops_a_learning_and_deletes_its_run_as_the_app_does():
    args = build_parser().parse_args(["jobs", "cancel", "j0007"])
    learning = {**job("j0007", "running"), "kind": "ml_train", "params": {"type": "detection"}}
    transport = FakeTransport(
        [learning, {**learning, "state": "running"}, {**learning, "state": "cancelled"}, {"deleted": 1}]
    )
    result = cancel_job(transport, args)
    assert result["deleted"] and result["job"]["state"] == "cancelled"
    assert transport.calls[-1] == ("DELETE", "/api/projects/p0001/types/detection/runs/j0007")
    assert cancel_text(result).splitlines()[-1] == "Its run was deleted: it cannot be resumed."
    other = FakeTransport([job("j0008", "running"), job("j0008", "running")])
    kept = cancel_job(other, build_parser().parse_args(["jobs", "cancel", "j0008"]))
    assert not kept["deleted"] and len(other.calls) == 2
    assert cancel_text(kept).endswith("It stops at its next check.")


def test_cancel_keeps_the_run_of_a_learning_that_ended_before_it_was_canceled():
    learning = {**job("j0007", "running"), "kind": "ml_train", "params": {"type": "detection"}}
    transport = FakeTransport([learning, learning, {**learning, "state": "done"}])
    result = cancel_job(transport, build_parser().parse_args(["jobs", "cancel", "j0007"]))
    assert not result["deleted"] and len(transport.calls) == 3
    assert "its run stays" in cancel_text(result)


def test_flags_of_the_list_work_without_the_word_list():
    args = build_parser().parse_args(["jobs", "--state", "paused", "--project", "p0007", "--limit", "5"])
    assert (args.action, args.state, args.project, args.limit) == ("list", ["paused"], "p0007", 5)
    assert build_parser().parse_args(["jobs", "--kind", "ml_train"]).kind == ["ml_train"]


def test_resume_asks_the_api_then_follows_the_job_unless_told_not_to(capsys):
    transport = FakeTransport([job("j0007", "queued"), job("j0007", "done")])
    assert resume_job(transport, build_parser().parse_args(["jobs", "resume", "j0007"]))["state"] == "done"
    assert transport.calls == [("POST", "/api/jobs/j0007/resume"), ("GET", "/api/jobs/j0007")]
    transport = FakeTransport([job("j0007", "queued")])
    args = build_parser().parse_args(["jobs", "resume", "j0007", "--no-wait"])
    assert resume_job(transport, args)["state"] == "queued" and len(transport.calls) == 1


def test_wait_follows_the_job_until_it_ends(capsys):
    args = build_parser().parse_args(["jobs", "wait", "j0007"])
    transport = FakeTransport([job("j0007", "queued"), job("j0007", "done")])
    assert wait_job(transport, args)["state"] == "done"
    assert transport.calls == [("GET", "/api/jobs/j0007")] * 2


def test_without_a_server_wait_refuses_a_job_that_waits_for_the_server_instead_of_never_ending():
    args = build_parser().parse_args(["jobs", "wait", "j0007"])
    with pytest.raises(JobNeedsServer) as info:
        wait_job(FakeInProcess([job("j0007", "queued")]), args)
    assert info.value.params == {"job": "j0007"}
    transport = FakeInProcess([job("j0007", "done"), job("j0007", "done")])
    assert wait_job(transport, args)["state"] == "done"  # an ended job is only shown


def test_clear_takes_the_finished_jobs_of_a_project_or_of_all():
    transport = FakeTransport([{}, {"removed": ["j0001"]}, {"removed": []}])
    clear_jobs(transport, build_parser().parse_args(["jobs", "clear", "--project", "p1"]))
    clear_jobs(transport, build_parser().parse_args(["jobs", "clear"]))
    assert transport.calls == [
        ("GET", "/api/projects/p1"),  # an unknown project fails here, not as "Cleared 0"
        ("DELETE", "/api/jobs?project=p1"),
        ("DELETE", "/api/jobs"),
    ]
    assert clear_text({"removed": ["j0001"]}) == "Cleared 1 finished job."
    assert clear_text({"removed": []}) == "Cleared 0 finished jobs."


@pytest.mark.parametrize(
    ("argv", "action", "formatter"),
    [
        (["jobs", "list"], list_jobs, list_text),
        (["jobs", "pause", "j0007"], pause_job, pause_text),
        (["jobs", "cancel", "j0007"], cancel_job, cancel_text),
        (["jobs", "resume", "j0007"], resume_job, job_text),
        (["jobs", "wait", "j0007"], wait_job, job_text),
        (["jobs", "clear"], clear_jobs, clear_text),
    ],
)
def test_each_action_runs_its_request_and_its_text(monkeypatch, argv, action, formatter):
    chosen = []
    monkeypatch.setattr(jobs_cmd, "run_command", lambda args, run, text: chosen.append((run, text)) or 0)
    assert main(argv) == 0
    assert chosen == [(action, formatter)]


@pytest.mark.parametrize("value", ["0", "-3", "501", "many"])
def test_a_limit_out_of_range_is_refused_by_the_parser_with_the_range(value, capsys):
    with pytest.raises(SystemExit) as stopped:
        build_parser().parse_args(["jobs", "list", "--limit", value])
    assert stopped.value.code == 2
    assert "a whole number from 1 to 500" in capsys.readouterr().err


def test_the_largest_limit_is_the_one_of_the_api():
    assert MAX_LIMIT == LIMIT_MAX
