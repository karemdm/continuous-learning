import pytest

from continuous_learning.cli import build_parser
from continuous_learning.cli_api.versions_cmd import (
    current_text,
    list_versions,
    make_current,
    start_suggest,
    versions_text,
)


class FakeTransport:
    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        return {"models": []}


def test_help_names_the_options(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["versions", "--help"])
    assert "--type" in capsys.readouterr().out


def test_the_versions_of_a_type_are_asked_to_the_api():
    args = build_parser().parse_args(["versions", "--project", "p1", "--type", "detection"])
    transport = FakeTransport()
    assert list_versions(transport, args) == {"models": []}
    assert transport.calls == [("GET", "/api/projects/p1/types/detection/models", None)]


def test_each_version_is_one_line_with_the_current_one_marked():
    result = {
        "models": [
            {"number": 2, "family": "det-matching-ntt", "created": "2026-12-15T10:00:00+00:00"},
            {"number": 1},
        ],
        "current": 1,
    }
    assert versions_text(result).splitlines() == [
        "m2  det-matching-ntt  2026-12-15T10:00:00+00:00",
        "m1  -  -  current",
    ]
    assert versions_text({"models": [], "current": None}) == "No versions."


class JobTransport:
    """Answers the current and predict routes with a queued job and the job route with that job, done."""

    def __init__(self, job):
        self.job = job
        self.calls = []

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        if path.startswith("/api/jobs/"):
            return {**self.job, "state": "done"} if self.job else {}
        if path.endswith("/predict"):
            return self.job
        return {"current": 2, "job": self.job}


def test_current_makes_a_version_current_and_follows_the_job_that_writes_its_suggestions():
    args = build_parser().parse_args(["versions", "--project", "p1", "--current", "2"])
    job = {"id": "j1", "kind": "ml_apply_model", "state": "queued"}
    transport = JobTransport(job)
    result = make_current(transport, args)
    assert transport.calls[0] == ("POST", "/api/projects/p1/types/classification/models/2/current", {})
    assert transport.calls[1][1] == "/api/jobs/j1" and result["state"] == "done"
    assert (
        make_current(
            JobTransport(job),
            build_parser().parse_args(["versions", "--project", "p1", "--current", "2", "--no-wait"]),
        )
        == job
    )


def test_current_without_a_job_says_which_version_is_current():
    args = build_parser().parse_args(["versions", "--project", "p1", "--current", "2"])
    assert current_text(make_current(JobTransport(None), args)) == "m2 is current."


def test_suggest_runs_the_current_version_on_the_unlabeled_images():
    args = build_parser().parse_args(["suggest", "--project", "p1", "--device", "cpu"])
    job = {"id": "j7", "kind": "ml_predict", "state": "queued"}
    transport = JobTransport(job)
    assert start_suggest(transport, args)["state"] == "done"
    assert transport.calls[0] == ("POST", "/api/projects/p1/types/classification/predict", {"device": "cpu"})
