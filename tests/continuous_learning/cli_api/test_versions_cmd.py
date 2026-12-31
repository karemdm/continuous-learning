import pytest

from continuous_learning.cli import build_parser
from continuous_learning.cli_api.runner import local_time
from continuous_learning.cli_api.versions_cmd import (
    current_text,
    list_versions,
    make_current,
    run,
    start_suggest,
    version_cells,
    versions_text,
)


class FakeTransport:
    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None):
        if path == "/api/projects/p1":
            return {"types": ["classification", "detection"]}
        self.calls.append((method, path, body))
        return {"models": []}


def test_help_names_the_options(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["versions", "--help"])
    assert "--type" in capsys.readouterr().out


def test_no_wait_without_current_is_refused_with_the_exit_code_of_a_wrong_option(capsys):
    args = build_parser().parse_args(["versions", "--project", "p1", "--no-wait"])
    assert run(args) == 2
    assert "--no-wait needs --current" in capsys.readouterr().err


@pytest.mark.parametrize(
    "command",
    [
        ["versions", "--current"],
        ["measure", "--model"],
        ["export", "out", "--model"],
    ],
)
def test_a_version_number_below_1_is_refused_by_the_parser(capsys, command):
    for bad in ("0", "-1", "x"):
        with pytest.raises(SystemExit) as stopped:
            build_parser().parse_args([command[0], "--project", "p1", *command[1:], bad])
        assert stopped.value.code == 2
        assert "a whole number of 1 or more" in capsys.readouterr().err


def test_the_versions_of_a_type_are_asked_to_the_api():
    args = build_parser().parse_args(["versions", "--project", "p1", "--type", "detection"])
    transport = FakeTransport()
    assert list_versions(transport, args) == {"models": []}
    assert transport.calls == [("GET", "/api/projects/p1/types/detection/models", None)]


def test_each_version_is_one_line_with_its_measure_and_the_current_one_marked():
    measured = {"status": "measured", "n": 24, "macro_f1": {"value": 0.912, "low": 0.86, "high": 0.94}}
    boxes = {
        "status": "measured",
        "n": {"images": 9, "instances": 20},
        "map50": {"value": 0.5, "low": 0.4, "high": 0.6},
    }
    day, before = "2026-12-16T10:00:00+00:00", "2026-12-15T10:00:00+00:00"
    result = {
        "models": [
            {"number": 3, "family": "cls", "created": day, "measure": measured},
            {"number": 2, "family": "det-matching-ntt", "created": before, "measure": boxes},
            {"number": 1, "model_files_missing": True},
        ],
        "current": 1,
    }
    newer, older = local_time(day), local_time(before)
    assert versions_text(result).splitlines() == [
        "Version  Family            Created           Measure",
        f"m3       cls               {newer}  macro-F1 0.91 (0.86-0.94), n 24",
        f"m2       det-matching-ntt  {older}  mAP50 0.50 (0.40-0.60), n 9",
        "m1       -                 -                 not measured  current  without model files",
    ]
    assert versions_text({"models": [], "current": None}) == "No versions."


def test_the_newest_version_is_marked_current_while_none_is_pinned():
    models = [{"number": 2, "family": "det"}, {"number": 1, "family": "det"}]
    free = versions_text({"models": models, "current": None, "suggesting": 2}).splitlines()
    assert free[1].endswith("not measured  current (newest, not pinned)")
    assert free[2].endswith("not measured")
    pinned = versions_text({"models": models, "current": 1, "suggesting": 1}).splitlines()
    assert pinned[1].endswith("not measured") and pinned[2].endswith("not measured  current")


def test_an_anomaly_version_shows_its_auroc_and_the_images_it_was_measured_on():
    estimate = {"value": 0.97, "low": 0.9, "high": 1.0}
    measure = {"status": "measured", "auroc": estimate, "normal": 12, "abnormal": 8}
    cells = version_cells({"number": 1, "family": "ad", "created": None, "measure": measure}, None)
    assert cells == ("m1", "ad", "-", "AUROC 0.97 (0.90-1.00), n 12 Normal, 8 abnormal")


def test_a_version_with_several_classes_per_image_shows_its_micro_f1_without_an_interval():
    measure = {"status": "measured", "multi_label": True, "n": 96, "micro_f1": 0.987, "macro_f1": 0.95}
    cells = version_cells({"number": 1, "family": "cls", "created": None, "measure": measure}, None)
    assert cells == ("m1", "cls", "-", "micro-F1 0.99, n 96")


class JobTransport:
    """Answers the current and predict routes with a queued job and the job route with that job, done."""

    def __init__(self, job):
        self.job = job
        self.calls = []
        self.current = None

    def call(self, method, path, body=None):
        if path == "/api/projects/p1":
            return {"types": ["classification"]}
        if method == "GET" and path.endswith("/models/current"):
            return {"current": self.current}
        self.calls.append((method, path, body))
        if path.startswith("/api/jobs/"):
            return {**self.job, "state": "done"} if self.job else {}
        if path.endswith("/predict"):
            return self.job
        return {"current": 2, "job": self.job}


def test_current_makes_a_version_current_and_follows_the_job_that_writes_its_suggestions():
    args = build_parser().parse_args(
        ["versions", "--project", "p1", "--type", "classification", "--current", "2"]
    )
    job = {"id": "j1", "kind": "ml_apply_model", "state": "queued"}
    transport = JobTransport(job)
    result = make_current(transport, args)
    assert transport.calls[0] == ("POST", "/api/projects/p1/types/classification/models/2/current", {})
    assert transport.calls[1][1] == "/api/jobs/j1" and result["state"] == "done"
    assert (
        make_current(
            JobTransport(job),
            build_parser().parse_args(
                ["versions", "--project", "p1", "--type", "classification", "--current", "2", "--no-wait"]
            ),
        )
        == job
    )


def test_current_without_a_job_says_which_version_is_current():
    args = build_parser().parse_args(
        ["versions", "--project", "p1", "--type", "classification", "--current", "2"]
    )
    assert current_text(make_current(JobTransport(None), args)) == "m2 is current."


def test_the_version_that_is_already_current_is_left_alone():
    args = build_parser().parse_args(
        ["versions", "--project", "p1", "--type", "classification", "--current", "2"]
    )
    transport = JobTransport({"id": "j1", "kind": "ml_apply_model", "state": "queued"})
    transport.current = 2
    assert current_text(make_current(transport, args)) == "m2 is already current."
    assert transport.calls == []  # no POST: no job queued


def test_suggest_runs_the_current_version_on_the_unlabeled_images():
    args = build_parser().parse_args(
        ["suggest", "--project", "p1", "--type", "classification", "--device", "cpu"]
    )
    job = {"id": "j7", "kind": "ml_predict", "state": "queued"}
    transport = JobTransport(job)
    assert start_suggest(transport, args)["state"] == "done"
    assert transport.calls[0] == ("POST", "/api/projects/p1/types/classification/predict", {"device": "cpu"})
