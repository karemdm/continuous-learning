import pytest

from continuous_learning.cli import build_parser
from continuous_learning.cli_api.export_cmd import export_project, export_text
from continuous_learning.cli_api.results_cmd import results_text
from continuous_learning.cli_api.transport import ApiError

DONE = {
    "id": "j1",
    "kind": "import_images",
    "state": "done",
    "progress": {},
    "result": {"task": {"id": 7}, "model": 4},
}


class Transport:
    def __init__(self, refuse_predict=False, current=None, refuse_export=False):
        self.calls = []
        self.refuse_predict = refuse_predict
        self.current = current
        self.refuse_export = refuse_export

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        if method == "GET" and path.startswith("/api/jobs/"):
            return DONE
        if method == "GET" and path.endswith("/models/current"):
            return {"current": self.current}
        if method == "GET":
            return {"types": ["classification"]}
        if path.endswith("/export/results") and self.refuse_export:
            raise ApiError(422, "no_results_to_export", "none")
        if path.endswith("/predict") and self.refuse_predict:
            raise ApiError(409, "model_not_predictable", "learn again")
        if path.endswith("/current"):
            return {"current": 4, "job": {"id": "j2"}}
        return {"id": "j1", "state": "queued"}


def parse(tmp_path, *extra):
    return build_parser().parse_args(
        ["export", "--project", "p1", "--no-wait", *extra, str(tmp_path / "out")]
    )


def test_results_go_to_their_route_with_the_task_and_the_tag(tmp_path):
    transport = Transport()
    export_project(transport, parse(tmp_path, "--results", "--task", "2", "--tag", "night"))
    body = {"folder": str((tmp_path / "out").resolve()), "type": "classification", "task": 2, "tag": "night"}
    assert transport.calls[-1] == ("POST", "/api/projects/p1/export/results", body)


@pytest.mark.parametrize("refuse", [False, True])
def test_run_on_imports_answers_and_exports_the_new_task(tmp_path, refuse, monkeypatch):
    monkeypatch.setattr("continuous_learning.cli_api.jobs.POLL_SECONDS", 0)
    (tmp_path / "new").mkdir()
    transport = Transport(refuse_predict=refuse)
    export_project(transport, parse(tmp_path, "--type", "classification", "--run-on", str(tmp_path / "new")))
    posts = [path for method, path, _ in transport.calls if method == "POST"]
    assert posts[0] == "/api/projects/p1/images/import-folder"
    base = "/api/projects/p1/types/classification"
    middle = [f"{base}/predict", f"{base}/learn"] if refuse else [f"{base}/predict"]
    assert posts[1:-1] == middle and posts[-1] == "/api/projects/p1/export/results"
    assert transport.calls[-1][2]["task"] == 7


def test_run_on_with_a_learn_round_puts_the_current_version_back(tmp_path, monkeypatch):
    monkeypatch.setattr("continuous_learning.cli_api.jobs.POLL_SECONDS", 0)
    (tmp_path / "new").mkdir()
    transport = Transport(refuse_predict=True, current=2)
    export_project(transport, parse(tmp_path, "--type", "classification", "--run-on", str(tmp_path / "new")))
    posts = [path for method, path, _ in transport.calls if method == "POST"]
    base = "/api/projects/p1/types/classification"
    export = "/api/projects/p1/export/results"
    assert posts[1:] == [
        f"{base}/predict",
        f"{base}/learn",
        f"{base}/models/4/current",
        export,
        f"{base}/models/2/current",
    ]
    assert any(method == "GET" and path == "/api/jobs/j1" for method, path, _ in transport.calls[-4:])


def test_run_on_puts_the_current_version_back_when_the_export_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr("continuous_learning.cli_api.jobs.POLL_SECONDS", 0)
    (tmp_path / "new").mkdir()
    transport = Transport(refuse_predict=True, current=2, refuse_export=True)
    with pytest.raises(ApiError):
        export_project(
            transport, parse(tmp_path, "--type", "classification", "--run-on", str(tmp_path / "new"))
        )
    posts = [path for method, path, _ in transport.calls if method == "POST"]
    assert posts[-1] == "/api/projects/p1/types/classification/models/2/current"


def test_run_on_in_the_live_loop_makes_no_version_current(tmp_path, monkeypatch):
    monkeypatch.setattr("continuous_learning.cli_api.jobs.POLL_SECONDS", 0)
    (tmp_path / "new").mkdir()
    transport = Transport(refuse_predict=True)
    export_project(transport, parse(tmp_path, "--type", "classification", "--run-on", str(tmp_path / "new")))
    assert not [path for method, path, _ in transport.calls if method == "POST" and path.endswith("/current")]


def test_the_end_says_how_many_answers_were_written():
    job = {
        "id": "j1",
        "kind": "export_dataset",
        "state": "done",
        "result": {
            "layout": "results",
            "counts": {"images": 3, "without_answer": 2, "kept_to_measure_left_out": 1},
        },
    }
    assert results_text(job) == "3 answers written, 2 without an answer, 1 kept to measure left out."
    assert export_text(job).endswith("1 kept to measure left out.")
    assert "--reference" not in export_text(job)
    assert results_text({"result": {"layout": "csv"}}) == ""
