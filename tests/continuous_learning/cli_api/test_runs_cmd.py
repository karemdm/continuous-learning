import pytest

from continuous_learning.cli import build_parser
from continuous_learning.cli_api.runs_cmd import delete_runs, deleted_text, list_runs, list_text, size_text


class FakeTransport:
    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None):
        if path == "/api/projects/p1":
            return {"types": ["classification", "detection"]}
        self.calls.append((method, path))
        return {}


def parse(*options):
    return build_parser().parse_args(["runs", "--project", "p1", "--type", "detection", *options])


def test_the_runs_are_listed_and_deleted_one_or_all_through_the_api():
    transport = FakeTransport()
    list_runs(transport, parse())
    delete_runs(transport, parse("--delete", "j0007"))
    delete_runs(transport, parse("--delete-stopped"))
    base = "/api/projects/p1/types/detection/runs"
    assert transport.calls == [
        ("GET", f"{base}?limit=200"),
        ("DELETE", f"{base}/j0007"),
        ("DELETE", f"{base}/stopped"),
    ]


def test_one_run_and_all_of_them_cannot_be_asked_together(capsys):
    with pytest.raises(SystemExit):
        parse("--delete", "j0007", "--delete-stopped")
    assert "not allowed with" in capsys.readouterr().err


def test_the_list_names_the_files_a_stopped_run_keeps():
    runs = [
        {"seq": 2, "job": "j0002", "state": "cancelled", "started": None, "kept_bytes": 3 * 1024 * 1024},
        {"seq": 1, "job": "j0001", "state": "done", "model": 1, "started": None},
    ]
    text = list_text({"runs": runs, "total": 3})
    assert "canceled" in text and "3.0 MB" in text and "m1" in text and text.endswith("... and 1 older")
    assert list_text({"runs": [], "total": 0}) == "No runs."


def test_the_delete_says_what_it_freed():
    assert deleted_text({"removed": 1, "freed": 300}) == "Deleted 1 run, 300 bytes freed."
    assert deleted_text({"removed": 2, "freed": 2048}) == "Deleted 2 runs, 2.0 KB freed."
    assert size_text(5 * 1024**3) == "5.0 GB"


def test_a_stopped_run_that_can_go_on_is_listed_as_paused():
    runs = [{"seq": 1, "job": "j0001", "state": "cancelled", "resumable": True, "started": None}]
    assert "paused" in list_text({"runs": runs, "total": 1})
