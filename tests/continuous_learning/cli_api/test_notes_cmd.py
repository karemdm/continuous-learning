import pytest

from continuous_learning.cli import build_parser, main
from continuous_learning.cli_api.notes_cmd import list_notes, notes_text


class FakeTransport:
    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None):
        if path == "/api/projects/p1":
            return {"types": ["detection", "classification"]}
        self.calls.append((method, path, body))
        return {"notes": [], "open": 0}


def test_help_names_the_options(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["notes", "list", "--help"])
    out = capsys.readouterr().out
    assert "--state" in out and "--task" in out and "--job" in out


def test_the_open_notes_of_a_type_are_asked_by_default():
    args = build_parser().parse_args(["notes", "list", "--project", "p1", "--type", "detection"])
    transport = FakeTransport()
    assert list_notes(transport, args) == {"notes": [], "open": 0}
    assert transport.calls == [("GET", "/api/projects/p1/types/detection/notes?state=open", None)]


def test_a_task_and_a_job_narrow_the_list():
    argv = [
        "notes",
        "list",
        "--project",
        "p1",
        "--type",
        "classification",
        "--state",
        "all",
        "--task",
        "2",
        "--job",
        "3",
    ]
    transport = FakeTransport()
    list_notes(transport, build_parser().parse_args(argv))
    assert transport.calls[0][1] == "/api/projects/p1/types/classification/notes?state=all&task=2&job=3"


def test_a_job_without_its_task_is_refused_as_a_wrong_option(capsys):
    assert main(["notes", "list", "--project", "p1", "--job", "3"]) == 2
    assert "--job needs --task" in capsys.readouterr().err


def test_no_action_lists_and_asks_for_the_project(capsys):
    assert build_parser().parse_args(["notes"]).action == "list"
    assert main(["notes"]) == 2
    assert "--project" in capsys.readouterr().err


def test_each_note_is_one_line():
    result = {
        "notes": [
            {"id": 1, "name": "a.jpg", "shape": "b2", "resolved": None, "text": "unsure"},
            {"id": 2, "image": "abc", "shape": None, "resolved": "t", "text": "blurry"},
        ]
    }
    assert notes_text(result).splitlines() == [
        "ID  Image       State     Text",
        "#1  a.jpg [b2]  open      unsure",
        "#2  abc         resolved  blurry",
    ]
    assert notes_text({"notes": []}) == "No notes."
