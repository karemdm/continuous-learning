from types import SimpleNamespace

import pytest

from continuous_learning.cli import build_parser, main
from continuous_learning.cli_api import trash_cmd
from continuous_learning.cli_api.runner import local_time
from continuous_learning.cli_api.transport import ApiError
from continuous_learning.cli_api.trash_cmd import (
    list_text,
    list_trash,
    purge_copy,
    purge_text,
    restore_copy,
    restore_text,
)


class FakeTransport:
    def __init__(self, answer=None):
        self.answer = answer
        self.calls = []

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        return self.answer


COPY = "p0002-20261215T100000000000"


def test_each_action_asks_its_route():
    transport = FakeTransport({"projects": []})
    list_trash(transport, build_parser().parse_args(["trash", "list"]))
    restore_copy(transport, build_parser().parse_args(["trash", "restore", COPY]))
    purged = purge_copy(transport, build_parser().parse_args(["trash", "purge", COPY]))
    assert purged == {"id": COPY, "purged": True}
    purge_copy(transport, build_parser().parse_args(["trash", "purge", "--all"]))
    restore_copy(transport, build_parser().parse_args(["trash", "restore", COPY, "--name", "Flowers (2)"]))
    assert transport.calls == [
        ("GET", "/api/trash", None),
        ("POST", f"/api/trash/{COPY}/restore", {}),
        ("DELETE", f"/api/trash/{COPY}", None),
        ("POST", "/api/storage/trash/clear", {}),
        ("POST", f"/api/trash/{COPY}/restore", {"name": "Flowers (2)"}),
    ]


class RefusingTransport:
    def call(self, method, path, body=None):
        raise ApiError(409, "name_taken", "The name is in use.")


def test_a_name_in_use_says_how_to_restore_under_another_name(monkeypatch):
    monkeypatch.setattr(trash_cmd, "load_settings", lambda: SimpleNamespace(language="en"))
    parser = build_parser()
    with pytest.raises(ApiError, match="run again with --name"):
        restore_copy(RefusingTransport(), parser.parse_args(["trash", "restore", COPY]))
    with pytest.raises(ApiError) as other:  # already given a name: nothing to add
        restore_copy(RefusingTransport(), parser.parse_args(["trash", "restore", COPY, "--name", "X"]))
    assert str(other.value) == "The name is in use."


def test_purge_needs_one_copy_or_all(capsys):
    for argv in (["trash", "purge"], ["trash", "purge", COPY, "--all"]):
        with pytest.raises(SystemExit):
            build_parser().parse_args(argv)


def test_the_texts():
    item = {"id": COPY, "project_id": "p0002", "name": "Flowers", "deleted_at": "2026-12-15T10:00:00Z"}
    lines = list_text({"projects": [item]}).splitlines()
    assert lines[0].split() == ["ID", "Project", "Name", "Deleted"]
    assert lines[1].split() == [COPY, "p0002", "Flowers", *local_time("2026-12-15T10:00:00Z").split()]
    assert list_text({"projects": []}) == "The trash is empty."
    assert restore_text({"id": "p0002", "name": "Flowers"}) == "Restored p0002  Flowers"
    assert purge_text({"id": COPY, "purged": True}) == "Deleted for good."
    assert purge_text({"kind": "trash"}) == "Trash emptied."


@pytest.mark.parametrize(
    ("argv", "action", "formatter"),
    [
        (["trash", "list"], list_trash, list_text),
        (["trash", "restore", COPY], restore_copy, restore_text),
        (["trash", "purge", "--all"], purge_copy, purge_text),
        (["trash"], list_trash, list_text),
    ],
)
def test_each_action_runs_its_request_and_its_text(monkeypatch, argv, action, formatter):
    chosen = []
    monkeypatch.setattr(trash_cmd, "run_command", lambda args, run, text: chosen.append((run, text)) or 0)
    assert main(argv) == 0
    assert chosen == [(action, formatter)]
