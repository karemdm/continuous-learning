import pytest

from continuous_learning.cli import build_parser
from continuous_learning.cli_api.versions_cmd import list_versions, versions_text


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
        "v2  det-matching-ntt  2026-12-15T10:00:00+00:00",
        "v1  -  -  current",
    ]
    assert versions_text({"models": [], "current": None}) == "No versions."
