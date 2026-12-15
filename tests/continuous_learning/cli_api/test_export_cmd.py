import pytest

from continuous_learning.cli import build_parser
from continuous_learning.cli_api.export_cmd import export_project


def test_help_names_the_options(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["export", "--help"])
    assert "--help" in capsys.readouterr().out


class FakeTransport:
    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        return {"id": "j1"}


@pytest.mark.parametrize(("extra", "expected"), [([], False), (["--reference"], True)])
def test_reference_option_reaches_the_request(tmp_path, extra, expected):
    args = build_parser().parse_args(
        ["export", "--project", "p1", "--no-wait", "--format", "coco", *extra, str(tmp_path / "out")]
    )
    transport = FakeTransport()
    export_project(transport, args)
    assert transport.calls[0][2]["reference"] is expected
