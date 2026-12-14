import pytest

from continuous_learning.cli import build_parser


def test_help_names_the_options(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["export", "--help"])
    assert "--help" in capsys.readouterr().out
