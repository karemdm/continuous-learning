import runpy
import sys

import pytest

from continuous_learning import __version__
from continuous_learning.cli import build_parser, main


def test_version_flag_prints_the_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_main_without_arguments_succeeds():
    assert main([]) == 0


def test_unknown_option_is_rejected(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--nope"])
    assert exit_info.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_parser_program_name():
    assert build_parser().prog == "continuous-learning"


def test_python_dash_m_runs_the_command_line(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["continuous-learning", "--version"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("continuous_learning", run_name="__main__")
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out
