import argparse

import pytest

import continuous_learning
from continuous_learning.cli_api.version_action import VersionAction


def test_the_option_prints_the_program_and_the_version_then_exits(capsys):
    parser = argparse.ArgumentParser(prog="tool")
    parser.add_argument("--version", action=VersionAction, nargs=0)
    with pytest.raises(SystemExit) as ended:
        parser.parse_args(["--version"])
    assert ended.value.code == 0
    assert capsys.readouterr().out == f"tool {continuous_learning.__version__}\n"
