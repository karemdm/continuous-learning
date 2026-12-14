import argparse
import json

import pytest

from continuous_learning.cli_api.runner import common_options, fail, port_option, run_command
from continuous_learning.cli_api.transport import ApiError
from continuous_learning.core.config import ENV_HOME, ENV_PORT


def test_port_option_accepts_a_port_and_refuses_the_rest():
    assert port_option("8091") == 8091
    for bad in ("80", "x", "70000"):
        with pytest.raises(argparse.ArgumentTypeError):
            port_option(bad)


def test_common_options_default_to_plain_text_and_the_settings_port():
    args = argparse.ArgumentParser(parents=[common_options()]).parse_args([])
    assert (args.json, args.port) == (False, None)


def test_fail_prints_the_code_the_text_and_the_values_as_json(capsys):
    assert fail(ApiError(404, "project_not_found", "Not here", {"id": "p1"}), "en", True) == 1
    assert json.loads(capsys.readouterr().err) == {
        "error": {"code": "project_not_found", "detail": "Not here", "params": {"id": "p1"}}
    }


def test_run_command_prints_the_formatted_result_and_returns_0(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(ENV_HOME, str(tmp_path / "home"))
    monkeypatch.setenv(ENV_PORT, "18392")
    args = argparse.Namespace(json=False, port=None)
    assert run_command(args, lambda transport, options: {"n": 1}, lambda result: f"n={result['n']}") == 0
    assert capsys.readouterr().out.strip() == "n=1"
