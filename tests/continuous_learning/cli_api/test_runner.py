import argparse
import json
import socket
from contextlib import nullcontext
from datetime import UTC, datetime
from unittest.mock import MagicMock
from urllib.parse import unquote

import pytest

from continuous_learning.cli_api import runner
from continuous_learning.cli_api.runner import (
    add_device_option,
    add_no_wait_option,
    add_type_option,
    columns_text,
    common_options,
    fail,
    home_option,
    id_segment,
    local_time,
    port_option,
    queue_only,
    resolve_type,
    run_command,
    typed_id,
)
from continuous_learning.cli_api.transport import ApiError, InProcessTransport
from continuous_learning.core.config import ENV_HOME, ENV_PORT
from continuous_learning.core.errors_projects import TypeChoiceNeeded, TypeNotInProject, WorkspaceInUse
from continuous_learning.core.workspace import Workspace


def test_port_option_accepts_a_port_and_refuses_the_rest():
    assert port_option("8091") == 8091
    for bad in ("80", "x", "70000"):
        with pytest.raises(argparse.ArgumentTypeError):
            port_option(bad)
    with pytest.raises(argparse.ArgumentTypeError) as raised:
        port_option("1")
    assert "--port" in str(raised.value) and "CONTINUOUS_LEARNING_PORT" not in str(raised.value)


def test_common_options_default_to_plain_text_and_the_settings_port():
    args = argparse.ArgumentParser(parents=[common_options()]).parse_args([])
    assert (args.json, args.port, args.home) == (False, None, None)


def test_inherited_common_options_leave_out_what_was_not_given():
    args = argparse.ArgumentParser(parents=[common_options(inherited=True)]).parse_args(["--port", "8126"])
    assert vars(args) == {"port": 8126}


def test_the_shared_options_leave_the_type_to_the_project_the_device_to_the_server_and_wait():
    parser = argparse.ArgumentParser()
    for add in (add_type_option, add_device_option, add_no_wait_option):
        add(parser)
    assert vars(parser.parse_args([])) == {"type": None, "device": None, "no_wait": False}
    given = parser.parse_args(["--type", "anomaly", "--device", "cpu", "--no-wait"])
    assert vars(given) == {"type": "anomaly", "device": "cpu", "no_wait": True}


class ProjectOf:
    def __init__(self, types):
        self.types = types

    def call(self, method, path, body=None):
        assert (method, path) == ("GET", "/api/projects/p1")
        return {"types": self.types}


@pytest.mark.parametrize(
    ("given", "types", "expected"),
    [
        ("detection", ["classification", "detection"], "detection"),
        (None, ["anomaly"], "anomaly"),
        (None, ["segmentation", "classification"], "classification"),
    ],
)
def test_the_type_is_the_one_given_else_the_only_one_of_the_project_else_classification(
    given, types, expected
):
    args = argparse.Namespace(project="p1", type=given)
    assert resolve_type(ProjectOf(types), args) == expected
    assert args.type == expected


def test_a_type_the_project_does_not_have_is_refused_with_the_ones_it_has():
    with pytest.raises(TypeNotInProject) as raised:
        resolve_type(
            ProjectOf(["classification", "detection"]), argparse.Namespace(project="p1", type="anomaly")
        )
    assert raised.value.params == {"type": "anomaly", "available": "classification, detection"}


def test_several_types_with_no_classification_ask_to_name_one():
    with pytest.raises(TypeChoiceNeeded):
        resolve_type(ProjectOf(["segmentation", "detection"]), argparse.Namespace(project="p1", type=None))


def test_home_option_gives_an_absolute_folder_and_refuses_an_empty_one(tmp_path):
    assert home_option(str(tmp_path / "data")) == tmp_path / "data"
    assert home_option("~/data").is_absolute()
    with pytest.raises(argparse.ArgumentTypeError):
        home_option("  ")


def test_an_id_argument_refuses_an_empty_one():
    assert typed_id("p0001") == "p0001"
    for empty in ("", "  "):
        with pytest.raises(argparse.ArgumentTypeError):
            typed_id(empty)


def test_fail_prints_the_code_the_text_and_the_values_as_json(capsys):
    assert fail(ApiError(404, "project_not_found", "Not here", {"id": "p1"}), "en", True) == 1
    assert json.loads(capsys.readouterr().err) == {
        "error": {"code": "project_not_found", "detail": "Not here", "params": {"id": "p1"}}
    }


def test_a_family_without_its_component_is_said_in_terminal_words(capsys):
    name = {"en": "OWLv2", "pt": "OWLv2"}
    error = ApiError(
        409, "family_not_installed", "Choose Install", {"family": "f1", "extra": "owl", "name": name}
    )
    assert fail(error, "pt", False) == 1
    text = capsys.readouterr().err
    assert (
        "OWLv2" in text and "Componentes" in text and "Instalar ao lado" not in text and "Choose" not in text
    )


def test_an_option_the_type_does_not_read_is_named_as_it_is_typed(capsys):
    error = ApiError(422, "export_option_type", "Not read", {"option": "layout", "type": "detection"})
    assert fail(error, "en", False) == 1
    assert "--layout does not apply to the type detection" in capsys.readouterr().err


def test_run_command_prints_the_formatted_result_and_returns_0(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(ENV_HOME, str(tmp_path / "home"))
    monkeypatch.setenv(ENV_PORT, "18392")
    args = argparse.Namespace(json=False, port=None)
    assert run_command(args, lambda transport, options: {"n": 1}, lambda result: f"n={result['n']}") == 0
    assert capsys.readouterr().out.strip() == "n=1"


def test_a_server_that_never_answers_on_its_port_is_waited_for_and_then_named(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    monkeypatch.setenv(ENV_HOME, str(home))
    waited = MagicMock(return_value=False)
    monkeypatch.setattr(runner, "wait_for_server", waited)
    args = argparse.Namespace(json=True, port=18393)
    with Workspace.open(home, port=18393):  # a server holds the workspace, and nothing listens on its port
        assert run_command(args, lambda transport, options: {}, str) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    assert error["code"] == "server_not_listening" and error["params"]["port"] == 18393
    assert "18393" in error["detail"] and waited.call_count == 1


@pytest.mark.parametrize(("served", "code"), [(18395, "server_on_other_port"), (None, "workspace_in_use")])
def test_a_workspace_held_elsewhere_is_refused_at_once(tmp_path, monkeypatch, capsys, served, code):
    home = tmp_path / "home"
    monkeypatch.setenv(ENV_HOME, str(home))
    waited = MagicMock(return_value=True)
    monkeypatch.setattr(runner, "wait_for_server", waited)
    args = argparse.Namespace(json=True, port=18393)
    with Workspace.open(home, port=served):  # a server on another port, or a command that serves nothing
        assert run_command(args, lambda transport, options: {}, str) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    assert error["code"] == code and not waited.called
    if served:
        assert error["params"] == {"port": 18393, "served": served} and "--port 18395" in error["detail"]


def test_a_server_that_is_still_starting_is_waited_for_and_then_asked(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(ENV_HOME, str(tmp_path / "home"))
    waited = MagicMock(return_value=True)
    monkeypatch.setattr(runner, "wait_for_server", waited)
    monkeypatch.setattr(
        runner,
        "connect",
        MagicMock(side_effect=[WorkspaceInUse(tmp_path, 1, socket.gethostname(), 18394), nullcontext("api")]),
    )
    args = argparse.Namespace(json=False, port=18394)
    assert run_command(args, lambda transport, options: {"api": transport}, lambda result: result["api"]) == 0
    assert capsys.readouterr().out.strip() == "api" and waited.call_count == 1


def test_a_download_to_agree_names_the_flag_that_agrees(capsys):
    refusal = ApiError(409, "weights_consent_required", "The weights are not downloaded yet.", {})
    assert fail(refusal, "en", False) == 1
    assert capsys.readouterr().err.splitlines()[-1] == "Run again with --download to download them."


def test_a_non_commercial_licence_is_named_with_its_page_before_the_flag_that_accepts_it(capsys):
    params = {"non_commercial": True, "licence_url": "https://github.com/org/net/blob/abc/LICENSE.md"}
    refusal = ApiError(409, "weights_consent_required", "The weights are not downloaded yet.", params)
    assert fail(refusal, "pt", False) == 1
    last = capsys.readouterr().err.splitlines()[-1]
    assert "não comerciais (https://github.com/org/net/blob/abc/LICENSE.md)" in last
    assert last.endswith("--download para aceitá-la e baixá-los.")


def test_nothing_new_names_what_to_run_in_the_terminal(capsys):
    refusal = ApiError(409, "nothing_new", "Nothing new to learn.", {"model": 3})
    assert fail(refusal, "en", False) == 1
    last = capsys.readouterr().err.splitlines()[-1]
    assert "versions --current 3" in last and "suggest" in last  # not a button of the app


def test_columns_are_padded_but_the_last_one():
    assert columns_text([("ID", "Name", "Types"), ("p1", "A long name", "x")]) == (
        "ID  Name         Types\np1  A long name  x"
    )


def test_an_id_with_a_slash_stays_one_path_segment_and_a_plain_id_is_unchanged():
    assert id_segment("p0001") == "p0001"
    assert unquote(id_segment("../x/y")) == "..%2Fx%2Fy"


def test_a_time_is_the_local_date_and_minute_and_anything_else_stays():
    expected = datetime(2026, 12, 15, 10, 30, tzinfo=UTC).astimezone().strftime("%Y-%m-%d %H:%M")
    assert local_time("2026-12-15T10:30:45Z") == local_time("2026-12-15T10:30:45+00:00") == expected
    assert local_time("2026-12-15T10:30:45") == expected
    assert local_time("-") == "-"


def test_a_workspace_held_by_another_machine_is_named_and_not_waited_for(tmp_path, monkeypatch, capsys):
    waited = MagicMock(return_value=True)
    monkeypatch.setattr(runner, "wait_for_server", waited)
    monkeypatch.setattr(
        runner, "connect", MagicMock(side_effect=WorkspaceInUse(tmp_path, 1, "other-pc", 18394))
    )
    args = argparse.Namespace(json=True, port=18394)
    assert run_command(args, lambda transport, options: {}, str) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    assert error["code"] == "server_on_other_host" and error["params"] == {"host": "other-pc"}
    assert "other-pc" in error["detail"] and not waited.called


def test_without_a_server_no_wait_holds_the_jobs_and_with_one_or_without_no_wait_it_does_not():
    local = MagicMock(spec=InProcessTransport)
    args = argparse.Namespace(no_wait=True)
    with queue_only(local, args) as queued_only:
        assert queued_only is True
        local.hold_jobs.assert_called_once_with()
    local = MagicMock(spec=InProcessTransport)
    for other, given in ((local, argparse.Namespace(no_wait=False)), (MagicMock(), args)):
        with queue_only(other, given) as queued_only:
            assert queued_only is False
    local.hold_jobs.assert_not_called()
