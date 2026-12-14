import json

import pytest

from continuous_learning.cli import main
from continuous_learning.core.config import ENV_HOME, ENV_LANGUAGE, ENV_PORT
from continuous_learning.core.workspace import Workspace


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_HOME, str(tmp_path / "home"))
    monkeypatch.setenv(ENV_PORT, "18391")
    monkeypatch.setenv(ENV_LANGUAGE, "en")
    return tmp_path / "home"


def test_an_empty_workspace_lists_nothing(capsys):
    assert main(["projects", "list"]) == 0
    assert capsys.readouterr().out.strip() == "No projects."


def test_create_then_list_in_plain_text(capsys):
    assert main(["projects", "create", "Demo", "--type", "detection", "--type", "classification"]) == 0
    created = capsys.readouterr().out
    assert created.startswith("Created ")
    assert "Demo" in created
    assert main(["projects", "list"]) == 0
    assert "Demo  detection,classification" in capsys.readouterr().out


def test_json_output_is_the_answer_of_the_api(capsys):
    assert main(["projects", "create", "Demo", "--description", "d", "--json"]) == 0
    created = json.loads(capsys.readouterr().out)
    assert created["name"] == "Demo"
    assert created["description"] == "d"
    assert main(["projects", "list", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert [project["id"] for project in listing["projects"]] == [created["id"]]
    assert listing["damaged"] == []


def test_a_refusal_of_the_api_exits_with_1_and_names_the_error(capsys):
    assert main(["projects", "create", "Demo", "--type", "nope", "--json"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err)["error"]["code"]


def test_a_refusal_in_plain_text_goes_to_stderr(capsys):
    assert main(["projects", "create", "   "]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip()


def test_a_workspace_in_use_exits_with_1(home, capsys):
    held = Workspace.open(home)
    try:
        assert main(["projects", "list"]) == 1
    finally:
        held.close()
    assert capsys.readouterr().err.strip()


def test_a_wrong_option_exits_with_2(capsys):
    with pytest.raises(SystemExit) as info:
        main(["projects", "list", "--port", "80"])
    assert info.value.code == 2
    with pytest.raises(SystemExit) as info:
        main(["projects"])
    assert info.value.code == 2


def test_a_wrong_setting_exits_with_1(monkeypatch, capsys):
    monkeypatch.setenv(ENV_PORT, "80")
    assert main(["projects", "list", "--json"]) == 1
    assert "error" in json.loads(capsys.readouterr().err)


def test_help_names_the_options(capsys):
    with pytest.raises(SystemExit):
        main(["projects", "create", "--help"])
    out = capsys.readouterr().out
    assert "--json" in out
    assert "--port" in out
    assert "--type" in out
