import json

import pytest

from continuous_learning.cli import main
from continuous_learning.cli_api.projects_cmd import list_text
from continuous_learning.core.config import ENV_HOME, ENV_LANGUAGE, ENV_PORT


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_HOME, str(tmp_path / "home"))
    monkeypatch.setenv(ENV_PORT, "18391")
    monkeypatch.setenv(ENV_LANGUAGE, "en")
    return tmp_path / "home"


def test_an_empty_workspace_lists_nothing(capsys):
    assert main(["projects", "list"]) == 0
    assert capsys.readouterr().out.strip() == "No projects."


def test_no_action_lists_the_projects(capsys):
    assert main(["projects"]) == 0
    assert capsys.readouterr().out.strip() == "No projects."


def test_create_then_list_in_plain_text(capsys):
    assert main(["projects", "create", "Demo", "--type", "detection", "--type", "classification"]) == 0
    created = capsys.readouterr().out
    assert created.startswith("Created ")
    assert "Demo" in created
    assert main(["projects", "list"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert listed[0].split() == ["ID", "Name", "Annotation", "types"]
    assert listed[1].endswith("Demo  detection, classification")


def test_json_output_is_the_answer_of_the_api(capsys):
    assert main(["projects", "create", "Demo", "--description", "d", "--json"]) == 0
    created = json.loads(capsys.readouterr().out)
    assert created["name"] == "Demo"
    assert created["description"] == "d"
    assert main(["projects", "list", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert [project["id"] for project in listing["projects"]] == [created["id"]]
    assert listing["damaged"] == []


def test_several_classes_per_image_is_chosen_at_creation(capsys):
    assert main(["projects", "create", "Scenes", "--multi-label", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["multi_label"] is True
    assert main(["projects", "list"]) == 0
    assert capsys.readouterr().out.splitlines()[1].endswith("Scenes  classification (multi-label)")
    assert main(["projects", "create", "Boxes", "--type", "detection", "--multi-label", "--json"]) == 1
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "multi_label_needs_classification"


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


def test_a_wrong_option_exits_with_2(capsys):
    with pytest.raises(SystemExit) as info:
        main(["projects", "list", "--port", "80"])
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


def test_a_folder_that_cannot_be_read_says_what_happened_in_the_language_of_the_refusals(monkeypatch):
    result = {"projects": [], "damaged": [{"id": "p9", "code": "damaged_file"}]}
    monkeypatch.delenv(ENV_LANGUAGE, raising=False)
    assert list_text(result).startswith("p9  could not be read: A file in the data folder is damaged.")
    monkeypatch.setenv(ENV_LANGUAGE, "pt")
    assert list_text(result).startswith(
        "p9  could not be read: Um arquivo da pasta de dados está danificado."
    )


def test_delete_moves_the_project_to_the_trash_where_it_can_be_restored(capsys):
    assert main(["projects", "create", "Demo", "--json"]) == 0
    project = json.loads(capsys.readouterr().out)["id"]
    assert main(["projects", "delete", project]) == 0
    assert "trash restore" in capsys.readouterr().out
    assert main(["trash", "list", "--json"]) == 0
    assert [item["project_id"] for item in json.loads(capsys.readouterr().out)["projects"]] == [project]
    assert main(["projects", "list"]) == 0
    assert capsys.readouterr().out.strip() == "No projects."


def test_deleting_an_unknown_project_is_refused(capsys):
    assert main(["projects", "delete", "p9999", "--json"]) == 1
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "project_not_found"


def test_delete_with_json_prints_the_id_and_that_it_was_trashed(capsys):
    assert main(["projects", "create", "Demo", "--json"]) == 0
    project = json.loads(capsys.readouterr().out)["id"]
    assert main(["projects", "delete", project, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"id": project, "trashed": True}
