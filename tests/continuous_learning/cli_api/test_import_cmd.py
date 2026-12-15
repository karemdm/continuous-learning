import importlib.util
import json

import pytest
from PIL import Image

from continuous_learning.cli import main
from continuous_learning.core.config import ENV_HOME, ENV_LANGUAGE, ENV_PORT


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_HOME, str(tmp_path / "home"))
    monkeypatch.setenv(ENV_PORT, "18393")
    monkeypatch.setenv(ENV_LANGUAGE, "en")


@pytest.fixture
def dataset(tmp_path):
    for name, color in (("red", (200, 0, 0)), ("blue", (0, 0, 200))):
        folder = tmp_path / "data" / name
        folder.mkdir(parents=True)
        for number in range(6):
            Image.new("RGB", (32, 32), (color[0] + number, color[1] + number, color[2] + number)).save(
                folder / f"{number}.png"
            )
    return tmp_path / "data"


def make_project(capsys, *types):
    args = ["projects", "create", "Demo", "--json"]
    for name in types:
        args += ["--type", name]
    assert main(args) == 0
    return json.loads(capsys.readouterr().out)["id"]


def test_import_images_then_export_the_labeled_dataset(capsys, dataset, tmp_path):
    project = make_project(capsys)
    assert main(["import", "labeled", "--project", project, str(dataset), "--json"]) == 0
    job = json.loads(capsys.readouterr().out)
    assert job["state"] == "done"
    assert job["result"]
    out = tmp_path / "out"
    assert main(["export", "--project", project, str(out), "--layout", "csv"]) == 0
    assert "export_dataset done" in capsys.readouterr().out
    assert (out / "labels.csv").is_file()
    assert main(["projects", "list", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["projects"]) == 1


def test_import_images_without_labels(capsys, dataset):
    project = make_project(capsys)
    assert main(["import", "images", "--project", project, str(dataset), "--task-name", "First"]) == 0
    assert "import_images done" in capsys.readouterr().out


def test_an_export_never_overwrites_a_folder(capsys, dataset, tmp_path):
    project = make_project(capsys)
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    assert main(["export", "--project", project, str(out), "--json"]) == 1
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "export_folder_not_empty"
    assert (out / "keep.txt").read_text() == "x"


def test_learn_asks_for_the_consent_to_download(capsys, dataset):
    project = make_project(capsys)
    assert main(["import", "labeled", "--project", project, str(dataset), "--purpose", "teach_all"]) == 0
    capsys.readouterr()
    assert main(["learn", "--project", project, "--device", "cpu", "--json"]) == 1
    # without the heavy environment, learn stops at the missing component before any download
    expected = "weights_consent_required" if importlib.util.find_spec("torch") else "component_not_installed"
    assert json.loads(capsys.readouterr().err)["error"]["code"] == expected


def test_measure_refuses_a_type_it_does_not_apply_to(capsys):
    project = make_project(capsys)
    assert main(["measure", "--project", project, "--model", "1", "--type", "classification"]) == 1
    assert capsys.readouterr().err.strip()


def test_a_missing_project_is_an_error(capsys):
    assert main(["import", "images", "--project", "nope", "."]) == 1
    assert capsys.readouterr().err.strip()


def test_the_project_option_is_required(capsys):
    with pytest.raises(SystemExit) as info:
        main(["learn"])
    assert info.value.code == 2


def test_help_names_the_kinds(capsys):
    with pytest.raises(SystemExit):
        main(["import", "--help"])
    assert "labeled" in capsys.readouterr().out
