import json
from pathlib import Path

import pytest
from PIL import Image

from continuous_learning.cli import build_parser, main
from continuous_learning.cli_api.archive_cmd import archive_text, start_archive
from continuous_learning.core.config import ENV_HOME, ENV_LANGUAGE, ENV_PORT


class FakeTransport:
    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        return {"id": "j1", "state": "queued"}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_HOME, str(tmp_path / "home"))
    monkeypatch.setenv(ENV_PORT, "18394")
    monkeypatch.setenv(ENV_LANGUAGE, "en")


def test_each_action_asks_its_route(tmp_path):
    transport = FakeTransport()
    parse = build_parser().parse_args
    start_archive(transport, parse(["archive", "export", "--project", "p1", str(tmp_path), "--no-wait"]))
    options = ["--images", "--weights", "--videos", "--confirm", "--no-wait"]
    start_archive(transport, parse(["archive", "export", "--project", "p1", str(tmp_path), *options]))
    start_archive(transport, parse(["archive", "import", str(tmp_path / "a.zip"), "--no-wait"]))
    folder = str(tmp_path.resolve())
    assert transport.calls == [
        (
            "POST",
            "/api/projects/p1/archive",
            {"folder": folder, "images": False, "weights": False, "videos": False, "confirmed": False},
        ),
        (
            "POST",
            "/api/projects/p1/archive",
            {"folder": folder, "images": True, "weights": True, "videos": True, "confirmed": True},
        ),
        ("POST", "/api/archives/import", {"path": str((tmp_path / "a.zip").resolve())}),
    ]


def test_the_folder_defaults_to_the_current_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    transport = FakeTransport()
    start_archive(transport, build_parser().parse_args(["archive", "export", "--project", "p1", "--no-wait"]))
    assert transport.calls[0][2]["folder"] == str(tmp_path.resolve())


def test_a_zip_name_is_refused_as_the_folder(tmp_path, capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["archive", "export", "--project", "p1", "x.zip"])
    assert "is a file name" in capsys.readouterr().err
    (tmp_path / "odd.zip").mkdir()
    args = build_parser().parse_args(["archive", "export", "--project", "p1", str(tmp_path / "odd.zip")])
    assert args.folder == tmp_path / "odd.zip"


def test_the_text_names_the_file_or_the_new_project():
    done = {"id": "j1", "state": "done", "kind": "export_project", "result": {"file": "Demo.zip"}}
    assert archive_text(done).splitlines()[1] == "File: Demo.zip"
    done["params"] = {"folder": str(Path("out") / "arch")}
    assert archive_text(done).splitlines()[1] == f"File: {Path('out') / 'arch' / 'Demo.zip'}"  # the full path
    done = {
        "id": "j2",
        "state": "done",
        "kind": "import_project",
        "result": {"project": "p2", "name": "Demo"},
    }
    assert archive_text(done).splitlines()[1:] == ["New project: p2  Demo"]
    done["result"]["skipped"] = {"cache": 21, "weights": 2, "weights_missing": 1, "log": 0, "new_reason": 3}
    assert archive_text(done).splitlines()[2] == (
        "Left out: 21 cache files (made again when needed); 2 weights files (not chosen); "
        "1 version without the files of its model"
    )
    assert (
        archive_text({"id": "j3", "state": "cancelled", "kind": "export_project", "result": {}}).count("\n")
        == 0
    )


def test_export_then_import_makes_a_new_project(capsys, tmp_path):
    assert main(["projects", "create", "Demo", "--json"]) == 0
    project = json.loads(capsys.readouterr().out)["id"]
    folder = tmp_path / "data" / "red"
    folder.mkdir(parents=True)
    Image.new("RGB", (32, 32), (200, 0, 0)).save(folder / "0.png")
    assert main(["import", "images", "--project", project, str(tmp_path / "data")]) == 0
    out = tmp_path / "out"
    out.mkdir()
    assert main(["archive", "export", "--project", project, str(out), "--images"]) == 0
    assert "File: " in capsys.readouterr().out
    (archive,) = out.glob("*.zip")
    assert main(["archive", "import", str(archive), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["project"] != project
