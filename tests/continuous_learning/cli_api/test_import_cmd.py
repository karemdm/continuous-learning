import argparse
import importlib.util
import json

import pytest
from PIL import Image

from continuous_learning.cli import build_parser, main
from continuous_learning.cli_api.import_cmd import body_of, start_import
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
    assert "Exporting the dataset: done" in capsys.readouterr().out
    assert (out / "labels.csv").is_file()
    assert main(["projects", "list", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["projects"]) == 1


def test_import_images_without_labels(capsys, dataset):
    project = make_project(capsys)
    assert main(["import", "images", "--project", project, str(dataset), "--task-name", "First"]) == 0
    assert "Importing images: done" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["images", "labeled"])
def test_importing_a_folder_with_no_image_is_an_error(capsys, tmp_path, kind):
    project = make_project(capsys)
    (tmp_path / "empty").mkdir()
    assert main(["import", kind, "--project", project, str(tmp_path / "empty"), "--json"]) == 1
    assert json.loads(capsys.readouterr().err.splitlines()[-1])["error"]["code"] == "folder_has_no_image"


def test_a_folder_with_only_other_files_is_refused_like_an_empty_one(capsys, tmp_path):
    project = make_project(capsys)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "readme.txt").write_text("x")
    assert main(["import", "images", "--project", project, str(tmp_path / "other"), "--json"]) == 1
    assert json.loads(capsys.readouterr().err.splitlines()[-1])["error"]["code"] == "folder_has_no_image"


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
    # without torch and timm, learn stops at the missing component before any download
    installed = all(importlib.util.find_spec(name) for name in ("torch", "timm"))
    expected = "weights_consent_required" if installed else "component_not_installed"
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


class PreviewTransport:
    def __init__(self, names_file=None):
        self.calls = []
        self.names_file = names_file
        self.unclassified = 0

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        if path.endswith("/preview"):
            suggestion = {"action": "new", "class_id": None, "name": "Cell"}
            return {
                "format": "masks",
                "names_file": self.names_file,
                "unclassified": self.unclassified,
                "groups": [{"name": "cell", "suggestion": suggestion}],
            }
        return {"id": "j1", "state": "queued"}


def test_shapes_preview_then_apply_into_the_segmentation_type(tmp_path):
    args = build_parser().parse_args(
        ["import", "shapes", "--project", "p1", "--format", "masks", "--no-wait", str(tmp_path)]
    )
    transport = PreviewTransport()
    start_import(transport, args)
    (_, preview, asked), (method, apply, body) = transport.calls
    assert preview == "/api/projects/p1/labeled-import/shapes/preview"
    assert asked["type"] == "segmentation" and asked["format"] == "masks"
    assert (method, apply) == ("POST", "/api/projects/p1/labeled-import/shapes")
    assert body["choices"] == [{"name": "cell", "action": "new", "class_id": None, "new_name": "Cell"}]


@pytest.mark.parametrize("names_file", [None, "classes.txt"])
def test_a_folder_with_no_names_file_warns_that_classes_get_numbers(capsys, tmp_path, names_file):
    args = build_parser().parse_args(
        ["import", "shapes", "--project", "p1", "--format", "masks", "--no-wait", str(tmp_path)]
    )
    start_import(PreviewTransport(names_file), args)
    assert ("named by their number" in capsys.readouterr().err) is (names_file is None)


def test_shapes_send_no_format_unless_one_is_given(tmp_path):
    args = build_parser().parse_args(["import", "shapes", "--project", "p1", "--no-wait", str(tmp_path)])
    transport = PreviewTransport()
    start_import(transport, args)
    assert "format" not in transport.calls[0][2]


def test_import_a_csv_with_its_columns(capsys, dataset, tmp_path):
    project = make_project(capsys)
    csv = tmp_path / "labels.csv"
    rows = [f"{color}/{number}.png;{color}" for color in ("red", "blue") for number in range(2)]
    csv.write_text("path;kind\n" + "\n".join(rows) + "\n")
    parsed = build_parser().parse_args(
        ["import", "csv", "--project", project, str(csv), "--file-column", "path", "--class-column", "kind"]
        + ["--delimiter", "tab", "--strip-prefix"]
    )
    assert body_of(parsed) == {
        "path": str(csv.resolve()),
        "file_column": "path",
        "class_column": "kind",
        "delimiter": "\t",
        "strip_prefix": True,
        "unclassified": "import",
    }
    args = ["import", "csv", "--project", project, str(csv), "--file-column", "path"]
    assert main([*args, "--class-column", "kind", "--delimiter", ";", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "done"


@pytest.mark.parametrize(
    ("kind", "extra", "expected"),
    [
        ("csv", [], "import"),
        ("csv", ["--unclassified", "skip"], "skip"),
        ("labeled", [], "skip"),
        ("labeled", ["--unclassified", "import"], "import"),
    ],
)
def test_the_rows_with_no_class_are_imported_by_default_for_a_csv_only(tmp_path, kind, extra, expected):
    parsed = build_parser().parse_args(["import", kind, "--project", "p1", *extra, str(tmp_path)])
    assert body_of(parsed)["unclassified"] == expected


def test_the_preview_is_not_sent_the_choice_and_a_skip_says_how_to_import(capsys, tmp_path):
    parsed = build_parser().parse_args(
        ["import", "csv", "--project", "p1", "--no-wait", "--unclassified", "skip", str(tmp_path)]
    )
    transport = PreviewTransport()
    transport.unclassified = 6
    start_import(transport, parsed)
    assert "unclassified" not in transport.calls[0][2]
    assert transport.calls[1][2]["unclassified"] == "skip"
    assert "6 rows with no class will be skipped (--unclassified import" in capsys.readouterr().err


def test_boxes_and_shapes_take_no_choice_of_unclassified(tmp_path):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["import", "boxes", "--project", "p1", "--unclassified", "skip", "f"])
    assert "unclassified" not in body_of(
        build_parser().parse_args(["import", "boxes", "--project", "p1", "f"])
    )


def test_polygons_are_read_as_boxes_only_when_asked(tmp_path):
    parser = build_parser()
    asked = parser.parse_args(["import", "boxes", "--project", "p1", "--polygons-as-boxes", str(tmp_path)])
    assert body_of(asked)["polygons_as_boxes"] is True
    assert "polygons_as_boxes" not in body_of(parser.parse_args(["import", "boxes", "--project", "p1", "f"]))
    with pytest.raises(SystemExit):
        parser.parse_args(["import", "shapes", "--project", "p1", "--polygons-as-boxes", "f"])


def test_only_the_kinds_of_classes_choose_a_type(tmp_path):
    parser = build_parser()
    parsed = parser.parse_args(["import", "labeled", "--project", "p1", "--type", "anomaly", str(tmp_path)])
    assert body_of(parsed)["type"] == "anomaly"
    for kind in ("boxes", "shapes"):  # one type each: detection, segmentation
        with pytest.raises(SystemExit):
            parser.parse_args(["import", kind, "--project", "p1", "--format", "coco", "--type", "x", "f"])
    with pytest.raises(SystemExit):
        parser.parse_args(["import", "csv", "--project", "p1", "--type", "detection", str(tmp_path)])


def test_job_size_that_is_not_a_number_gets_the_message_of_the_other_numbers(capsys, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        main(["import", "images", "--project", "p0001", str(tmp_path), "--job-size", "x"])
    assert exit_info.value.code == 2
    assert "argument --job-size: a whole number of 1 or more" in capsys.readouterr().err


def test_a_format_the_command_does_not_know_is_a_usage_error(capsys, tmp_path):
    for kind in ("boxes", "shapes"):
        with pytest.raises(SystemExit) as exit_info:
            main(["import", kind, "--project", "p1", "--format", "zzz", str(tmp_path)])
        assert exit_info.value.code == 2
    assert "invalid choice: 'zzz'" in capsys.readouterr().err


def test_on_conflict_replace_goes_to_the_apply_only_and_images_have_no_such_option(tmp_path):
    args = build_parser().parse_args(
        ["import", "shapes", "--project", "p1", "--on-conflict", "replace", "--no-wait", str(tmp_path)]
    )
    transport = PreviewTransport()
    start_import(transport, args)
    (_, _, asked), (_, _, body) = transport.calls
    assert "conflicts" not in asked and body["conflicts"] == "replace"
    parser = build_parser()
    assert "conflicts" not in body_of(parser.parse_args(["import", "boxes", "--project", "p1", "f"]))
    with pytest.raises(SystemExit):
        parser.parse_args(["import", "images", "--project", "p1", "--on-conflict", "keep", "f"])
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    kinds = next(a for a in commands.choices["import"]._actions if isinstance(a, argparse._SubParsersAction))
    assert "--on-conflict" not in kinds.choices["images"].description
    assert "--on-conflict" in kinds.choices["labeled"].description


def test_a_video_is_imported_at_once_with_the_frames_chosen(tmp_path):
    clip = tmp_path / "walk.mp4"
    args = build_parser().parse_args(
        ["import", "video", "--project", "p1", "--every-seconds", "0.5", "--start", "2", "--end", "8.5"]
        + ["--max-frames", "40", "--task-name", "Walk", "--no-wait", str(clip)]
    )
    transport = PreviewTransport()
    start_import(transport, args)
    ((method, route, body),) = transport.calls
    assert (method, route) == ("POST", "/api/projects/p1/images/import-video")
    assert body == {
        "path": str(clip.resolve()),
        "task_name": "Walk",
        "every_seconds": 0.5,
        "start": 2.0,
        "end": 8.5,
        "max_frames": 40,
    }


def test_a_video_import_can_keep_the_nearly_equal_frames(tmp_path):
    args = build_parser().parse_args(
        ["import", "video", "--project", "p1", "--keep-similar", "--no-wait", str(tmp_path / "walk.mp4")]
    )
    transport = PreviewTransport()
    start_import(transport, args)
    assert transport.calls[0][2]["skip_similar"] is False


@pytest.mark.parametrize(
    "options",
    [
        ["--every-frames", "5", "--every-seconds", "1"],
        ["--every-frames", "0"],
        ["--every-seconds", "0"],
        ["--start", "-1"],
        ["--end", "nan"],
        ["--purpose", "teach_all"],
    ],
)
def test_a_video_refuses_options_that_cannot_choose_frames(capsys, options):
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(["import", "video", "--project", "p1", *options, "walk.mp4"])
    assert exit_info.value.code == 2


class TrackTransport:
    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        if path.endswith("/preview"):
            suggestion = {"action": "existing", "class_id": "c1", "name": None}
            return {"format": "mot", "names": [{"name": "car", "boxes": 3, "suggestion": suggestion}]}
        return {"id": "j1", "kind": "import_tracks", "state": "queued"}


def test_tracks_are_previewed_then_queued_with_the_names_the_preview_proposes(tmp_path):
    parser = build_parser()
    args = parser.parse_args(
        ["import", "tracks", "--project", "p1", "--type", "boxes2", "--no-wait", str(tmp_path)]
    )
    transport = TrackTransport()
    assert start_import(transport, args)["kind"] == "import_tracks"
    (_, preview, asked), (method, apply, body) = transport.calls
    assert (preview, asked) == ("/api/projects/p1/labeled-import/tracks/preview", body_of(args))
    assert asked == {"path": str(tmp_path.resolve()), "type": "boxes2"}
    assert (method, apply) == ("POST", "/api/projects/p1/labeled-import/tracks")
    assert body["choices"] == [{"name": "car", "action": "existing", "class_id": "c1", "new_name": None}]
    for option in ("--task-name", "--purpose", "--on-conflict"):  # no image is added
        with pytest.raises(SystemExit):
            parser.parse_args(["import", "tracks", "--project", "p1", option, "x", "f"])
