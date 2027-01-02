import pytest

from continuous_learning.cli import build_parser
from continuous_learning.cli_api.export_cmd import LEFT_OUT_KEY, export_project, export_text, run
from continuous_learning.core.errors_projects import TypeChoiceNeeded
from continuous_learning.data.export import held_back


def test_help_names_the_options(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["export", "--help"])
    assert "--help" in capsys.readouterr().out


class FakeTransport:
    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        return {"id": "j1"}


@pytest.mark.parametrize(("extra", "expected"), [([], False), (["--reference"], True)])
def test_reference_option_reaches_the_request(tmp_path, extra, expected):
    args = build_parser().parse_args(
        ["export", "--project", "p1", "--no-wait", "--format", "coco", *extra, str(tmp_path / "out")]
    )
    transport = FakeTransport()
    export_project(transport, args)
    assert transport.calls[0][2]["reference"] is expected


@pytest.mark.parametrize(
    ("extra", "name", "expected"),
    [
        ([], "layout", None),
        (["--layout", "csv"], "layout", "csv"),
        ([], "output", None),
        (["--output", "semantic"], "output", "semantic"),
        ([], "task", None),
        (["--task", "3", "--format", "yolo"], "task", 3),
        (["--task", "3", "--layout", "csv"], "task", 3),
        ([], "video", None),
        (["--format", "mot", "--video", "ab12"], "video", "ab12"),
    ],
)
def test_the_layout_output_and_task_reach_the_request_only_when_given(tmp_path, extra, name, expected):
    args = build_parser().parse_args(["export", "--project", "p1", "--no-wait", *extra, str(tmp_path)])
    transport = FakeTransport()
    export_project(transport, args)
    assert transport.calls[0][2].get(name) == expected


class ProjectTransport(FakeTransport):
    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        return {"types": ["detection"]} if method == "GET" else {"id": "j1"}


def test_a_version_is_exported_to_onnx_from_the_only_type_by_default(tmp_path):
    args = build_parser().parse_args(
        ["export", "--project", "p1", "--no-wait", "--model", "3", str(tmp_path)]
    )
    transport = ProjectTransport()
    export_project(transport, args)
    assert transport.calls[0][:2] == ("GET", "/api/projects/p1")
    assert transport.calls[1] == (
        "POST",
        "/api/projects/p1/types/detection/models/3/export",
        {"folder": str(tmp_path)},
    )


def test_a_training_set_takes_the_type_the_format_and_the_output(tmp_path):
    options = ["--training-set", "--type", "segmentation", "--format", "masks", "--output", "instance"]
    args = build_parser().parse_args(["export", "--project", "p1", "--no-wait", *options, str(tmp_path)])
    transport = FakeTransport()
    export_project(transport, args)
    body = {"folder": str(tmp_path), "type": "segmentation", "format": "masks", "output": "instance"}
    assert transport.calls[-1] == ("POST", "/api/projects/p1/export/training-set", body)


def test_a_training_set_takes_the_split_as_the_dialog_has_it(tmp_path):
    options = ["--train", "60", "--val", "20", "--test", "20", "--seed", "7", "--no-stratify", "--no-group"]
    args = build_parser().parse_args(
        ["export", "--project", "p1", "--no-wait", "--training-set", *options, "--measure", str(tmp_path)]
    )
    transport = FakeTransport()
    export_project(transport, args)
    body = transport.calls[-1][2]
    assert body == {
        "folder": str(tmp_path),
        "type": "classification",
        "train": 60,
        "val": 20,
        "test": 20,
        "seed": 7,
        "stratify": False,
        "group": False,
        "measure": True,
    }


@pytest.mark.parametrize("option", ["--reference", "--measure"])
def test_reference_and_measure_both_put_the_images_kept_to_measure_in_test(tmp_path, option):
    args = build_parser().parse_args(
        ["export", "--project", "p1", "--no-wait", "--training-set", option, str(tmp_path)]
    )
    transport = FakeTransport()
    export_project(transport, args)
    assert transport.calls[-1][2] == {"folder": str(tmp_path), "type": "classification", "measure": True}


@pytest.mark.parametrize("share", ["101", "-1", "x"])
def test_a_share_that_is_not_a_percent_is_a_usage_error(tmp_path, share):
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(["export", "--project", "p1", "--training-set", "--train", share, "x"])
    assert exit_info.value.code == 2


class SplitTransport:
    """Answers a project, the previews with and without the images kept to measure, and a job that ended."""

    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        if path.endswith("split-preview"):
            return {"parts": {"train": {"images": 14 + 20 * body["measure"]}, "test": {"images": 3}}}
        if method == "GET" and path.startswith("/api/jobs/"):
            return {
                "id": "j1",
                "kind": "export_dataset",
                "state": "done",
                "result": {"counts": {"images": 17}},
            }
        return {"types": ["detection"]} if method == "GET" else {"id": "j1", "state": "queued"}


def test_a_training_set_without_the_images_kept_to_measure_says_how_many_were_left_out(tmp_path):
    args = build_parser().parse_args(["export", "--project", "p1", "--training-set", str(tmp_path)])
    transport = SplitTransport()
    job = export_project(transport, args)
    previews = [call[2] for call in transport.calls if call[1].endswith("split-preview")]
    assert [preview["measure"] for preview in previews] == [False, True]
    assert export_text(job).splitlines()[1].startswith("20 images kept to measure were left out")


def test_a_training_set_with_them_asks_no_preview_and_says_nothing_left_out(tmp_path):
    args = build_parser().parse_args(
        ["export", "--project", "p1", "--training-set", "--measure", str(tmp_path)]
    )
    transport = SplitTransport()
    job = export_project(transport, args)
    assert not [call for call in transport.calls if call[1].endswith("split-preview")]
    assert len(export_text(job).splitlines()) == 1


def test_a_version_and_a_training_set_cannot_both_be_asked(tmp_path):
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["export", "--project", "p1", "--model", "1", "--training-set", str(tmp_path)]
        )


def test_the_end_of_an_export_says_how_many_images_kept_to_measure_it_left_out():
    job = {"id": "j1", "kind": "export_dataset", "state": "done", "result": {"counts": {"images": 36}}}
    assert export_text(job) == "Exporting the dataset: done (job j1): 36 images"
    job["result"]["counts"]["kept_to_measure_left_out"] = 84
    assert export_text(job).splitlines()[1].startswith("84 images kept to measure were left out")
    job["result"]["counts"]["kept_to_measure_left_out"] = 1
    assert export_text(job).splitlines()[1].startswith("1 image kept to measure was left out")


def test_the_end_of_an_export_says_how_many_objects_nobody_confirmed_it_left_out():
    job = {"id": "j1", "kind": "export_dataset", "state": "done", "result": {"counts": {"images": 49}}}
    job["result"]["counts"]["not_confirmed_left_out"] = 20
    lines = export_text(job).splitlines()
    assert len(lines) == 2 and lines[1].startswith("20 objects of a track nobody confirmed left out")
    job["result"]["counts"]["kept_to_measure_left_out"] = 2
    assert export_text(job).splitlines()[2].startswith("20 objects")  # after the images kept to measure


@pytest.mark.parametrize(
    ("options", "needs"),
    [
        (["--training-set", "--task", "2"], "--task cannot go with --training-set"),
        (["--model", "1", "--task", "2"], "--task cannot go with --model"),
        (["--tag", "cat"], "--tag needs --results"),
        (["--model", "1", "--output", "instance"], "--output cannot go with --model"),
        (["--training-set", "--layout", "csv"], "--layout cannot go with --training-set"),
        (["--model", "1", "--reference"], "--reference cannot go with --model"),
        (["--seed", "3"], "--seed needs --training-set"),
        (["--measure"], "--measure needs --training-set"),
        (["--no-group", "--results"], "--no-group needs --training-set"),
        (["--results", "--scope", "labeled"], "--scope cannot go with --results"),
        (["--results", "--format", "coco"], "--format cannot go with --results"),
        (["--model", "1", "--format", "coco"], "--format cannot go with --model"),
    ],
)
def test_an_option_of_another_kind_of_export_is_refused_with_the_exit_code_of_a_wrong_option(
    tmp_path, capsys, options, needs
):
    args = build_parser().parse_args(["export", "--project", "p1", *options, str(tmp_path / "out")])
    assert run(args) == 2
    assert needs in capsys.readouterr().err


def test_a_format_the_command_does_not_know_is_a_usage_error(capsys, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(["export", "--project", "p1", "--format", "zzz", str(tmp_path)])
    assert exit_info.value.code == 2
    assert "invalid choice: 'zzz'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ["export", "--project", "p1", ""],
        ["export", "--project", "p1", "  "],
        ["archive", "export", "--project", "p1", ""],
        ["archive", "import", ""],
        ["import", "images", "--project", "p1", ""],
    ],
)
def test_an_empty_path_is_a_usage_error_not_the_current_folder(capsys, args):
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(args)
    assert exit_info.value.code == 2
    assert "an empty one is not the current folder" in capsys.readouterr().err


def test_a_version_of_a_project_with_several_types_asks_to_name_one(tmp_path):
    class Several(FakeTransport):
        def call(self, method, path, body=None):
            return {"types": ["detection", "segmentation"]}

    args = build_parser().parse_args(
        ["export", "--project", "p1", "--no-wait", "--model", "3", str(tmp_path)]
    )
    with pytest.raises(TypeChoiceNeeded):
        export_project(Several(), args)


def test_the_left_out_key_is_the_one_the_export_result_gives():
    assert LEFT_OUT_KEY == held_back.LEFT_OUT_KEY
