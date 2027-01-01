import json

import pytest
from tests.continuous_learning.web.conftest import wait_for_job

from continuous_learning.ml.versions.models import write_card


@pytest.fixture
def pid(client, tmp_path, dataset):
    project = client.post("/api/projects", json={"name": "Tiles"}).json()["id"]
    root = dataset.build(tmp_path / "src", {"Crack": 2, "Free": 3})
    choices = [{"name": "Crack", "action": "new"}, {"name": "Free", "action": "new"}]
    queued = client.post(
        f"/api/projects/{project}/labeled-import/folder", json={"path": str(root), "choices": choices}
    )
    assert wait_for_job(client, queued.json()["id"])["state"] == "done"
    return project


def post(client, pid, folder, **body):
    return client.post(f"/api/projects/{pid}/export", json={"folder": str(folder), **body})


def test_export_queues_a_job_that_writes_the_folder(client, pid, tmp_path):
    out = tmp_path / "out"
    response = post(client, pid, out, layout="folders", masks=False)
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["kind"] == "export_dataset" and job["project"] == pid
    assert job["params"]["folder"] == str(out.resolve()) and job["params"]["images"] == 5
    done = wait_for_job(client, job["id"])
    assert done["state"] == "done" and done["result"]["counts"]["images"] == 5
    assert done["result"]["folder"] == str(out.resolve())
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in manifest["classes"]] == ["Crack", "Free"]
    assert len(list((out / "images" / "Free").iterdir())) == 3


def test_export_of_a_selection_and_as_csv(client, pid, tmp_path):
    ids = [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"][:2]]
    done = wait_for_job(client, post(client, pid, tmp_path / "pick", scope="selected", ids=ids).json()["id"])
    assert done["result"]["counts"]["images"] == 2
    flat = wait_for_job(
        client, post(client, pid, tmp_path / "flat", layout="csv", scope="labeled").json()["id"]
    )
    assert flat["result"]["counts"]["images"] == 5 and (tmp_path / "flat" / "labels.csv").is_file()


def test_a_folder_with_files_is_refused_and_left_alone(client, pid, tmp_path):
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "mine.txt").write_text("keep", encoding="utf-8")
    response = post(client, pid, taken)
    assert response.status_code == 409 and response.json()["code"] == "export_folder_not_empty"
    assert [path.name for path in taken.iterdir()] == ["mine.txt"]


def test_other_refusals(client, pid, tmp_path):
    inside = post(client, pid, client.app.state.workspace.root / "export")
    assert inside.status_code == 422 and inside.json()["code"] == "path_inside_workspace"
    missing = post(client, pid, tmp_path / "no" / "such" / "out")
    assert missing.status_code == 422 and missing.json()["code"] == "export_parent_not_found"
    assert missing.json()["params"] == {} and "such" not in missing.json()["detail"]
    nothing = post(client, pid, tmp_path / "x", scope="selected", ids=["f" * 16])
    assert nothing.status_code == 422 and nothing.json()["code"] == "nothing_to_export"
    assert not (tmp_path / "x").exists()
    assert post(client, pid, tmp_path / "y", scope="everything").status_code == 422
    assert post(client, "p9999", tmp_path / "z").status_code == 404
    assert client.post(f"/api/projects/{pid}/export", json={"folder": ""}).status_code == 422


def test_a_system_folder_is_warned_until_the_person_confirms(client, pid, tmp_path, monkeypatch):
    system = tmp_path / "sysroot"
    system.mkdir()
    monkeypatch.setattr("continuous_learning.core.system_folders.system_roots", lambda: [system])
    warned = post(client, pid, system / "out")
    assert warned.status_code == 409 and warned.json()["code"] == "folder_is_system"
    assert not (system / "out").exists()
    done = wait_for_job(client, post(client, pid, system / "out", confirmed=True).json()["id"])
    assert done["state"] == "done" and (system / "out" / "manifest.json").is_file()


def test_the_export_names_its_type_and_refuses_one_the_project_does_not_have(client, pid, tmp_path):
    done = wait_for_job(client, post(client, pid, tmp_path / "out", type="classification").json()["id"])
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert done["params"]["type"] == "classification" and manifest["type"] == "classification"
    missing = post(client, pid, tmp_path / "other", type="detection")
    assert (missing.status_code, missing.json()["code"]) == (404, "type_not_found")


def test_export_of_one_task_records_the_tasks_in_the_manifest(client, pid, tmp_path, dataset):
    extra = dataset.build(tmp_path / "extra", {"more": 2})
    queued = client.post(
        f"/api/projects/{pid}/images/import-folder",
        json={"path": str(extra), "task_name": "Extra", "job_size": 1},
    )
    assert wait_for_job(client, queued.json()["id"])["state"] == "done"
    tasks = client.get(f"/api/projects/{pid}/tasks").json()["tasks"]
    assert [t["name"] for t in tasks] == ["Task 1", "Extra"]
    out = tmp_path / "one_task"
    response = post(client, pid, out, task=tasks[1]["id"])
    assert response.status_code == 202 and response.json()["params"]["task"] == tasks[1]["id"]
    done = wait_for_job(client, response.json()["id"])
    assert done["result"]["counts"]["images"] == 2
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["tasks"] == [{"id": tasks[1]["id"], "name": "Extra", "job_size": 1, "images": 2}]
    whole = tmp_path / "whole"
    assert wait_for_job(client, post(client, pid, whole).json()["id"])["state"] == "done"
    names = [t["name"] for t in json.loads((whole / "manifest.json").read_text(encoding="utf-8"))["tasks"]]
    assert names == ["Task 1", "Extra"]


def test_export_of_a_task_that_does_not_exist_is_404(client, pid, tmp_path):
    response = post(client, pid, tmp_path / "x", task=9)
    assert response.status_code == 404 and response.json()["code"] == "task_not_found"
    assert post(client, pid, tmp_path / "y", task=0).status_code == 422


@pytest.fixture
def boxes_pid(client, tmp_path, make_image):
    project = client.post("/api/projects", json={"name": "Boxes", "types": ["detection"]}).json()["id"]
    root = tmp_path / "coco"
    for number, name in enumerate(("a.jpg", "b.jpg"), start=1):
        make_image(root / name, seed=number, size=(100, 50))
    data = {
        "images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
        "categories": [{"id": 1, "name": "Crack"}],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [10, 5, 20, 10]},
            {"image_id": 1, "category_id": 1, "bbox": [50, 10, 30, 20]},
        ],
    }
    (root / "annotations.json").write_text(json.dumps(data), encoding="utf-8")
    queued = client.post(
        f"/api/projects/{project}/labeled-import/boxes",
        json={
            "path": str(root / "annotations.json"),
            "choices": [{"name": "Crack", "action": "new"}],
            "purpose": "teach_all",
        },
    )
    assert wait_for_job(client, queued.json()["id"])["state"] == "done"
    return project


@pytest.mark.parametrize(
    ("annotation_format", "name"),
    [("coco", "annotations.json"), ("yolo", "classes.txt"), ("cvat", "annotations.xml")],
)
def test_export_of_boxes_takes_a_format_and_writes_its_files(
    client, boxes_pid, tmp_path, annotation_format, name
):
    out = tmp_path / f"out_{annotation_format}"
    response = post(client, boxes_pid, out, type="detection", format=annotation_format)
    assert response.status_code == 202, response.text
    assert (
        response.json()["params"]["format"] == annotation_format
        and response.json()["params"]["type"] == "detection"
    )
    done = wait_for_job(client, response.json()["id"])
    assert (
        done["state"] == "done"
        and done["result"]["counts"]["boxes"] == 2
        and done["result"]["layout"] == annotation_format
    )
    assert (out / name).is_file() and (out / "images" / "a.jpg").is_file()


def test_export_of_boxes_defaults_to_coco_and_refuses_what_it_cannot_do(client, boxes_pid, pid, tmp_path):
    plain = post(client, boxes_pid, tmp_path / "plain", type="detection")
    assert plain.status_code == 202 and plain.json()["params"]["format"] == "coco"
    wait_for_job(client, plain.json()["id"])
    assert post(client, boxes_pid, tmp_path / "x", type="detection", format="pascal").status_code == 422
    masks = post(client, boxes_pid, tmp_path / "m", type="detection", format="masks")
    assert (masks.status_code, masks.json()["code"]) == (422, "export_format_type")
    assert (
        post(client, boxes_pid, tmp_path / "y", type="detection", scope="labeled", ids=[]).status_code == 202
    )
    assert (
        post(client, pid, tmp_path / "z", type="detection", format="coco").json()["code"] == "type_not_found"
    )


def test_export_of_boxes_can_take_the_boxes_kept_to_measure(client, boxes_pid, tmp_path):
    # A body with an unknown field is refused: this one proves the route carries the choice to the plan.
    response = post(client, boxes_pid, tmp_path / "asked", type="detection", reference=True)
    assert response.status_code == 202, response.text
    done = wait_for_job(client, response.json()["id"])
    assert done["state"] == "done" and done["result"]["counts"]["boxes"] == 2


def test_export_without_a_type_uses_the_first_type_of_a_project_without_classification(
    client, boxes_pid, pid, tmp_path
):
    boxes = post(client, boxes_pid, tmp_path / "boxes")
    assert boxes.status_code == 202 and boxes.json()["params"]["type"] == "detection"
    assert boxes.json()["params"]["format"] == "coco"
    wait_for_job(client, boxes.json()["id"])
    classes = post(client, pid, tmp_path / "classes")
    assert classes.json()["params"]["type"] == "classification"


@pytest.fixture
def shapes_pid(client, tmp_path, make_image):
    project = client.post("/api/projects", json={"name": "Cells", "types": ["segmentation"]}).json()["id"]
    root = tmp_path / "cocoseg"
    make_image(root / "a.jpg", seed=1, size=(60, 40))
    data = {
        "images": [{"id": 1, "file_name": "a.jpg"}],
        "categories": [{"id": 1, "name": "Cell"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [[4, 4, 24, 4, 24, 24, 4, 24]]}
        ],
    }
    (root / "annotations.json").write_text(json.dumps(data), encoding="utf-8")
    body = {
        "path": str(root / "annotations.json"),
        "format": "coco",
        "type": "segmentation",
        "choices": [{"name": "Cell", "action": "new"}],
        "purpose": "teach_all",
    }
    queued = client.post(f"/api/projects/{project}/labeled-import/shapes", json=body)
    assert wait_for_job(client, queued.json()["id"])["state"] == "done"
    return project


@pytest.mark.parametrize(
    ("annotation_format", "name"),
    [
        ("coco", "annotations.json"),
        ("yolo", "classes.txt"),
        ("cvat", "annotations.xml"),
        ("masks", "classes.txt"),
    ],
)
def test_export_of_polygons_and_masks_takes_a_format_and_defaults_to_coco(
    client, shapes_pid, tmp_path, annotation_format, name
):
    out = tmp_path / f"out_{annotation_format}"
    response = post(client, shapes_pid, out, type="segmentation", format=annotation_format)
    assert response.status_code == 202, response.text
    done = wait_for_job(client, response.json()["id"])
    assert done["state"] == "done" and done["result"]["counts"]["shapes"] == 1
    assert (out / name).is_file() and (out / "images" / "a.jpg").is_file()
    plain = post(client, shapes_pid, tmp_path / "plain", type="segmentation")
    assert plain.json()["params"]["format"] == "coco"
    wait_for_job(client, plain.json()["id"])
    refused = post(client, shapes_pid, tmp_path / "bad", type="segmentation", format="pascal")
    assert refused.status_code == 422


@pytest.mark.parametrize(
    ("output", "annotation_format", "name"),
    [
        ("semantic", "masks", "classes.txt"),
        ("semantic", "mask_classes", "classes.txt"),
        ("instance", "masks", "instances.json"),
    ],
)
def test_export_of_polygons_and_masks_writes_the_output_chosen(
    client, shapes_pid, tmp_path, output, annotation_format, name
):
    out = tmp_path / f"out_{output}_{annotation_format}"
    response = post(client, shapes_pid, out, type="segmentation", format=annotation_format, output=output)
    assert response.status_code == 202, response.text
    assert response.json()["params"]["output"] == output
    assert wait_for_job(client, response.json()["id"])["state"] == "done"
    assert (out / name).is_file()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["output"] == output


@pytest.mark.parametrize(
    ("annotation_format", "output"), [("mask_classes", "semantic"), ("coco", "instance")]
)
def test_with_no_output_a_format_writes_the_one_it_can(
    client, shapes_pid, tmp_path, annotation_format, output
):
    response = post(client, shapes_pid, tmp_path / "out", type="segmentation", format=annotation_format)
    assert response.status_code == 202, response.text
    assert response.json()["params"]["output"] == output


def test_an_output_is_refused_for_boxes(client, boxes_pid, tmp_path):
    refused = post(client, boxes_pid, tmp_path / "out", type="detection", output="instance")
    assert (refused.status_code, refused.json()["code"]) == (422, "export_option_type")


@pytest.mark.parametrize(
    ("output", "annotation_format"), [("semantic", "coco"), ("instance", "mask_classes")]
)
def test_a_format_that_does_not_write_the_output_is_refused(
    client, shapes_pid, tmp_path, output, annotation_format
):
    refused = post(
        client, shapes_pid, tmp_path / "bad", type="segmentation", format=annotation_format, output=output
    )
    assert (refused.status_code, refused.json()["code"]) == (422, "export_output_format")
    assert refused.json()["params"] == {"format": annotation_format, "output": output}
    wrong = post(client, shapes_pid, tmp_path / "bad", type="segmentation", output="panoptic")
    assert wrong.status_code == 422


def preview(client, pid, **body):
    return client.post(f"/api/projects/{pid}/export/split-preview", json=body)


def test_the_split_preview_counts_each_part_and_class(client, pid):
    response = preview(client, pid, seed=3)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["seed"] == 3 and body["shares"] == {"train": 70, "val": 15, "test": 15}
    assert sum(part["images"] for part in body["parts"].values()) == 5
    assert [item["name"] for item in body["classes"]] == ["Crack", "Free"]
    assert all(item["images"] < body["minimum"] for item in body["few"])
    assert {item["part"] for item in body["few"]} >= {"val", "test"}
    assert preview(client, pid, seed=3).json() == body


def test_the_split_preview_takes_the_project_seed_by_default(client, pid):
    first = preview(client, pid).json()
    assert first["seed"] == preview(client, pid).json()["seed"]


def test_the_split_preview_refuses_wrong_shares_and_unknown_fields(client, pid):
    refused = preview(client, pid, train=50, val=30, test=30)
    assert (refused.status_code, refused.json()["code"]) == (422, "split_shares")
    assert refused.json()["params"] == {"train": 50, "val": 30, "test": 30}
    assert preview(client, pid, shares=[1]).status_code == 422
    assert preview(client, "nope").status_code == 404


def training(client, pid, folder, **body):
    return client.post(f"/api/projects/{pid}/export/training-set", json={"folder": str(folder), **body})


def test_the_training_set_export_writes_the_parts_and_the_manifest(client, pid, tmp_path):
    out = tmp_path / "set"
    response = training(client, pid, out, seed=3, train=60, val=20, test=20)
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["kind"] == "export_dataset" and job["params"]["layout"] == "training_set"
    assert job["params"]["seed"] == 3 and job["params"]["shares"] == "60/20/20"
    done = wait_for_job(client, job["id"])
    assert done["state"] == "done" and done["result"]["counts"]["images"] == 5
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split"]["shares"] == {"train": 60, "val": 20, "test": 20}
    counted = preview(client, pid, seed=3, train=60, val=20, test=20).json()["parts"]
    assert {part: entry["images"] for part, entry in manifest["parts"].items()} == {
        part: entry["images"] for part, entry in counted.items()
    }


def test_the_training_set_export_refuses_wrong_shares_a_used_folder_and_a_wrong_format(client, pid, tmp_path):
    response = training(client, pid, tmp_path / "bad", train=50, val=10, test=10)
    assert response.status_code == 422 and response.json()["code"] == "split_shares"
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "mine.txt").write_text("keep", encoding="utf-8")
    assert training(client, pid, taken).json()["code"] == "export_folder_not_empty"
    shapes = client.post("/api/projects", json={"name": "Shapes", "types": ["segmentation"]}).json()["id"]
    refused = training(client, shapes, tmp_path / "shapes", type="segmentation", format="coco")
    assert refused.status_code == 422 and refused.json()["code"] == "training_set_format"
    empty = training(client, shapes, tmp_path / "shapes", type="segmentation", output="instance")
    assert empty.status_code == 422 and empty.json()["code"] == "nothing_to_export"
    assert not (tmp_path / "shapes").exists()


def test_an_export_refuses_an_option_its_type_does_not_read(client, pid, boxes_pid, tmp_path):
    refused = [
        post(client, pid, tmp_path / "a", format="coco"),
        post(client, boxes_pid, tmp_path / "b", type="detection", layout="csv"),
        training(client, pid, tmp_path / "c", format="coco"),
        training(client, boxes_pid, tmp_path / "d", type="detection", output="instance"),
    ]
    assert [(r.status_code, r.json()["code"], r.json()["params"]["option"]) for r in refused] == [
        (422, "export_option_type", "format"),
        (422, "export_option_type", "layout"),
        (422, "export_option_type", "format"),
        (422, "export_option_type", "output"),
    ]
    assert not any((tmp_path / name).exists() for name in "abcd")


def test_the_training_set_of_boxes_takes_coco_or_yolo(client, boxes_pid, tmp_path):
    response = training(
        client, boxes_pid, tmp_path / "yolo", type="detection", format="yolo", train=100, val=0, test=0
    )
    assert response.status_code == 202 and response.json()["params"]["format"] == "yolo"
    assert wait_for_job(client, response.json()["id"])["state"] == "done"
    assert (tmp_path / "yolo" / "data.yaml").is_file() and (tmp_path / "yolo" / "train" / "labels").is_dir()
    coco = wait_for_job(
        client, training(client, boxes_pid, tmp_path / "out_coco", type="detection").json()["id"]
    )
    assert (
        coco["params"]["format"] == "coco"
        and (tmp_path / "out_coco" / "train" / "annotations.json").is_file()
    )
    wrong = training(client, boxes_pid, tmp_path / "cvat", type="detection", format="cvat")
    assert wrong.status_code == 422


def version_data(client, pid, number, folder, **body):
    path = f"/api/projects/{pid}/types/classification/models/{number}/export-data"
    return client.post(path, json={"folder": str(folder), **body})


def test_the_data_of_a_version_is_exported_from_the_ids_it_kept(client, pid, tmp_path):
    ids = sorted(item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"])
    project_dir = client.app.state.projects.path_of(pid)
    write_card(project_dir, 1, {"type": "classification"}, ids[:3], [])
    response = version_data(client, pid, 1, tmp_path / "m1")
    assert response.status_code == 202, response.text
    assert response.json()["params"]["version"] == 1
    done = wait_for_job(client, response.json()["id"])
    assert done["state"] == "done" and done["result"]["counts"]["train"] == 3
    manifest = json.loads((tmp_path / "m1" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["split"]["version"] == 1 and manifest["split"]["check_from"] == "version"


def test_the_data_of_a_version_is_refused_when_it_cannot_be_rebuilt(client, pid, tmp_path):
    missing = version_data(client, pid, 4, tmp_path / "none")
    assert missing.status_code == 404 and missing.json()["code"] == "model_not_found"
    write_card(client.app.state.projects.path_of(pid), 2, {"type": "classification"})
    old = version_data(client, pid, 2, tmp_path / "old")
    assert old.status_code == 422 and old.json()["code"] == "version_data_missing"
    assert not (tmp_path / "old").exists()


def test_an_export_of_tracks_takes_a_video_and_only_it_takes_one(client, boxes_pid, tmp_path):
    response = post(client, boxes_pid, tmp_path / "a", type="detection", format="mot", video="ab" * 8)
    assert response.status_code == 422 and response.json()["code"] == "nothing_to_export"
    response = post(client, boxes_pid, tmp_path / "b", type="detection", format="coco", video="ab" * 8)
    assert response.status_code == 422 and response.json()["code"] == "export_option_type"
