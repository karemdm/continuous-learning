import json

import pytest

WAIT = 20
SIZE = (60, 40)
SEGMENTATION = "segmentation"


@pytest.fixture
def pid(client):
    body = {"name": "Cells", "types": [SEGMENTATION, "detection"]}
    response = client.post("/api/projects", json=body)
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.fixture
def coco(tmp_path, make_image):
    for number, name in enumerate(("a.jpg", "b.jpg"), start=1):
        make_image(tmp_path / name, seed=number, size=SIZE)
    data = {
        "images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
        "categories": [{"id": 1, "name": "Cell"}, {"id": 2, "name": "Dust"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [[4, 4, 24, 4, 24, 24, 4, 24]]},
            {"id": 2, "image_id": 1, "category_id": 2, "segmentation": [[16, 10, 40, 10, 40, 30, 16, 30]]},
            {"id": 3, "image_id": 2, "category_id": 1, "bbox": [0, 0, 5, 5]},
        ],
    }
    file = tmp_path / "annotations.json"
    file.write_text(json.dumps(data), encoding="utf-8")
    return file


def preview(client, pid, path, **body):
    payload = {"path": str(path), "format": "coco", "type": SEGMENTATION, **body}
    payload = {key: value for key, value in payload.items() if value is not None}
    return client.post(f"/api/projects/{pid}/labeled-import/shapes/preview", json=payload)


def test_the_preview_counts_shapes_and_refused(client, pid, coco):
    response = preview(client, pid, coco)
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["images"], body["with_shapes"], body["polygons"], body["masks"]) == (2, 1, 2, 0)
    assert "overlaps" not in body and "stored_as" not in body
    assert body["refused"] == {"shape_kind": 1}
    assert [(group["name"], group["shapes"], group["known"]) for group in body["groups"]] == [
        ("Cell", 1, True),
        ("Dust", 1, True),
    ]


def test_the_format_is_told_from_the_path_when_none_is_given(client, pid, coco, tmp_path):
    assert preview(client, pid, coco, format=None).json()["format"] == "coco"
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    (mixed / "a.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n", encoding="utf-8")
    (mixed / "a.json").write_text("{}", encoding="utf-8")
    refused = preview(client, pid, mixed, format=None)
    assert (refused.status_code, refused.json()["code"]) == (422, "box_format_unknown")


def test_the_preview_refuses_a_type_of_boxes_and_a_format_that_does_not_fit(client, pid, coco, tmp_path):
    assert preview(client, pid, coco, type="detection").status_code == 422
    assert preview(client, pid, coco.parent, format="cvat").status_code == 422  # no annotations.xml
    assert preview(client, pid, coco.parent).json()["images"] == 2  # an export folder: its annotations.json
    assert preview(client, pid, coco, format="voc").status_code == 422
    plain = tmp_path / "plain"
    plain.mkdir()
    assert (
        preview(client, pid, plain, format="coco").json()["code"] == "shape_needs_file"
    )  # no export file in it
    assert preview(client, pid, coco, format="masks").json()["code"] == "shape_needs_folder"
    assert preview(client, pid, coco, type=None).status_code == 422


def test_the_apply_imports_the_images_with_their_masks(client, pid, coco):
    choices = [{"name": "Cell", "action": "new"}, {"name": "Dust", "action": "new"}]
    body = {
        "path": str(coco),
        "format": "coco",
        "type": SEGMENTATION,
        "choices": choices,
        "purpose": "teach_all",
    }
    response = client.post(f"/api/projects/{pid}/labeled-import/shapes", json=body)
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    client.app.state.scheduler.wait(job_id, WAIT)
    job = client.get(f"/api/jobs/{job_id}").json()
    labels = job["result"]["labels"]
    assert job["params"]["source"] == "shapes" and labels["shapes"] and labels["objects"] == 2
    assert "overlaps" not in labels  # each object is kept
    assert labels["classes_created"] == ["Cell", "Dust"] and labels["refused"] == {"shape_kind": 1}


def test_a_labelme_file_that_cannot_be_read_is_listed_in_the_polygon_preview(
    client, pid, tmp_path, make_image
):
    make_image(tmp_path / "lm" / "a.jpg", seed=1, size=SIZE)
    shapes = [{"label": "Cell", "points": [[4, 4], [24, 4], [24, 24]], "shape_type": "polygon"}]
    (tmp_path / "lm" / "a.json").write_text(
        json.dumps({"imagePath": "a.jpg", "shapes": shapes}), encoding="utf-8"
    )
    (tmp_path / "lm" / "broken.json").write_text("not json", encoding="utf-8")
    data = preview(client, pid, tmp_path / "lm", format="labelme").json()
    assert data["images"] == 1 and data["unreadable"] == ["broken.json"] and data["unreadable_count"] == 1


def test_a_labelme_folder_gives_polygons_and_refuses_the_other_shapes(client, pid, tmp_path, make_image):
    make_image(tmp_path / "lm" / "a.jpg", seed=1, size=SIZE)
    shapes = [
        {"label": "Cell", "points": [[4, 4], [24, 4], [24, 24]], "shape_type": "polygon"},
        {"label": "Cell", "points": [[4, 4], [24, 24]], "shape_type": "rectangle"},
        {"label": "Cell", "points": [[4, 4], [24, 24]], "shape_type": "circle"},
        {"label": "Cell", "points": [[4, 4], [24, 24]], "shape_type": "line"},
        {"label": "Cell", "points": [[4, 4]], "shape_type": "point"},
    ]
    (tmp_path / "lm" / "a.json").write_text(
        json.dumps({"imagePath": "a.jpg", "shapes": shapes}), encoding="utf-8"
    )
    data = preview(client, pid, tmp_path / "lm", format="labelme").json()
    assert data["format"] == "labelme" and data["images"] == 1
    assert data["refused"] == {"shape_kind": 4}
    body = {
        "path": str(tmp_path / "lm"),
        "format": "labelme",
        "type": SEGMENTATION,
        "choices": [{"name": "Cell", "action": "new"}],
        "purpose": "teach_all",
    }
    job_id = client.post(f"/api/projects/{pid}/labeled-import/shapes", json=body).json()["id"]
    client.app.state.scheduler.wait(job_id, WAIT)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["state"] == "done" and job["result"]["labels"]["refused"] == {"shape_kind": 4}


def test_the_data_folder_of_the_app_is_not_read_as_a_source(client, pid):
    response = preview(client, pid, client.app.state.workspace.root)
    assert response.status_code == 422 and response.json()["code"] == "path_inside_workspace"
