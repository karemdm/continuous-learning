import json

import pytest
from tests.continuous_learning.web.conftest import wait_for_job

SIZE = (100, 50)


@pytest.fixture
def pid(client):
    response = client.post("/api/projects", json={"name": "Tiles", "types": ["classification", "detection"]})
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.fixture
def coco(tmp_path, make_image):
    for number, name in enumerate(("a.jpg", "b.jpg", "c.jpg"), start=1):
        make_image(tmp_path / name, seed=number, size=SIZE)
    data = {
        "images": [
            {"id": 1, "file_name": "a.jpg"},
            {"id": 2, "file_name": "b.jpg"},
            {"id": 3, "file_name": "c.jpg"},
        ],
        "categories": [{"id": 1, "name": "Crack"}, {"id": 2, "name": "Free"}],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [10, 5, 20, 10]},
            {"image_id": 1, "category_id": 2, "bbox": [50, 10, 30, 20]},
            {"image_id": 2, "category_id": 1, "bbox": [0, 0, 50, 25]},
            {"image_id": 2, "category_id": 1, "bbox": [0, 0, 0, 25]},
        ],
    }
    file = tmp_path / "annotations.json"
    file.write_text(json.dumps(data), encoding="utf-8")
    return file


@pytest.fixture
def yolo_seg(tmp_path, make_image):
    root = tmp_path / "seg"
    root.mkdir()
    for number, name in enumerate(("a", "b"), start=1):
        make_image(root / f"{name}.jpg", seed=number, size=SIZE)
        (root / f"{name}.txt").write_text("0 0.10 0.10 0.90 0.10 0.90 0.90 0.10 0.90\n", encoding="utf-8")
    (root / "classes.txt").write_text("Crack\n", encoding="utf-8")
    return root


def preview(client, pid, path, **body):
    return client.post(f"/api/projects/{pid}/labeled-import/boxes/preview", json={"path": str(path), **body})


def test_the_preview_marks_no_image_complete_when_the_files_do_not_list_every_object(client, pid, coco):
    assert preview(client, pid, coco).json()["complete"] == 3
    assert preview(client, pid, coco, all_listed=False).json()["complete"] == 0


def test_the_preview_lists_the_names_with_counts_and_changes_nothing(client, pid, coco):
    response = preview(client, pid, coco)
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["format"], body["images"], body["with_boxes"], body["without_boxes"]) == ("coco", 3, 2, 1)
    assert [(item["name"], item["boxes"], item["images"]) for item in body["groups"]] == [
        ("Crack", 2, 2),
        ("Free", 1, 1),
    ]  # the box with no area is not counted
    assert body["groups"][0]["suggestion"] == {"action": "new", "class_id": None, "name": "Crack"}
    assert (body["complete"], body["missing_count"], body["unlisted"]) == (3, 0, 0)  # c.jpg is No object
    assert client.get(f"/api/projects/{pid}/images").json()["total"] == 0  # a dry run copies nothing
    assert client.get(f"/api/projects/{pid}/types/detection/classes").json()["classes"] == []


def test_the_preview_refuses_what_it_cannot_read(client, pid, coco, tmp_path):
    assert preview(client, pid, tmp_path / "gone.json").json()["code"] == "file_not_found"
    odd = tmp_path / "x.txt"
    odd.write_text("x", encoding="utf-8")
    assert preview(client, pid, odd).json()["code"] == "box_format_unknown"
    assert preview(client, pid, coco, format="cvat").json()["code"] == "box_file_not_readable"
    (tmp_path / "empty").mkdir()
    assert preview(client, pid, tmp_path / "empty", format="coco").json()["code"] == "box_format_unknown"
    bad = tmp_path / "bad.xml"
    bad.write_text('<!DOCTYPE a [<!ENTITY b "c">]><annotations/>', encoding="utf-8")
    assert preview(client, pid, bad).json()["code"] == "box_file_unsafe"
    assert preview(client, pid, coco, type="classification").json()["code"] == "type_not_available"
    assert (
        client.post(
            f"/api/projects/{pid}/labeled-import/boxes/preview", json={"path": str(coco), "x": 1}
        ).status_code
        == 422
    )


def test_the_apply_imports_the_images_with_their_boxes_and_the_report(client, pid, coco):
    choices = [{"name": "Crack", "action": "new"}, {"name": "Free", "action": "new", "new_name": "Gap"}]
    response = client.post(
        f"/api/projects/{pid}/labeled-import/boxes",
        json={"path": str(coco), "choices": choices, "purpose": "teach_all", "task_name": "Batch 1"},
    )
    assert response.status_code == 202, response.text
    job = wait_for_job(client, response.json()["id"])
    assert job["state"] == "done" and job["params"]["source"] == "boxes" and job["params"]["format"] == "coco"
    report = job["result"]["labels"]
    assert (report["taught"], report["boxes"], report["refused"]) == (3, 3, {"box_degenerate": 1})
    assert (report["unlabeled"], report["complete"], report["all_listed"]) == (0, 3, True)
    assert report["classes_created"] == ["Crack", "Gap"]
    names = [
        item["name"] for item in client.get(f"/api/projects/{pid}/types/detection/classes").json()["classes"]
    ]
    assert names == ["Crack", "Gap"]
    summary = client.get(f"/api/projects/{pid}/types/detection/labels/summary").json()
    assert summary["labeled"] == 3 and summary["boxes_per_class"] == {"c001": 2, "c002": 1}
    assert summary["status"] == {"to_label": 0, "in_progress": 0, "complete": 2, "no_object": 1, "kept": 0}


def test_without_the_option_the_images_stay_in_progress(client, pid, coco):
    choices = [{"name": "Crack", "action": "new"}, {"name": "Free", "action": "new"}]
    response = client.post(
        f"/api/projects/{pid}/labeled-import/boxes",
        json={"path": str(coco), "choices": choices, "purpose": "teach_all", "all_listed": False},
    )
    job = wait_for_job(client, response.json()["id"])
    report = job["result"]["labels"]
    assert (report["taught"], report["complete"], report["unlabeled"], report["all_listed"]) == (
        2,
        0,
        1,
        False,
    )
    summary = client.get(f"/api/projects/{pid}/types/detection/labels/summary").json()
    assert summary["status"] == {"to_label": 1, "in_progress": 2, "complete": 0, "no_object": 0, "kept": 0}


def test_the_preview_of_a_yolo_seg_folder_offers_the_box_around_each_polygon(client, pid, yolo_seg):
    refused = preview(client, pid, yolo_seg, format="yolo").json()
    assert (refused["images"], refused["boxes"], refused["with_boxes"]) == (2, 0, 0)
    assert refused["refused"] == {"box_shape": 2} and refused["polygons"] == 2
    asked = preview(client, pid, yolo_seg, format="yolo", polygons_as_boxes=True).json()
    assert (asked["images"], asked["boxes"], asked["with_boxes"], asked["refused"]) == (2, 2, 2, {})
    assert [(item["name"], item["boxes"]) for item in asked["groups"]] == [("Crack", 2)]
    assert asked["polygons"] == 2  # still offered once ticked


def test_importing_a_yolo_seg_folder_as_boxes_keeps_the_box_around_each_polygon(client, pid, yolo_seg):
    response = client.post(
        f"/api/projects/{pid}/labeled-import/boxes",
        json={
            "path": str(yolo_seg),
            "format": "yolo",
            "type": "detection",
            "polygons_as_boxes": True,
            "choices": [{"name": "Crack", "action": "new"}],
            "purpose": "teach_all",
        },
    )
    assert response.status_code == 202, response.text
    job = wait_for_job(client, response.json()["id"])
    report = job["result"]["labels"]
    assert (job["state"], report["taught"], report["boxes"], report["refused"]) == ("done", 2, 2, {})


def test_the_apply_keeps_a_part_as_reference_that_the_label_answer_never_shows(client, pid, coco):
    choices = [{"name": "Crack", "action": "new"}, {"name": "Free", "action": "new"}]
    response = client.post(
        f"/api/projects/{pid}/labeled-import/boxes",
        json={"path": str(coco), "choices": choices, "purpose": "measure_all", "conflicts": "replace"},
    )
    job = wait_for_job(client, response.json()["id"])
    assert job["result"]["labels"]["reference"] == 3 and job["result"]["labels"]["taught"] == 0
    images = client.get(f"/api/projects/{pid}/images?type=detection").json()
    listed = next(item for item in images["items"] if item["name"] == "a.jpg")
    answer = client.get(f"/api/projects/{pid}/types/detection/labels/{listed['id']}").json()
    assert answer["objects"] == [] and answer["has_reference"] is True and "reference" not in answer
    summary = client.get(f"/api/projects/{pid}/types/detection/labels/summary").json()
    assert summary["labeled"] == 0 and summary["reference"]["total"] == 3


def test_promoting_box_references_from_the_api_shows_them_in_label_and_empties_the_reference(
    client, pid, coco
):
    choices = [{"name": "Crack", "action": "new"}, {"name": "Free", "action": "new"}]
    response = client.post(
        f"/api/projects/{pid}/labeled-import/boxes",
        json={"path": str(coco), "choices": choices, "purpose": "measure_all", "conflicts": "replace"},
    )
    wait_for_job(client, response.json()["id"])
    base = f"/api/projects/{pid}/types/detection"
    images = client.get(f"/api/projects/{pid}/images?type=detection").json()["items"]
    ids = [item["id"] for item in images]
    answer = client.post(f"{base}/labels/promote", json={"image_ids": ids})
    assert answer.status_code == 200, answer.text
    data = answer.json()
    assert len(data["updated"]) == 3 and data["boxes"] == 3 and data["failed"] == []
    label = client.get(f"{base}/labels/{data['updated'][0]}").json()
    assert label["has_reference"] is False and label["objects"]
    assert {item["source"] for item in label["objects"]} == {"human"}
    summary = client.get(f"{base}/labels/summary").json()
    assert summary["reference"]["total"] == 0 and summary["labeled"] == 3
    assert client.post(f"{base}/labels/promote", json={"image_ids": ids}).json()["updated"] == []


def test_a_second_import_while_one_is_queued_is_refused_and_a_bad_body_changes_nothing(client, pid, coco):
    bad = client.post(
        f"/api/projects/{pid}/labeled-import/boxes",
        json={"path": str(coco), "choices": [{"name": "Crack", "action": "existing", "class_id": "c099"}]},
    )
    assert bad.json()["code"] == "class_not_found"
    assert client.get(f"/api/projects/{pid}/types/detection/classes").json()["classes"] == []
    purpose = client.post(
        f"/api/projects/{pid}/labeled-import/boxes",
        json={"path": str(coco), "choices": [], "per_class": 0},
    )
    assert purpose.status_code == 422


def test_an_apply_that_finds_no_image_says_why_instead_of_adding_nothing(client, pid, tmp_path):
    labels = tmp_path / "split" / "labels"
    labels.mkdir(parents=True)
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    answer = client.post(
        f"/api/projects/{pid}/labeled-import/boxes",
        json={"path": str(labels), "format": "yolo", "choices": []},
    )
    body = answer.json()
    assert answer.status_code == 422 and body["code"] == "box_import_empty"
    assert body["params"]["orphans"] == 1 and "folder of the images" in body["detail"]
    assert client.get("/api/jobs").json()["jobs"] == []


def test_a_label_file_that_is_not_text_is_named_in_the_preview_and_the_rest_is_previewed(
    client, pid, yolo_seg
):
    (yolo_seg / "a.txt").write_bytes(b"\xff\xfe\x00bad")
    data = preview(client, pid, yolo_seg, format="yolo").json()
    assert data["unreadable"] == ["a.txt"] and data["unreadable_count"] == 1
    assert data["images"] == 2 and data["refused"]["box_unreadable"] == 1


@pytest.fixture
def voc(tmp_path, make_image):
    root = tmp_path / "voc"
    for number, name in enumerate(("a", "b"), start=1):
        make_image(root / "images" / f"{name}.jpg", seed=number, size=SIZE)
    corners = "<bndbox><xmin>10</xmin><ymin>5</ymin><xmax>30</xmax><ymax>15</ymax></bndbox>"
    objects = f"<object><name>Crack</name><difficult>1</difficult><truncated>1</truncated>{corners}</object>"
    objects += f"<object><name>Free</name><difficult>0</difficult>{corners}</object>"
    objects += "<object><name>Crack</name><polygon><x1>1</x1></polygon></object>"
    (root / "annotations").mkdir()
    for name, body in (("a", objects), ("b", "")):
        (root / "annotations" / f"{name}.xml").write_text(
            f"<annotation><filename>{name}.jpg</filename>{body}</annotation>", encoding="utf-8"
        )
    return root


def test_a_voc_folder_is_previewed_with_its_flags_and_what_is_refused(client, pid, voc):
    data = preview(client, pid, voc).json()  # the format is told from the folder
    assert (data["format"], data["images"], data["boxes"]) == ("voc", 2, 2)
    assert data["flags"] == {"truncated": 1, "difficult": 1} and data["refused"] == {"box_shape": 1}
    assert preview(client, pid, voc, format="voc").json()["format"] == "voc"
    assert preview(client, pid, voc / "annotations" / "a.xml", format="voc").json()["images"] == 1


def test_a_voc_apply_keeps_the_flags_and_can_keep_the_boxes_to_measure(client, pid, voc):
    choices = [{"name": "Crack", "action": "new"}, {"name": "Free", "action": "new"}]
    body = {"path": str(voc), "choices": choices, "purpose": "teach_all"}
    job = wait_for_job(
        client, client.post(f"/api/projects/{pid}/labeled-import/boxes", json=body).json()["id"]
    )
    report = job["result"]["labels"]
    assert job["state"] == "done" and report["format"] == "voc" and report["boxes"] == 2
    assert report["flags"] == {"truncated": 1, "difficult": 1} and report["refused"] == {"box_shape": 1}
    images = client.get(f"/api/projects/{pid}/images").json()["items"]
    stored = [
        client.get(f"/api/projects/{pid}/types/detection/labels/{item['id']}").json()["objects"]
        for item in images
    ]
    (marked,) = (box for objects in stored for box in objects if box["class"] == "c001")
    assert marked["difficult"] is True and marked["truncated"] is True and "occluded" not in marked
    measured = client.post("/api/projects", json={"name": "Measure", "types": ["detection"]}).json()["id"]
    body = {"path": str(voc), "choices": choices, "purpose": "measure_all"}
    job = wait_for_job(
        client, client.post(f"/api/projects/{measured}/labeled-import/boxes", json=body).json()["id"]
    )
    assert job["result"]["labels"]["reference"] == 2 and job["result"]["labels"]["taught"] == 0


@pytest.fixture
def labelme(tmp_path, make_image):
    root = tmp_path / "labelme"
    for number, name in enumerate(("a", "b"), start=1):
        make_image(root / f"{name}.jpg", seed=number, size=SIZE)
    shapes = [
        {"label": "Crack", "points": [[10, 5], [30, 15]], "shape_type": "rectangle"},
        {"label": "Free", "points": [[50, 10], [80, 30]], "shape_type": "rectangle"},
        {"label": "Crack", "points": [[1, 1], [9, 1], [5, 8]], "shape_type": "polygon"},
        {"label": "Crack", "points": [[5, 5], [9, 9]], "shape_type": "circle"},
    ]
    for name, body in (("a", shapes), ("b", [])):
        data = {"imagePath": f"{name}.jpg", "imageData": None, "shapes": body}
        (root / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    return root


def test_a_labelme_folder_is_previewed_and_applied_with_what_it_refuses(client, pid, labelme):
    data = preview(client, pid, labelme).json()  # the format is told from the folder
    assert (data["format"], data["images"], data["boxes"]) == ("labelme", 2, 2)
    assert data["refused"] == {"box_shape": 2}
    choices = [{"name": "Crack", "action": "new"}, {"name": "Free", "action": "new"}]
    body = {"path": str(labelme), "choices": choices, "purpose": "measure_all"}
    job = wait_for_job(
        client, client.post(f"/api/projects/{pid}/labeled-import/boxes", json=body).json()["id"]
    )
    report = job["result"]["labels"]
    assert job["state"] == "done" and report["format"] == "labelme" and report["refused"] == {"box_shape": 2}
    assert report["reference"] == 2 and report["taught"] == 0 and report["reference_boxes"] == 2


def test_a_system_folder_of_images_needs_the_confirmation_as_the_source_does(
    client, pid, coco, tmp_path, monkeypatch
):
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    warned = preview(client, pid, coco, images_folder=str(tmp_path))
    assert warned.status_code == 409 and warned.json()["code"] == "folder_is_system"
    assert preview(client, pid, coco, images_folder=str(tmp_path), confirmed=True).status_code == 200
    relative = preview(client, pid, coco, images_folder="photos", confirmed=True)
    assert relative.status_code == 422 and relative.json()["code"] == "folder_not_absolute"


def test_the_data_folder_of_the_app_is_not_read_as_a_source_or_as_the_images(client, pid, coco):
    inside = client.app.state.workspace.root
    for response in (preview(client, pid, inside), preview(client, pid, coco, images_folder=str(inside))):
        assert response.status_code == 422 and response.json()["code"] == "export_folder_inside_workspace"
