import pytest

from continuous_learning.core.storage import write_json
from continuous_learning.labeling.classes import filters as labels_module
from continuous_learning.ml.versions.models import card_path

WAIT = 10


@pytest.fixture
def with_detection(monkeypatch):
    """Let ``detection`` take image classes, so the code of a second type runs."""
    available = ("classification", "detection")
    monkeypatch.setattr(labels_module, "IMAGE_CLASS_TYPES", frozenset(available))


@pytest.fixture
def pid(client):
    return client.post("/api/projects", json={"name": "Tiles"}).json()["id"]


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(3):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]


def test_the_catalogue_lists_the_types_that_can_be_added(client):
    kinds = client.get("/api/types").json()["types"]
    assert kinds == [
        {"id": "classification", "label": "class", "masks": False, "trains": "learn"},
        {"id": "detection", "label": "boxes", "masks": False, "trains": "train"},
        {"id": "segmentation", "label": "shapes", "masks": True, "trains": "train"},
        {"id": "anomaly", "label": "class", "masks": True, "trains": "learn"},
    ]


def test_a_new_project_has_the_classification_type(client, pid):
    assert client.get(f"/api/projects/{pid}/types").json()["types"] == [
        {
            "id": "classification",
            "label": "class",
            "masks": False,
            "trains": "learn",
            "available": True,
            "classes": [],
            "labeled": 0,
            "changeable": True,
            "references": 0,
            "multi_label": False,
        }
    ]
    assert client.get(f"/api/projects/{pid}/types/classification").json()["labeled"] == 0
    missing = client.get(f"/api/projects/{pid}/types/detection")
    assert (missing.status_code, missing.json()["code"]) == (404, "type_not_found")
    assert missing.json()["params"] == {"type": "detection"}


def test_adding_a_type_that_is_not_available_is_422(client, pid):
    answer = client.post(f"/api/projects/{pid}/types", json={"type": "keypoints"})
    assert (answer.status_code, answer.json()["code"]) == (422, "type_unknown")
    again = client.post(f"/api/projects/{pid}/types", json={"type": "classification"})
    assert (again.status_code, again.json()["code"]) == (409, "type_exists")


def test_add_and_remove_a_type_with_the_confirmation_of_its_labels(client, pid, ids, with_detection):
    added = client.post(f"/api/projects/{pid}/types", json={"type": "detection"})
    assert added.status_code == 201 and added.json()["id"] == "detection"
    box = client.post(f"/api/projects/{pid}/types/detection/classes", json={"name": "Box"}).json()
    assert box["type"] == "detection"
    body = {"image_ids": ids[:2], "class_id": box["id"]}
    assert client.post(f"/api/projects/{pid}/types/detection/labels/bulk", json=body).json()["failed"] == []
    refused = client.delete(f"/api/projects/{pid}/types/detection")
    assert (refused.status_code, refused.json()["code"]) == (409, "type_has_labels")
    assert refused.json()["params"]["count"] == 2 and "2" in refused.json()["detail"]
    assert client.delete(f"/api/projects/{pid}/types/detection", params={"confirm": 1}).status_code == 409
    assert client.delete(f"/api/projects/{pid}/types/detection", params={"confirm": 2}).status_code == 204
    project = client.get(f"/api/projects/{pid}").json()
    assert project["types"] == ["classification"]
    assert "tasks" not in project and "classes" not in project
    last = client.delete(f"/api/projects/{pid}/types/classification")
    assert (last.status_code, last.json()["code"]) == (409, "type_last")


def test_the_texts_of_the_type_errors_are_in_both_languages(client, pid):
    answer = client.get(f"/api/projects/{pid}/types/anomaly", headers={"Accept-Language": "pt-BR"})
    assert "tipo de anotação" in answer.json()["detail"] and "anomaly" in answer.json()["detail"]
    answer = client.get(f"/api/projects/{pid}/types/anomaly", headers={"Accept-Language": "en"})
    assert "annotation type" in answer.json()["detail"]


def test_the_first_defect_class_is_named_in_the_language_of_the_request(client, pid):
    added = client.post(
        f"/api/projects/{pid}/types", json={"type": "anomaly"}, headers={"Accept-Language": "pt-BR"}
    )
    assert [item["name"] for item in added.json()["classes"]] == ["Normal", "Defeito"]
    for language, name in (("pt", "Defeito"), ("en", "Defect")):
        created = client.post(
            "/api/projects",
            json={"name": f"Parts {language}", "types": ["anomaly"]},
            headers={"Accept-Language": language},
        ).json()["id"]
        listed = client.get(f"/api/projects/{created}/types/anomaly").json()
        assert [item["name"] for item in listed["classes"]] == ["Normal", name]


def test_the_anomaly_type_starts_with_normal_and_keeps_it(client, pid):
    added = client.post(f"/api/projects/{pid}/types", json={"type": "anomaly"})
    assert added.status_code == 201
    normal, defect = added.json()["classes"]
    assert (normal["name"], normal["reserved"], defect["name"], defect["reserved"]) == (
        "Normal",
        True,
        "Defect",
        False,
    )
    base = f"/api/projects/{pid}/types/anomaly/classes"
    renamed = client.patch(f"{base}/{normal['id']}", json={"name": "Fine"})
    assert (renamed.status_code, renamed.json()["code"]) == (409, "class_reserved")
    assert client.delete(f"{base}/{normal['id']}").status_code == 409
    assert client.patch(f"{base}/{defect['id']}", json={"name": "Scratch"}).status_code == 200


def test_a_type_without_work_changes_and_keeps_its_classes(client, pid, ids):
    crack = client.post(f"/api/projects/{pid}/types/classification/classes", json={"name": "Crack"}).json()
    changed = client.post(f"/api/projects/{pid}/types/classification/change", json={"type": "anomaly"})
    assert changed.status_code == 200 and changed.json()["id"] == "anomaly"
    names = [(item["name"], item["reserved"]) for item in changed.json()["classes"]]
    assert names == [("Normal", True), ("Crack", False)]
    assert changed.json()["classes"][1]["id"] == crack["id"]
    assert client.get(f"/api/projects/{pid}").json()["types"] == ["anomaly"]
    assert len(client.get(f"/api/projects/{pid}/images").json()["items"]) == len(ids)  # the images stay


def test_a_type_with_labels_or_versions_cannot_change(client, pid, ids):
    crack = client.post(f"/api/projects/{pid}/types/classification/classes", json={"name": "Crack"}).json()
    body = {"image_ids": ids[:1], "class_id": crack["id"]}
    client.post(f"/api/projects/{pid}/types/classification/labels/bulk", json=body)
    assert client.get(f"/api/projects/{pid}/types/classification").json()["changeable"] is False
    refused = client.post(
        f"/api/projects/{pid}/types/classification/change",
        json={"type": "detection"},
        headers={"Accept-Language": "en"},
    )
    assert (refused.status_code, refused.json()["code"]) == (409, "type_not_empty")
    assert "new project" in refused.json()["detail"]
    other = client.post("/api/projects", json={"name": "Parts", "types": ["detection"]}).json()["id"]
    folder = client.app.state.projects.path_of(other)
    write_json(card_path(folder, 1), {"format_version": 1, "number": 1, "type": "detection"})
    assert client.get(f"/api/projects/{other}/types/detection").json()["changeable"] is False
    blocked = client.post(f"/api/projects/{other}/types/detection/change", json={"type": "segmentation"})
    assert blocked.json()["code"] == "type_not_empty"


def test_changing_to_a_type_the_project_has_or_a_missing_one_is_refused(client, pid):
    client.post(f"/api/projects/{pid}/types", json={"type": "detection"})
    taken = client.post(f"/api/projects/{pid}/types/classification/change", json={"type": "detection"})
    assert (taken.status_code, taken.json()["code"]) == (409, "type_exists")
    unknown = client.post(f"/api/projects/{pid}/types/classification/change", json={"type": "keypoints"})
    assert (unknown.status_code, unknown.json()["code"]) == (422, "type_unknown")
    missing = client.post(f"/api/projects/{pid}/types/anomaly/change", json={"type": "segmentation"})
    assert (missing.status_code, missing.json()["code"]) == (404, "type_not_found")


def test_each_type_counts_its_own_images_kept_to_measure(client, pid, ids):
    base = f"/api/projects/{pid}/types"
    crack = client.post(f"{base}/classification/classes", json={"name": "Crack"}).json()
    client.post(f"{base}/classification/labels/bulk", json={"image_ids": ids, "class_id": crack["id"]})
    kept = client.post(f"{base}/classification/labels/reserve", json={"image_ids": ids[:2]})
    assert kept.status_code == 200
    assert client.post(base, json={"type": "detection"}).status_code == 201
    types = {item["id"]: item["references"] for item in client.get(base).json()["types"]}
    assert types == {"classification": 2, "detection": 0}  # kept to measure only in their own type


def test_several_classes_per_image_are_chosen_while_the_type_holds_no_work(client, pid, ids):
    path = f"/api/projects/{pid}/types/classification"
    turned = client.patch(path, json={"multi_label": True})
    assert (turned.status_code, turned.json()["multi_label"]) == (200, True)
    assert client.get(f"/api/projects/{pid}").json()["multi_label"] is True
    crack = client.post(f"{path}/classes", json={"name": "Crack"}).json()
    client.post(f"{path}/labels/bulk", json={"image_ids": ids[:1], "class_id": crack["id"]})
    refused = client.patch(path, json={"multi_label": False})
    assert (refused.status_code, refused.json()["code"]) == (409, "type_not_empty")
    assert (
        client.patch(path, json={"multi_label": True}).status_code == 200
    )  # the same choice changes nothing


def test_only_the_classification_type_has_several_classes_per_image(client):
    other = client.post("/api/projects", json={"name": "Parts", "types": ["classification", "detection"]})
    path = f"/api/projects/{other.json()['id']}/types/detection"
    answer = client.patch(path, json={"multi_label": True})
    assert (answer.status_code, answer.json()["code"]) == (422, "type_not_available")
    assert client.get(path).json()["multi_label"] is False
