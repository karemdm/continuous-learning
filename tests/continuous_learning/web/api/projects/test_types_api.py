import pytest

from continuous_learning.labeling.classes import filters as labels_module
from continuous_learning.projects import annotation_types as types_module
from continuous_learning.projects import project_models as projects_module

WAIT = 10


@pytest.fixture
def with_detection(monkeypatch):
    """Make ``detection`` available (and able to take image classes), as a later release will."""
    available = ("classification", "detection")
    monkeypatch.setattr(projects_module, "AVAILABLE_TYPES", available)
    monkeypatch.setattr(types_module, "AVAILABLE_TYPES", available)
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


def test_the_catalogue_says_which_types_can_be_added(client):
    kinds = client.get("/api/types").json()
    assert kinds[0] == {"id": "classification", "available": True}
    available = {kind["id"]: kind["available"] for kind in kinds}
    assert (
        available["detection"] is True
        and available["anomaly"] is True
        and available["segmentation"] is True
        and available["segmentation"] is True
    )


def test_a_new_project_has_the_classification_type(client, pid):
    assert client.get(f"/api/projects/{pid}/types").json() == [
        {"id": "classification", "available": True, "classes": [], "labeled": 0}
    ]
    assert client.get(f"/api/projects/{pid}/types/classification").json()["labeled"] == 0
    missing = client.get(f"/api/projects/{pid}/types/detection")
    assert (missing.status_code, missing.json()["code"]) == (404, "type_not_found")
    assert missing.json()["params"] == {"type": "detection"}


def test_adding_a_type_that_is_not_available_is_422(client, pid):
    answer = client.post(f"/api/projects/{pid}/types", json={"type": "keypoints"})
    assert (answer.status_code, answer.json()["code"]) == (422, "type_not_available")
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
