import pytest

from continuous_learning.core.errors_projects import ImportInProgress
from continuous_learning.web.api.imports import examples_api

WAIT = 20


@pytest.fixture
def kit(client, example_kit):
    client.app.state.examples = example_kit.build()
    client.app.state.examples_url = example_kit.url
    return example_kit


def wait_for(client, job_id):
    client.app.state.scheduler.wait(job_id, WAIT)
    return client.get(f"/api/jobs/{job_id}").json()


def download(client, consent=True):
    return client.post("/api/examples/tiles/download", json={"consent": consent})


def test_the_catalogue_shows_the_source_and_the_licence_and_never_a_size(client, kit):
    data = client.get("/api/examples").json()["examples"]
    assert [item["id"] for item in data] == ["tiles"]
    item = data[0]
    assert item["licence"] == "CC BY 4.0" and item["source"].startswith("https://") and item["ready"] is False
    assert item["name"]["pt"] == "Pisos" and item["classes"] == ["cracked", "healthy"] and item["images"] == 7
    assert "bytes" not in item and "size" not in item


def test_the_package_catalogue_is_served_without_any_download(client):
    data = client.get("/api/examples").json()["examples"]
    assert [item["id"] for item in data] == ["concrete-surface", "fridge-objects"]
    assert not any(item["ready"] for item in data)
    assert [item["type"] for item in data] == ["classification", "detection"]


def test_a_download_without_consent_is_refused_with_the_licence_to_ask_about(client, kit):
    answer = download(client, consent=False)
    assert answer.status_code == 409 and answer.json()["code"] == "example_consent_required"
    assert answer.json()["params"]["licence"] == "CC BY 4.0" and answer.json()["params"]["source"]
    params = answer.json()["params"]
    assert params["bytes"] > 0 and params["mb"] == round(params["bytes"] / 1_000_000)
    assert client.get("/api/jobs").json()["jobs"] == []


def test_an_unknown_example_is_404(client, kit):
    assert client.post("/api/examples/nope/download", json={"consent": True}).status_code == 404
    assert client.post("/api/examples/nope/project", json={}).status_code == 404


def test_a_project_needs_the_download_first(client, kit):
    answer = client.post("/api/examples/tiles/project", json={})
    assert answer.status_code == 409 and answer.json()["code"] == "example_not_downloaded"
    assert client.get("/api/projects").json()["projects"] == []


def test_download_then_project_imports_the_class_folders_as_a_classification_project(client, kit):
    job = download(client)
    assert job.status_code == 202 and job.json()["kind"] == "example_download"
    assert wait_for(client, job.json()["id"])["state"] == "done"
    assert client.get("/api/examples").json()["examples"][0]["ready"] is True

    made = client.post("/api/examples/tiles/project", json={"language": "pt"})
    assert made.status_code == 201, made.text
    project = made.json()["project"]
    assert project["name"] == "Pisos"
    done = wait_for(client, made.json()["job"]["id"])
    assert done["state"] == "done" and done["params"]["example"] == "tiles"
    classes = client.get(f"/api/projects/{project['id']}/types/classification/classes").json()["classes"]
    assert sorted(item["name"] for item in classes) == ["cracked", "healthy"]
    listing = client.get(f"/api/projects/{project['id']}/images?limit=1&type=classification").json()
    assert listing["total"] == 7


def test_a_second_project_from_the_same_example_gets_a_free_name_and_needs_no_new_download(client, kit):
    wait_for(client, download(client).json()["id"])
    first = client.post("/api/examples/tiles/project", json={"name": "Mine"}).json()
    wait_for(client, first["job"]["id"])
    second = client.post("/api/examples/tiles/project", json={"name": "mine"}).json()
    assert first["project"]["name"] == "Mine" and second["project"]["name"] == "mine 2"
    assert download(client, consent=False).status_code == 202  # ready: no consent asked


def raise_import_in_progress(*_):
    raise ImportInProgress("Pisos")


def test_an_import_that_cannot_be_queued_leaves_no_empty_project(client, kit, monkeypatch):
    wait_for(client, download(client).json()["id"])
    monkeypatch.setattr(examples_api, "import_classes", raise_import_in_progress)
    made = client.post("/api/examples/tiles/project", json={"language": "pt"})
    assert made.status_code == 409
    assert client.get("/api/projects").json()["projects"] == []
    assert not list((client.app.state.workspace.root / "trash").glob("*"))


def test_a_checksum_failure_ends_the_job_with_an_error_and_keeps_nothing(client, kit):
    client.app.state.examples = kit.build(sha256="0" * 64)
    ended = wait_for(client, download(client).json()["id"])
    assert ended["state"] == "failed" and ended["error_code"] == "example_invalid"
    assert client.get("/api/examples").json()["examples"][0]["ready"] is False


def test_a_client_that_probes_gets_the_consent_question_as_a_200_not_a_409(client, kit):
    """A browser logs every 4xx as a console error; the question is not a failure."""
    answer = client.post(
        "/api/examples/tiles/download", json={"consent": False}, headers={"X-Consent-Probe": "1"}
    )
    assert answer.status_code == 200 and answer.headers["X-Consent-Needed"] == "1"
    assert answer.json()["code"] == "example_consent_required"
    assert client.get("/api/jobs").json()["jobs"] == []


def test_the_probe_header_never_hides_a_real_error(client, kit):
    answer = client.post(
        "/api/examples/nope/download", json={"consent": True}, headers={"X-Consent-Probe": "1"}
    )
    assert answer.status_code == 404 and "X-Consent-Needed" not in answer.headers


def test_an_example_teaches_a_few_keeps_a_few_to_measure_and_leaves_the_rest_to_label(client, example_kit):
    labeled = [f"{name}/{name}_{number}.jpg" for name in ("cracked", "healthy") for number in range(4)]
    unlabeled = [f"{name}/{name}_{number}.jpg" for name in ("cracked", "healthy") for number in (4, 5)]
    client.app.state.examples = example_kit.build(
        counts={"cracked": 6, "healthy": 6}, images=12, labeled=labeled, unlabeled=unlabeled, teach=2
    )
    client.app.state.examples_url = example_kit.url
    wait_for(client, download(client).json()["id"])
    made = client.post("/api/examples/tiles/project", json={}).json()
    done = wait_for(client, made["job"]["id"])
    assert done["state"] == "done"
    labels = done["result"]["labels"]
    assert (labels["taught"], labels["reference"], labels["unlabeled"]) == (4, 4, 4)
    classes = client.get(f"/api/projects/{made['project']['id']}/types/classification/classes").json()
    assert sorted(item["name"] for item in classes["classes"]) == ["cracked", "healthy"]
    listing = client.get(f"/api/projects/{made['project']['id']}/images?limit=1&type=classification").json()
    assert listing["total"] == 12


def test_a_detection_example_makes_a_detection_project_with_boxes_and_images_to_label(client, example_kit):
    pinned = {"labeled": [f"img_{number}.jpg" for number in range(6)], "teach": 1}
    unlabeled = ["img_6.jpg", "img_7.jpg"]
    client.app.state.examples = example_kit.build_boxes(count=8, images=8, unlabeled=unlabeled, **pinned)
    client.app.state.examples_url = example_kit.url
    wait_for(client, download(client).json()["id"])
    made = client.post("/api/examples/tiles/project", json={"name": "Boxes"})
    assert made.status_code == 201, made.text
    project = made.json()["project"]
    assert project["types"] == ["detection"]
    done = wait_for(client, made.json()["job"]["id"])
    assert done["state"] == "done", done
    labels = done["result"]["labels"]
    assert (labels["taught"], labels["reference"], labels["unlabeled"]) == (2, 4, 2)
    classes = client.get(f"/api/projects/{project['id']}/types/detection/classes").json()["classes"]
    assert sorted(item["name"] for item in classes) == ["cat", "dog"]
    listing = client.get(f"/api/projects/{project['id']}/images?limit=1&type=detection").json()
    assert listing["total"] == 8


def test_a_project_name_longer_than_any_other_name_is_refused(client, kit):
    made = client.post("/api/examples/tiles/project", json={"name": "x" * 81})
    assert made.status_code == 422
