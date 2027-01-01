"""Tests of model_threshold_api."""

from tests.continuous_learning.web.api.models.conftest import classification_project

from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.ml.anomaly.compare_anomaly import write_reference_scores
from continuous_learning.ml.anomaly.learn_state import normal_class
from continuous_learning.ml.versions.models import reserve_number, write_card
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.project_models import ANOMALY


def anomaly_version(client, tmp_path, colour_image, count=24):
    """Make an anomaly project with half its images kept to measure as defects and one version.

    Args:
        client: the test client.
        tmp_path: the temporary folder.
        colour_image: the image factory.
        count: how many images.

    Returns:
        The project id and the address of the version.
    """
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "Parts"}).json()["id"]
    state.projects.add_type(pid, ANOMALY)
    normal = normal_class(state.projects.get(pid))
    defect = next(item.id for item in state.projects.get(pid).classes_of(ANOMALY) if not item.reserved)
    paths = [colour_image(tmp_path / "src" / f"{n}.png", n % 2, n) for n in range(count)]
    state.images.ingest(pid, [Candidate(p, p.name, "src") for p in paths], lambda *_: None, lambda: False)
    ids = sorted(state.images.load(pid))
    for index, image_id in enumerate(ids):
        label = defect if index % 2 else normal
        state.labels.import_references(
            pid, [ClassImport(image_id, label)], "measure_some", annotation_type=ANOMALY
        )
    project_dir = state.projects.path_of(pid)
    number = reserve_number(project_dir)
    write_card(project_dir, number, {"type": ANOMALY, "levels": {"threshold": 0.9}})
    # defect images score 0.5 + 0.02 * index, Normal images 0.01 * index: a threshold of 0.9 finds few defects
    scores = {image_id: (index % 2) * 0.5 + 0.02 * index for index, image_id in enumerate(ids)}
    write_reference_scores(project_dir, number, scores)
    return pid, f"/api/projects/{pid}/types/{ANOMALY}/models/{number}"


def test_the_threshold_of_a_version_is_previewed_by_a_goal(client, tmp_path, colour_image):
    _, base = anomaly_version(client, tmp_path, colour_image)
    found = client.get(f"{base}/threshold", params={"goal": "defects", "target": 0.9}).json()
    assert found["status"] == "measured" and found["n"] == 24 and found["abnormal"] == 12
    assert found["current"]["defects_found"]["hits"] < 12
    assert found["preview"]["defects_found"]["hits"] >= 11
    curve = found["roc"]
    assert len(curve["flagged"]) == len(curve["found"]) == 25
    assert curve["found"][-1] == curve["flagged"][-1] == 1
    calm = client.get(f"{base}/threshold", params={"goal": "false_alarms", "target": 0}).json()
    assert calm["preview"]["normal_flagged"]["hits"] == 0
    assert client.get(f"{base}/threshold", params={"goal": "other", "target": 0.5}).status_code == 422
    assert client.get(base.replace("/models/1", "/models/99") + "/threshold").status_code == 404


def test_a_goal_is_kept_with_the_version_and_forgotten(client, tmp_path, colour_image):
    pid, base = anomaly_version(client, tmp_path, colour_image)
    kept = client.put(f"{base}/threshold", json={"goal": "defects", "target": 0.75})
    assert kept.status_code == 200 and kept.json()["threshold_choice"]["measured"] == 24
    assert client.get(base).json()["threshold_choice"]["goal"] == "defects"
    assert client.get(f"/api/projects/{pid}/types/{ANOMALY}/models/current").json()["current"] is None
    assert client.put(f"{base}/threshold", json={"goal": "defects", "target": 2}).status_code == 422
    assert client.delete(f"{base}/threshold").json() == {"model": 1, "cleared": True}
    assert "threshold_choice" not in client.get(base).json()


def test_too_few_images_kept_to_measure_give_no_preview(client, tmp_path, colour_image):
    _, base = anomaly_version(client, tmp_path, colour_image, count=12)
    found = client.get(f"{base}/threshold", params={"goal": "defects", "target": 0.9}).json()
    assert found["status"] == "not_enough_data" and "preview" not in found and "roc" not in found
    refused = client.put(f"{base}/threshold", json={"goal": "defects", "target": 0.9})
    assert refused.status_code == 409 and refused.json()["params"]["reason"] == "not_enough_data"


def test_only_an_anomaly_version_has_a_threshold_to_read(client, tmp_path, colour_image):
    pid, _ = classification_project(client, tmp_path, colour_image)
    project_dir = client.app.state.projects.path_of(pid)
    number = reserve_number(project_dir)
    write_card(project_dir, number, {"type": "classification"})
    found = client.get(f"/api/projects/{pid}/types/classification/models/{number}/threshold")
    assert found.status_code == 409 and found.json()["code"] == "coverage_not_available"
