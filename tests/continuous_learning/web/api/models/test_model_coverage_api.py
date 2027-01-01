"""Tests of model_coverage_api."""

from tests.continuous_learning.web.api.models.conftest import classification_project
from tests.continuous_learning.web.api.models.test_model_threshold_api import anomaly_version

from continuous_learning.ml.versions.models import reserve_number, write_card
from continuous_learning.ml.versions.versions import write_answers


def test_the_coverage_of_a_classifier_and_its_refusals(client, tmp_path, colour_image):
    pid, truth = classification_project(client, tmp_path, colour_image)
    project_dir = client.app.state.projects.path_of(pid)
    number = reserve_number(project_dir)
    write_card(project_dir, number, {"type": "classification", "head": {"margin_threshold": 0.5}})
    answers = {
        image_id: {"class": right, "margin": n / 40, "level": "likely"}
        for n, (image_id, (right, _, _)) in enumerate(sorted(truth.items()))
    }
    write_answers(project_dir, number, answers)
    base = f"/api/projects/{pid}/types/classification/models/{number}/coverage"
    found = client.get(base, params={"target": 0.9}).json()
    assert found["status"] == "measured" and found["n"] == 40 and found["current"]["level"] == 0.5
    assert found["target"]["reachable"] and found["curve"][0]["level"] > found["curve"][-1]["level"]
    assert client.get(base, params={"target": 1.5}).status_code == 422
    assert client.get(base.replace(f"/{number}/", "/99/")).status_code == 404
    empty = reserve_number(project_dir)
    write_card(project_dir, empty, {"type": "classification"})
    refused = client.get(base.replace(f"/{number}/", f"/{empty}/"))
    assert refused.status_code == 409 and refused.json()["code"] == "coverage_not_available"


def test_a_level_of_the_curve_is_kept_for_the_next_round_and_forgotten(client, tmp_path, colour_image):
    pid, truth = classification_project(client, tmp_path, colour_image)
    project_dir = client.app.state.projects.path_of(pid)
    number = reserve_number(project_dir)
    write_card(project_dir, number, {"type": "classification", "head": {"margin_threshold": 0.5}})
    answers = {
        image_id: {"class": right, "margin": n / 40, "level": "likely"}
        for n, (image_id, (right, _, _)) in enumerate(sorted(truth.items()))
    }
    write_answers(project_dir, number, answers)
    base = f"/api/projects/{pid}/types/classification/models/{number}"
    row = client.get(f"{base}/coverage").json()["curve"][0]
    kept = client.put(f"{base}/likely-level", json={"level": row["level"], "target": 0.9})
    assert kept.status_code == 200 and kept.json()["likely_choice"]["n"] == row["n"]
    assert client.get(base).json()["likely_choice"]["target"] == 0.9
    assert client.get(f"/api/projects/{pid}/types/classification/models/current").json()["current"] is None
    wrong = client.put(f"{base}/likely-level", json={"level": 42.0})
    assert wrong.status_code == 422 and wrong.json()["code"] == "likely_level_not_on_curve"
    assert client.put(f"{base}/likely-level", json={"level": 0.1, "target": 2}).status_code == 422
    assert client.delete(f"{base}/likely-level").json() == {"model": number, "cleared": True}
    assert "likely_choice" not in client.get(base).json()
    assert client.delete(base.replace(f"/{number}", "/99") + "/likely-level").status_code == 404


def test_the_coverage_of_an_anomaly_version_counts_the_parts_kept_to_measure(client, tmp_path, colour_image):
    _, base = anomaly_version(client, tmp_path, colour_image)
    found = client.get(f"{base}/coverage")
    body = found.json()
    assert found.status_code == 200 and (body["status"], body["source"], body["n"]) == (
        "measured",
        "reference",
        24,
    )
