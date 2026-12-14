"""Tests of model_coverage_api."""

from tests.continuous_learning.web.api.models.test_model_groups_api import classification_project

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
