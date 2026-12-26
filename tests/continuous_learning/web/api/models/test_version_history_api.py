"""Tests of version_history_api."""

from continuous_learning.ml.versions.models import write_card

CARD = {
    "type": "classification",
    "family": "memory",
    "approach": "memory",
    "support": {"n": 1, "per_class": {}},
}


def make_project(client):
    pid = client.post("/api/projects", json={"name": "H"}).json()["id"]
    project_dir = client.app.state.projects.path_of(pid)
    write_card(project_dir, 1, {**CARD, "job": "j1"})
    write_card(project_dir, 2, {**CARD, "job": "j2"})
    return pid, f"/api/projects/{pid}/types/classification"


def test_making_current_deleting_and_auto_learn_are_written_in_the_history(client):
    pid, base = make_project(client)
    assert client.post(f"{base}/models/1/current").status_code == 200
    assert client.post(f"{base}/models/2/current").status_code == 200
    assert client.delete(f"{base}/models/1").status_code == 200
    assert client.put(f"{base}/auto-learn", json={"enabled": True, "every": 20}).status_code == 200
    assert (
        client.put(f"{base}/auto-learn", json={"enabled": True, "every": 30}).status_code == 200
    )  # still on
    answer = client.get(f"/api/projects/{pid}/version-history", params={"type": "classification"}).json()
    written = [(event["event"], event["version"]) for event in answer["events"] if event["event"] != "made"]
    assert written == [("auto_learn_on", None), ("deleted", 1), ("current", 2), ("current", 1)]
    assert [event["version"] for event in answer["events"] if event["event"] == "made"] == [2]


def test_a_note_is_kept_per_version_and_goes_with_it(client):
    pid, base = make_project(client)
    response = client.put(f"{base}/models/1/note", json={"note": " baseline "})
    assert response.json() == {"number": 1, "note": "baseline"}
    assert client.get(f"/api/projects/{pid}/version-history").json()["notes"] == {"1": "baseline"}
    assert client.put(f"{base}/models/1/note", json={"note": "x" * 301}).json()["code"] == "text_too_long"
    assert client.put(f"{base}/models/9/note", json={"note": "a"}).status_code == 404
    client.delete(f"{base}/models/1")
    assert client.get(f"/api/projects/{pid}/version-history").json()["notes"] == {}


def test_an_unknown_type_is_refused(client):
    pid, _ = make_project(client)
    assert client.get(f"/api/projects/{pid}/version-history", params={"type": "nope"}).status_code == 404
