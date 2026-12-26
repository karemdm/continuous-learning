import numpy as np
import pytest
from tests.continuous_learning.web.conftest import wait_for_job

from continuous_learning.ml.embeddings.embed import choose_extractor
from continuous_learning.ml.embeddings.embeddings import EmbeddingStore
from continuous_learning.projects.image_records import Candidate
from continuous_learning.web.api.models import auto_learn_state
from continuous_learning.web.api.models.auto_learn_state import after_label_write, auto_out

TYPE = "types/classification"
NAMES = ("Rose", "Tulip", "Daisy")


@pytest.fixture
def project(client, tmp_path, fake_components, colour_image):
    """Three classes, 14 embedded images each, 36 labelled by a person and a first version made by hand."""
    state = client.app.state
    state.components = fake_components
    pid = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    classes = [
        client.post(f"/api/projects/{pid}/{TYPE}/classes", json={"name": name}).json()["id"] for name in NAMES
    ]
    paths, kinds = [], []
    for kind in range(3):
        for number in range(14):
            paths.append(colour_image(tmp_path / "src" / f"{kind}-{number}.png", kind, kind * 100 + number))
            kinds.append(kind)
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    names = {record.name: image_id for image_id, record in state.images.load(pid).items()}
    ids = [names[path.name] for path in paths]
    rng = np.random.default_rng(1)
    centres = np.random.default_rng(99).normal(size=(3, 48))
    rows = centres[kinds] + 0.12 * rng.normal(size=(len(ids), 48))
    rows = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)
    extractor = choose_extractor(fake_components.get("fakenet"), None, "cpu")
    EmbeddingStore(state.workspace.root, extractor.fingerprint).add(ids, rows)
    waiting = []
    for number in range(14):
        for kind in range(3):
            waiting.append((ids[kind * 14 + number], classes[kind]))
    first, rest = waiting[:36], waiting[36:]
    for image_id, class_id in first:
        state.labels.set_class(pid, image_id, class_id, 0)
    response = client.post(
        f"/api/projects/{pid}/{TYPE}/learn", json={"family": "cls-memory-dinov2", "component": "fakenet"}
    )
    assert wait_for_job(client, response.json()["id"])["state"] == "done"
    return pid, rest


def label(client, pid, image_id, class_id):
    return client.put(
        f"/api/projects/{pid}/{TYPE}/labels/{image_id}",
        json={"class_id": class_id, "rev": 0, "source": "human"},
    )


def auto(client, pid):
    return client.get(f"/api/projects/{pid}/{TYPE}/models").json()["state"]["auto"]


def automatic_jobs(client, pid):
    jobs = client.get("/api/jobs", params={"project": pid}).json()["jobs"]
    return [job for job in jobs if job["params"].get("origin") == "auto"]


def test_the_models_state_carries_the_auto_block_and_it_is_off_by_default(client, project):
    pid, _ = project
    assert (
        auto(client, pid)["state"] == "off"
        and auto(client, pid)["every"] == 20
        and auto(client, pid)["enabled"] is False
    )


def test_labels_count_and_the_fifth_one_queues_a_learning_with_origin_auto(client, project):
    pid, rest = project
    client.put(f"/api/projects/{pid}/{TYPE}/auto-learn", json={"enabled": True, "every": 5})
    assert (auto(client, pid)["state"], auto(client, pid)["count"]) == ("counting", 0)
    for image_id, class_id in rest[:4]:
        assert label(client, pid, image_id, class_id).status_code == 200
    assert (auto(client, pid)["state"], auto(client, pid)["count"]) == ("counting", 4)
    assert automatic_jobs(client, pid) == []
    image_id, class_id = rest[4]
    assert label(client, pid, image_id, class_id).status_code == 200
    (job,) = automatic_jobs(client, pid)
    assert job["kind"] == "learn_and_suggest" and wait_for_job(client, job["id"])["state"] == "done"
    models = client.get(f"/api/projects/{pid}/{TYPE}/models").json()
    assert [card["number"] for card in models["models"]] == [2, 1]
    assert models["state"]["auto"]["count"] == 0
    runs = client.get(f"/api/projects/{pid}/{TYPE}/runs").json()["runs"]
    assert {run["model"]: run["origin"] for run in runs} == {1: "train", 2: "auto"}


def test_a_refused_write_does_not_look_at_the_type(client, project):
    pid, rest = project
    for image_id, class_id in rest[:5]:  # five new examples, written without the routes
        client.app.state.labels.set_class(pid, image_id, class_id, 0)
    client.put(f"/api/projects/{pid}/{TYPE}/auto-learn", json={"enabled": True, "every": 6})
    assert label(client, pid, rest[5][0], "c999").status_code >= 400
    assert automatic_jobs(client, pid) == []
    assert label(client, pid, rest[5][0], rest[5][1]).status_code == 200
    assert len(automatic_jobs(client, pid)) == 1


def test_promoting_references_counts_and_queues_a_learning(client, project):
    pid, rest = project
    store = client.app.state.labels
    for image_id, class_id in rest[:5]:
        store.set_class(pid, image_id, class_id, 0)
    kept = [image_id for image_id, _ in rest[:5]]
    store.reserve(pid, kept)  # kept to measure: references, no longer examples
    client.put(f"/api/projects/{pid}/{TYPE}/auto-learn", json={"enabled": True, "every": 5})
    assert automatic_jobs(client, pid) == []
    promoted = client.post(f"/api/projects/{pid}/{TYPE}/labels/promote", json={"image_ids": kept})
    assert promoted.status_code == 200 and sorted(promoted.json()["updated"]) == sorted(kept)
    (job,) = automatic_jobs(client, pid)
    assert wait_for_job(client, job["id"])["state"] == "done"


def test_turning_it_on_with_enough_new_examples_starts_at_once(client, project):
    pid, rest = project
    for image_id, class_id in rest[:5]:  # five new examples, written while it was off
        client.app.state.labels.set_class(pid, image_id, class_id, 0)
    assert (
        client.put(f"/api/projects/{pid}/{TYPE}/auto-learn", json={"enabled": True, "every": 6}).status_code
        == 200
    )
    assert automatic_jobs(client, pid) == []
    client.put(f"/api/projects/{pid}/{TYPE}/auto-learn", json={"enabled": True, "every": 5})
    (job,) = automatic_jobs(client, pid)
    assert wait_for_job(client, job["id"])["state"] == "done"


def test_turning_it_off_never_starts_anything(client, project):
    pid, rest = project
    for image_id, class_id in rest[:5]:
        client.app.state.labels.set_class(pid, image_id, class_id, 0)
    client.put(f"/api/projects/{pid}/{TYPE}/auto-learn", json={"enabled": False, "every": 5})
    assert automatic_jobs(client, pid) == []


def test_boxes_have_no_auto_block_without_the_type_and_one_with_it(client, project):
    pid, _ = project
    assert client.get(f"/api/projects/{pid}/types/detection/models").status_code == 404
    assert client.post(f"/api/projects/{pid}/types", json={"type": "detection"}).status_code == 201
    client.put(f"/api/projects/{pid}/types/detection/auto-learn", json={"enabled": True, "every": 5})
    auto = client.get(f"/api/projects/{pid}/types/detection/models").json()["state"]["auto"]
    assert (auto["state"], auto["support"]) == ("below_min", 0)


def test_the_anomaly_type_has_an_auto_block_and_a_normal_label_looks_at_it(client, project):
    pid, rest = project
    assert client.post(f"/api/projects/{pid}/types", json={"type": "anomaly"}).status_code == 201
    client.put(f"/api/projects/{pid}/types/anomaly/auto-learn", json={"enabled": True, "every": 5})
    found = client.get(f"/api/projects/{pid}/types/anomaly/models").json()["state"]["auto"]
    assert (found["state"], found["support"]) == ("below_min", 0)
    classes = client.get(f"/api/projects/{pid}/types/anomaly/classes").json()["classes"]
    normal = next(item["id"] for item in classes if item["reserved"])
    written = client.put(
        f"/api/projects/{pid}/types/anomaly/labels/{rest[0][0]}",
        json={"class_id": normal, "rev": 0, "source": "human"},
    )
    assert written.status_code == 200
    found = client.get(f"/api/projects/{pid}/types/anomaly/models").json()["state"]["auto"]
    assert (found["state"], found["support"]) == ("below_min", 1)


class RefusingCheck:
    """Stands for the auto-learning checker: records the checks asked and fails each one."""

    def __init__(self):
        self.asked = []

    def check(self, project_id, annotation_type):
        self.asked.append((project_id, annotation_type))
        raise OSError("disk")


def test_a_type_without_learning_on_its_own_has_no_state_and_is_never_checked(monkeypatch):
    checker = RefusingCheck()
    monkeypatch.setattr(auto_learn_state, "auto_learn_of", lambda request: checker)
    assert auto_out(None, "p0001", "keypoints") is None
    assert list(after_label_write(None, "p0001", "keypoints")) == [None]
    assert checker.asked == []


def test_a_failed_check_never_fails_the_label_write(monkeypatch):
    checker = RefusingCheck()
    monkeypatch.setattr(auto_learn_state, "auto_learn_of", lambda request: checker)
    assert list(after_label_write(None, "p0001", "classification")) == [None]
    assert checker.asked == [("p0001", "classification")]
