"""Tests of web.api.maps_api."""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.anomaly.anomaly import Threshold, map_values
from continuous_learning.ml.anomaly.scores import MAPS_FOLDER
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.versions.models import read_card, version_dir

WAIT = 60


TYPE = "types/classification"


ANOMALY_TYPE = "types/anomaly"


FAKE_ANOMALY = Path(__file__).parents[3] / "ml" / "fake_anomaly.py"


def poll(client, job_id):
    deadline = time.monotonic() + WAIT
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not end")


def anomaly_families():
    """The in-tree catalogue where ``ano-anomalydino`` runs the fake anomaly worker on the fake component."""
    families = Families()
    real = families.families["ano-anomalydino"]
    families.families[real.id] = replace(
        real,
        worker=FAKE_ANOMALY,
        requires=(),
        components=("fakenet",),
        variants=({"id": "tiny", "label": "Tiny", "default_for": ["cpu"]},),
    )
    return families


def write_part(path, seed, defect=False):
    rng = np.random.default_rng(seed)
    pixels = np.full((32, 32, 3), 120.0) + rng.normal(0, 4, size=(32, 32, 3))
    if defect:
        pixels[8:24, 8:24] = (240, 20, 20)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(path)


@pytest.fixture
def parts(client, tmp_path, fake_components):
    """An anomaly project: ten Normal views in five parts, three defects and four images nobody labelled."""
    client.app.state.components = fake_components
    client.app.state.families = anomaly_families()
    pid = client.post("/api/projects", json={"name": "Parts"}).json()["id"]
    classes = client.post(f"/api/projects/{pid}/types", json={"type": "anomaly"}).json()["classes"]
    for number in range(10):
        write_part(tmp_path / "parts" / f"p{number // 2}" / f"n{number}.png", number)
    for number in range(3):
        write_part(tmp_path / "parts" / f"d{number}" / f"d{number}.png", 100 + number, defect=True)
    for number in range(4):
        write_part(tmp_path / "parts" / f"u{number}" / f"u{number}.png", 200 + number, defect=number % 2 == 1)
    job = client.post(
        f"/api/projects/{pid}/images/import-folder", json={"path": str(tmp_path / "parts")}
    ).json()
    assert poll(client, job["id"])["state"] == "done"
    by_name = {item["name"]: item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]}
    return pid, by_name, classes[0]["id"], classes[1]["id"]


def label_anomaly(client, pid, image_ids, class_id):
    done = client.post(
        f"/api/projects/{pid}/{ANOMALY_TYPE}/labels/bulk", json={"image_ids": image_ids, "class_id": class_id}
    )
    assert done.status_code == 200 and done.json()["failed"] == []


def test_the_anomaly_learn_writes_a_version_and_the_maps_of_the_images_nobody_labelled(client, parts):
    pid, by_name, normal, defect = parts
    label_anomaly(client, pid, [by_name[f"n{number}.png"] for number in range(10)], normal)
    label_anomaly(client, pid, [by_name[f"d{number}.png"] for number in range(3)], defect)
    response = client.post(f"/api/projects/{pid}/{ANOMALY_TYPE}/learn", json={"component": "fakenet"})
    assert response.status_code == 202, response.json()
    job = poll(client, response.json()["id"])
    assert (job["kind"], job["state"]) == ("learn_and_suggest", "done"), job
    models = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/models").json()
    assert models["models"][0]["artefact"]["kind"] == "bank" and models["state"]["reason"] is None
    shown = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/maps/{by_name['u1.png']}")
    assert shown.status_code == 200
    answer = shown.json()
    rows, columns = answer["grid"]
    assert answer["image_id"] == by_name["u1.png"] and len(answer["values"]) == rows * columns
    assert all(0.0 <= value <= 1.0 for value in answer["values"])
    gone = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/maps/{by_name['n0.png']}")
    assert (gone.status_code, gone.json()["code"]) == (404, "no_anomaly_map")
    assert gone.json()["params"]["reason"] == "labeled"  # maps are made for the images still to label


def test_the_map_of_an_image_kept_to_measure_is_never_shown(client, parts):
    pid, by_name, _, defect = parts
    client.app.state.labels.import_reference(
        pid, by_name["u1.png"], defect, "measure_some", annotation_type="anomaly"
    )
    refused = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/maps/{by_name['u1.png']}")
    assert (refused.status_code, refused.json()["code"]) == (404, "no_anomaly_map")
    assert refused.json()["params"]["reason"] == "kept_to_measure"


def test_the_map_route_needs_a_version_and_the_anomaly_type(client, parts):
    pid, by_name, _, _ = parts
    none = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/maps/{by_name['u0.png']}")
    assert (none.status_code, none.json()["params"]["reason"]) == (404, "no_version")
    client.post(f"/api/projects/{pid}/types", json={"type": "classification"})
    wrong = client.get(f"/api/projects/{pid}/{TYPE}/maps/{by_name['u0.png']}")
    assert wrong.status_code == 422


def learn_parts(client, pid, by_name, normal, defect):
    label_anomaly(client, pid, [by_name[f"n{number}.png"] for number in range(10)], normal)
    label_anomaly(client, pid, [by_name[f"d{number}.png"] for number in range(3)], defect)
    client.app.state.labels.import_reference(
        pid, by_name["u1.png"], defect, "measure_some", annotation_type="anomaly"
    )
    response = client.post(f"/api/projects/{pid}/{ANOMALY_TYPE}/learn", json={"component": "fakenet"})
    assert poll(client, response.json()["id"])["state"] == "done"


def test_the_map_of_an_image_is_on_the_scale_of_the_version_that_suggests(client, parts):
    pid, by_name, normal, defect = parts
    learn_parts(client, pid, by_name, normal, defect)
    shown = client.get(f"/api/projects/{pid}/{ANOMALY_TYPE}/maps/{by_name['u0.png']}").json()
    project_dir = client.app.state.projects.path_of(pid)
    levels = read_card(project_dir, shown["model"])["levels"]
    path = version_dir(project_dir, shown["model"]) / MAPS_FOLDER / f"{by_name['u0.png']}.npy"
    patches = np.load(path).astype(np.float64)
    threshold = Threshold(levels["threshold"], levels["median"], int(levels["normal_images"]))
    expected = map_values(patches, threshold)
    assert shown["values"] == [round(float(value), 3) for value in expected.reshape(-1)]
