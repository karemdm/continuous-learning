"""Tests of web.api.maps_api."""

import numpy as np
from tests.continuous_learning.web.conftest import ANOMALY_TYPE, label_anomaly, learn_parts, wait_for_job

from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.ml.anomaly.anomaly import Threshold, map_values
from continuous_learning.ml.anomaly.scores import MAPS_FOLDER
from continuous_learning.ml.versions.models import read_card, version_dir

TYPE = "types/classification"


def test_the_anomaly_learn_writes_a_version_and_the_maps_of_the_images_nobody_labelled(client, parts):
    pid, by_name, normal, defect = parts
    label_anomaly(client, pid, [by_name[f"n{number}.png"] for number in range(10)], normal)
    label_anomaly(client, pid, [by_name[f"d{number}.png"] for number in range(3)], defect)
    response = client.post(f"/api/projects/{pid}/{ANOMALY_TYPE}/learn", json={"component": "fakenet"})
    assert response.status_code == 202, response.json()
    job = wait_for_job(client, response.json()["id"])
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
    client.app.state.labels.import_references(
        pid, [ClassImport(by_name["u1.png"], defect)], "measure_some", annotation_type="anomaly"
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
