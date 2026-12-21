from tests.continuous_learning.web.api.models.test_models_api import TRIANGLE
from tests.continuous_learning.web.conftest import wait_for_job

from continuous_learning.labeling.shapes.shapes import POLYGON, ShapeInput
from continuous_learning.projects.image_records import Candidate

BASE = "/types/segmentation"


def masks_with_reference(client, tmp_path, make_image, apart=False):
    """A segmentation project: 12 images with a polygon of each class (complete), 12 kept to measure."""
    state = client.app.state
    pid = client.post("/api/projects", json={"name": "Masks", "types": ["segmentation"]}).json()["id"]
    classes = [
        state.classes.add(pid, name, annotation_type="segmentation").id for name in ("Scratch", "Dent")
    ]
    paths = [make_image(tmp_path / "src" / f"{n}.jpg", seed=n, size=(80, 60)) for n in range(25)]
    state.images.ingest(
        pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
    )
    names = {record.name: image_id for image_id, record in state.images.load(pid).items()}
    ids = [names[f"{n}.jpg"] for n in range(25)]
    lower = tuple((x, y + 0.4) for x, y in TRIANGLE)  # a class that does not hide the other one
    shapes = [
        ShapeInput(None, class_id, POLYGON, points=lower if apart and n else TRIANGLE)
        for n, class_id in enumerate(classes)
    ]
    for image_id in ids[:12]:
        state.labels.set_shapes(pid, image_id, shapes, 0, annotation_type="segmentation", complete=True)
    for image_id in ids[12:24]:
        state.labels.import_shape_reference(
            pid, image_id, shapes, True, "measure_all", annotation_type="segmentation"
        )
    return pid, ids


def train(client, pid, family):
    response = client.post(f"/api/projects/{pid}{BASE}/train", json={"family": family, "device": "cpu"})
    assert response.status_code == 202, response.json()
    assert wait_for_job(client, response.json()["id"])["state"] == "done"


def test_the_worst_images_of_objects_are_paged_and_have_no_overlay(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BASE}/models/1"
    assert client.get(f"{base}/measure/images").status_code == 404  # no version yet
    train(client, pid, "fake-instance")
    card = client.get(base).json()
    assert card["measure"]["status"] == "measured" and card["measure"]["output"] == "instance_masks"
    page = client.get(f"{base}/measure/images", params={"limit": 5}).json()
    assert (page["output"], page["total"], len(page["images"])) == ("instance_masks", 12, 5)
    assert page["images"][0]["image_id"] in ids[12:24]
    rest = client.get(f"{base}/measure/images", params={"offset": 10, "limit": 5}).json()
    assert len(rest["images"]) == 2
    refused = client.get(f"{base}/measure/images/{ids[12]}/overlay")
    assert refused.status_code == 404
    assert (refused.json()["code"], refused.json()["params"]["reason"]) == (
        "no_measure_overlay",
        "no_regions",
    )
    other = f"/api/projects/{pid}/types/classification/models/1/measure/images"
    assert client.get(other).status_code == 404


def test_the_overlay_of_regions_compares_the_prediction_with_the_reference_now(client, tmp_path, make_image):
    pid, ids = masks_with_reference(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BASE}/models/1"
    train(client, pid, "fake-semantic")
    card = client.get(base).json()
    assert card["measure"]["output"] == "region_probs" and card["measure"]["miou"]["value"] is not None
    page = client.get(f"{base}/measure/images").json()
    assert page["output"] == "region_probs" and page["images"][0]["classes"]
    shown = client.get(f"{base}/measure/images/{ids[12]}/overlay")
    assert shown.status_code == 200 and shown.headers["content-type"] == "image/png"
    assert shown.content.startswith(b"\x89PNG")
    taught = client.get(f"{base}/measure/images/{ids[0]}/overlay")
    assert taught.json()["params"]["reason"] in ("no_map", "no_reference")
    unknown = client.get(f"{base}/measure/images/nothere/overlay")
    assert unknown.status_code == 404 and unknown.json()["code"] == "no_measure_overlay"


def test_a_version_made_before_its_views_were_kept_says_so(client, tmp_path, make_image):
    pid, _ = masks_with_reference(client, tmp_path, make_image)
    base = f"/api/projects/{pid}{BASE}/models/1"
    train(client, pid, "fake-instance")
    views = client.app.state.images.projects.path_of(pid) / "models" / "m1" / "measure_views.json"
    views.unlink()
    gone = client.get(f"{base}/measure/images")
    assert gone.status_code == 409 and gone.json()["code"] == "errors_not_available"


def test_two_versions_of_objects_are_compared_on_mask_map50_and_never_change_the_current(
    client, tmp_path, make_image
):
    pid, _ = masks_with_reference(client, tmp_path, make_image)
    train(client, pid, "fake-instance")
    train(client, pid, "fake-instance")
    before = client.get(f"/api/projects/{pid}{BASE}/models").json()
    answer = client.get(f"/api/projects/{pid}{BASE}/models/compare", params={"a": 1, "b": 2})
    assert answer.status_code == 200, answer.json()
    result = answer.json()
    assert (result["primary"], result["n"]["images"], result["a"]["model"]) == ("mask_map50", 12, 1)
    assert result["verdict"] in ("no_clear_difference", "better", "worse")
    assert result["difference"]["value"] == 0.0 and result["groups_computed"] in (True, False)
    assert client.get(f"/api/projects/{pid}{BASE}/models").json() == before


def test_two_versions_of_regions_are_compared_on_miou(client, tmp_path, make_image):
    pid, _ = masks_with_reference(client, tmp_path, make_image, apart=True)
    train(client, pid, "fake-semantic")
    train(client, pid, "fake-semantic")
    answer = client.get(f"/api/projects/{pid}{BASE}/models/compare", params={"a": 1, "b": 2})
    assert answer.status_code == 200, answer.json()
    result = answer.json()
    assert (result["primary"], result["n"]["images"], result["verdict"]) == (
        "miou",
        12,
        "no_clear_difference",
    )
    assert result["a"]["miou"] == result["b"]["miou"] and result["difference"]["value"] == 0.0
    assert len(result["classes"]) == 2 and all(row["enough"] for row in result["classes"])


def test_versions_that_cannot_be_compared_say_why(client, tmp_path, make_image):
    pid, _ = masks_with_reference(client, tmp_path, make_image)
    train(client, pid, "fake-instance")
    train(client, pid, "fake-semantic")
    url = f"/api/projects/{pid}{BASE}/models/compare"
    mixed = client.get(url, params={"a": 1, "b": 2})
    assert mixed.status_code == 409 and mixed.json()["params"]["reason"] == "different_output"
    train(client, pid, "fake-instance")
    (client.app.state.projects.path_of(pid) / "models" / "m1" / "measure_matches.json").unlink()
    old = client.get(url, params={"a": 1, "b": 3})
    assert old.status_code == 409 and old.json()["params"]["reason"] == "answers_not_kept"
    assert client.get(url, params={"a": 1, "b": 9}).status_code == 404
