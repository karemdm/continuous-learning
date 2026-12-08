"""Tests of shape_labels_api."""

import base64

import numpy as np
import pytest

from continuous_learning.labeling.shapes.mask_pixels import decode_png, encode_png, rle_encode

WAIT = 10


def make_project(client):
    pid = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    for name in ("Rose", "Tulip"):
        assert (
            client.post(f"/api/projects/{pid}/types/classification/classes", json={"name": name}).status_code
            == 201
        )
    return pid


@pytest.fixture
def pid(client):
    return make_project(client)


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(4):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    items = client.get(f"/api/projects/{pid}/images").json()["items"]
    return [item["id"] for item in items]


@pytest.fixture
def masks(client, pid):
    """Add the segmentation type with four classes (c003 to c006); give the base URL of its labels."""
    assert client.post(f"/api/projects/{pid}/types", json={"type": "segmentation"}).status_code == 201
    for name in ("Cell", "Dust", "Stain", "Rust"):
        added = client.post(f"/api/projects/{pid}/types/segmentation/classes", json={"name": name})
        assert added.status_code == 201
    return f"/api/projects/{pid}/types/segmentation/labels"


def png_text(pixels):
    return base64.b64encode(encode_png(pixels)).decode()


def test_polygons_and_masks_are_saved_served_counted_and_converted(client, pid, ids, masks):
    url = masks
    pixels = np.zeros((60, 80), dtype=bool)
    pixels[10:30, 20:60] = True
    body = {
        "rev": 0,
        "complete": True,
        "shapes": [
            {"class_id": "c003", "kind": "polygon", "points": [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]]},
            {"class_id": "c004", "kind": "mask", "png": png_text(pixels)},
            {"class_id": "c004", "kind": "mask", "rle": rle_encode(pixels)},
        ],
    }
    saved = client.put(f"{url}/{ids[0]}/shapes", json=body)
    assert saved.status_code == 200
    label = saved.json()
    assert (label["rev"], label["type"], label["complete"]) == (1, "segmentation", True)
    assert [item["kind"] for item in label["objects"]] == ["polygon", "mask", "mask"]
    served = client.get(f"{url}/{ids[0]}/masks/o2.png")
    assert served.status_code == 200 and served.headers["content-type"] == "image/png"
    assert np.array_equal(decode_png(served.content, 80, 60), pixels)
    assert client.get(f"{url}/{ids[0]}/masks/o1.png").status_code == 422  # a polygon has no file
    kept = {"rev": 1, "complete": True, "shapes": [{"id": "o2", "class_id": "c004", "kind": "mask"}]}
    assert client.put(f"{url}/{ids[0]}/shapes", json=kept).json()["rev"] == 2
    summary = client.get(f"{url}/summary").json()
    assert summary["boxes_per_class"] == {"c003": 0, "c004": 1, "c005": 0, "c006": 0}
    assert summary["status"]["complete"] == 1
    converted = client.post(f"{url}/{ids[0]}/shapes/o2/convert", json={"rev": 2, "to": "polygon"})
    assert converted.status_code == 200 and converted.json()["objects"][0]["kind"] == "polygon"
    stale = client.post(f"{url}/{ids[0]}/shapes/o2/convert", json={"rev": 2, "to": "mask"})
    assert stale.status_code == 409 and stale.json()["params"]["current"]["type"] == "segmentation"
    too_far = client.post(f"{url}/{ids[0]}/shapes/o2/convert", json={"rev": 3, "to": "mask", "tolerance": 99})
    assert too_far.status_code == 422


def test_semantic_regions_are_read_per_class(client, pid, ids, masks):
    url = masks
    whole = {"class_id": "c005", "kind": "polygon", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}
    left = {"class_id": "c006", "kind": "polygon", "points": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}
    assert client.put(f"{url}/{ids[0]}/shapes", json={"rev": 0, "shapes": [whole, left]}).status_code == 200
    regions = client.get(f"{url}/{ids[0]}/regions").json()
    assert regions == {"image_id": ids[0], "regions": {"c005": 0.5, "c006": 0.5}}
    assert client.get(f"/api/projects/{pid}/types/classification/labels/{ids[0]}/regions").status_code == 422
