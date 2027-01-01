"""Tests of shape_labels_api."""

import base64

import numpy as np

from continuous_learning.labeling.shapes.mask_pixels import decode_png, encode_png, rle_encode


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


def test_semantic_regions_are_read_per_class(client, pid, ids, masks):
    url = masks
    whole = {"class_id": "c005", "kind": "polygon", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}
    left = {"class_id": "c006", "kind": "polygon", "points": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}
    assert client.put(f"{url}/{ids[0]}/shapes", json={"rev": 0, "shapes": [whole, left]}).status_code == 200
    regions = client.get(f"{url}/{ids[0]}/regions").json()
    assert regions == {"image_id": ids[0], "regions": {"c005": 0.5, "c006": 0.5}}
    assert client.get(f"/api/projects/{pid}/types/classification/labels/{ids[0]}/regions").status_code == 422


def test_a_shape_takes_a_track_and_keeps_it_when_the_client_leaves_it_out(client, pid, ids, masks):
    ring = [[0.1, 0.1], [0.5, 0.1], [0.3, 0.6]]
    first = {"rev": 0, "shapes": [{"class_id": "c003", "kind": "polygon", "points": ring, "track": 4}]}
    saved = client.put(f"{masks}/{ids[0]}/shapes", json=first).json()
    assert saved["objects"][0]["track"] == 4
    again = {"rev": 1, "shapes": [{"id": "o1", "class_id": "c003", "kind": "polygon", "points": ring}]}
    assert client.put(f"{masks}/{ids[0]}/shapes", json=again).json()["objects"][0]["track"] == 4
