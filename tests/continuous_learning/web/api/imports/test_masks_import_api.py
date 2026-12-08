import numpy as np
import pytest
from PIL import Image

from continuous_learning.core.storage import write_json
from continuous_learning.data.media.image_records import ImageRecord, MaskRef

WAIT = 20
SEGMENTATION = "segmentation"
WIDTH, HEIGHT = 40, 30


@pytest.fixture
def pid(client):
    """A project of instances (Cell, Dust) with two images whose paired masks have values 0, 1 and 2."""
    created = client.post("/api/projects", json={"name": "Cells", "types": [SEGMENTATION]}).json()
    for name in ("Cell", "Dust"):
        client.post(f"/api/projects/{created['id']}/types/{SEGMENTATION}/classes", json={"name": name})
    state = client.app.state
    records = {}
    for number in (1, 2):
        pixels = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        pixels[2:8, 2:10] = 1
        pixels[10:20, 20:35] = number
        mask_id = f"{number:02d}" + "cd" * 7
        path = state.images.mask_path(mask_id, ".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(path)
        image_id = f"{number:016x}"
        records[image_id] = ImageRecord(
            image_id,
            f"{number}.jpg",
            (),
            ".jpg",
            "x",
            10,
            WIDTH,
            HEIGHT,
            "2026-01-01",
            "g",
            (MaskRef(mask_id, ".png", f"{number}.png"),),
        )
    data = {"format_version": 1, "images": {key: item.to_json() for key, item in records.items()}}
    write_json(state.projects.path_of(created["id"]) / "images.json", data)
    return created["id"]


def test_the_values_are_listed_then_the_masks_become_labels(client, pid):
    url = f"/api/projects/{pid}/types/{SEGMENTATION}/paired-masks"
    listed = client.get(url)
    assert listed.status_code == 200
    assert listed.json() == {
        "type": SEGMENTATION,
        "values": [{"value": 0, "images": 2}, {"value": 1, "images": 2}, {"value": 2, "images": 1}],
    }
    body = {
        "values": [{"value": 1, "class_id": "c001"}, {"value": 2, "class_id": "c002"}],
        "purpose": "teach_all",
    }
    queued = client.post(url, json=body)
    assert queued.status_code == 202
    client.app.state.scheduler.wait(queued.json()["id"], WAIT)
    job = client.get(f"/api/jobs/{queued.json()['id']}").json()
    assert job["state"] == "done" and job["result"]["labels"]["taught"] == 2
    summary = client.get(f"/api/projects/{pid}/types/{SEGMENTATION}/labels/summary").json()
    assert summary["boxes_per_class"] == {"c001": 3, "c002": 1} and summary["status"]["complete"] == 2


def test_a_bad_mapping_or_type_is_refused(client, pid):
    url = f"/api/projects/{pid}/types/{SEGMENTATION}/paired-masks"
    twice = {"values": [{"value": 1, "class_id": "c001"}, {"value": 1, "class_id": "c002"}]}
    assert client.post(url, json=twice).json()["code"] == "invalid_request"
    assert client.post(url, json={"values": []}).status_code == 422
    unknown = client.post(url, json={"values": [{"value": 1, "class_id": "c999"}]})
    assert unknown.status_code == 404
    other = client.get(f"/api/projects/{pid}/types/classification/paired-masks")
    assert other.status_code in (404, 422)
