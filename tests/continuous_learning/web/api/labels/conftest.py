"""Fixtures shared by the label API tests: a project of two classes, four images, the segmentation type."""

import pytest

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
    """Create a project named Flowers with the classes Rose and Tulip and give its id."""
    return make_project(client)


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    """Import four small pictures into the project ``pid`` and give their image ids."""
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
