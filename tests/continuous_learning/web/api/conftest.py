"""Fixtures shared by the API tests: a project and a few imported images."""

import pytest

WAIT = 10


@pytest.fixture
def pid(client):
    """Create an empty project named Flowers and give its id."""
    return client.post("/api/projects", json={"name": "Flowers"}).json()["id"]


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    """Import three small pictures into the project ``pid`` and give their image ids."""
    folder = tmp_path / "photos"
    for number in range(3):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]
