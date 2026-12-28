"""Fixtures and helpers shared by the image API tests: projects, a folder of pictures, masks."""

import pytest
from PIL import Image


@pytest.fixture
def pid(client):
    """Create a project named Flowers with the class Rose and give its id."""
    project = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    client.post(f"/api/projects/{project}/types/classification/classes", json={"name": "Rose"})
    return project


def create(client, name="Flowers"):
    """Create a project named ``name`` and give its id."""
    response = client.post("/api/projects", json={"name": name})
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.fixture
def folder(tmp_path, make_image):
    """A folder of four 120x80 pictures."""
    root = tmp_path / "photos"
    for number in range(4):
        make_image(root / f"{number}.jpg", seed=number, size=(120, 80))
    return root


def import_folder(client, pid, path, **headers):
    """Ask to import the pictures of ``path`` into the project ``pid``; give the response."""
    return client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(path)}, headers=headers)


def write_mask(path, size=(120, 80)):
    """Write an all-zero (empty) mask of ``size`` at ``path`` and give the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, 0).save(path)
    return path
