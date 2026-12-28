"""Fixtures and helpers shared by the curation API tests: a project of two classes and its labels."""

import pytest


@pytest.fixture
def pid(client):
    """Create a project named Flowers with the classes Rose and Tulip and give its id."""
    project = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    for name in ("Rose", "Tulip"):
        client.post(f"/api/projects/{project}/types/classification/classes", json={"name": name})
    return project


def label(client, pid, image_id, class_id="c001"):
    """Label the image ``image_id`` with ``class_id``; give the response."""
    url = f"/api/projects/{pid}/types/classification/labels/{image_id}"
    return client.put(url, json={"class_id": class_id, "rev": 0})
