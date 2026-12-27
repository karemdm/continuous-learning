"""Fixtures shared by the image API tests."""

import pytest


@pytest.fixture
def pid(client):
    """Create a project named Flowers with the class Rose and give its id."""
    project = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    client.post(f"/api/projects/{project}/types/classification/classes", json={"name": "Rose"})
    return project
