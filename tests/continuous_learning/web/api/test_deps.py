from starlette.requests import Request

from continuous_learning.web.api import deps

STATE_NAMES = {
    "labels": deps.get_labels,
    "images": deps.get_images,
    "tags": deps.get_tags,
    "projects": deps.get_projects,
    "classes": deps.get_classes,
    "tasks": deps.get_tasks,
    "scheduler": deps.get_scheduler,
    "examples": deps.get_examples,
    "devices": deps.get_devices,
    "families": deps.get_families,
    "components": deps.get_components,
    "types": deps.get_types,
    "sam_helpers": deps.get_sam_helpers,
}


def test_each_getter_gives_what_the_application_kept(client, app):
    for name, getter in STATE_NAMES.items():
        request = Request({"type": "http", "app": app})
        assert getter(request) is getattr(app.state, name)


def test_the_checked_type_is_the_path_type_of_a_project_that_has_it(client):
    pid = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    assert client.get(f"/api/projects/{pid}/types/classification/auto-learn").status_code == 200


def test_the_checked_type_refuses_an_unknown_project_and_a_type_the_project_lacks(client):
    pid = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    missing = client.get(f"/api/projects/{pid}/types/detection/auto-learn")
    assert missing.status_code == 404 and missing.json()["code"] == "type_not_found"
    gone = client.get("/api/projects/p9999/types/classification/auto-learn")
    assert gone.status_code == 404 and gone.json()["code"] == "project_not_found"


def test_checked_type_returns_the_type_when_the_project_has_it(client, app):
    projects = app.state.projects
    project = projects.get(client.post("/api/projects", json={"name": "Flowers"}).json()["id"])
    assert deps.checked_type(project.id, "classification", projects) == "classification"


def test_the_workspace_root_is_the_folder_of_the_open_workspace(client, app):
    assert deps.workspace_root(Request({"type": "http", "app": app})) == app.state.workspace.root
