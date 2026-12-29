import os

import pytest

from continuous_learning import __version__
from continuous_learning.core.workspace import workspace_key


def create(client, name="Flowers", **extra):
    response = client.post("/api/projects", json={"name": name, **extra})
    assert response.status_code == 201, response.text
    return response.json()


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    key = workspace_key(client.app.state.settings.workspace)
    assert response.json() == {"status": "ok", "version": __version__, "log_file": None, "workspace": key}


def test_health_names_the_log_file_once_it_exists(client):
    path = client.app.state.settings.workspace / "logs" / "app.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("a line\n", encoding="utf-8")
    assert client.get("/api/health").json()["log_file"] == str(path)


def test_list_of_an_empty_workspace(client):
    assert client.get("/api/projects").json() == {"projects": [], "damaged": []}


def test_create_project_returns_it_with_defaults(client):
    body = create(client, "  Flowers ", description="Petals")
    assert body["id"] == "p0001"
    assert (body["name"], body["description"], body["types"]) == ("Flowers", "Petals", ["classification"])
    assert "tasks" not in body and "classes" not in body
    assert body["created"] == body["updated"]
    assert body["multi_label"] is False


def test_a_project_with_several_classes_per_image_keeps_the_choice(client, settings):
    body = client.post(
        "/api/projects", json={"name": "Scenes", "types": ["classification"], "multi_label": True}
    )
    assert (body.status_code, body.json()["multi_label"]) == (201, True)
    stored = settings.workspace / "projects" / body.json()["id"] / "project.json"
    assert '"multi_label": true' in stored.read_text(encoding="utf-8")
    assert client.get(f"/api/projects/{body.json()['id']}/types/classification").json()["multi_label"] is True


def test_several_classes_per_image_needs_a_real_boolean(client):
    for value in ("yes", 1):
        body = client.post("/api/projects", json={"name": "Scenes", "multi_label": value})
        assert (body.status_code, body.json()["code"]) == (422, "invalid_request")


def test_list_returns_projects_in_order(client):
    create(client, "A")
    create(client, "B")
    listing = client.get("/api/projects").json()
    assert [p["name"] for p in listing["projects"]] == ["A", "B"]
    assert listing["damaged"] == []


def test_list_survives_a_damaged_project_and_a_folder_without_project_json(client, settings):
    good = create(client, "Good")
    bad = create(client, "Bad")
    (settings.workspace / "projects" / bad["id"] / "project.json").write_text("{oops", encoding="utf-8")
    (settings.workspace / "projects" / "p0099").mkdir()
    response = client.get("/api/projects")
    assert response.status_code == 200
    listing = response.json()
    assert [p["id"] for p in listing["projects"]] == [good["id"]]
    assert listing["damaged"] == [
        {"id": bad["id"], "code": "damaged_file", "file": "project.json"},
        {"id": "p0099", "code": "damaged_file", "file": "project.json"},
    ]
    assert client.post("/api/projects", json={"name": "Still works"}).status_code == 201


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"name": "   "}, 422, "name_empty"),
        ({"name": "x" * 81}, 422, "name_too_long"),
        ({"name": "a\u202eb"}, 422, "name_invalid"),
        ({"name": ".."}, 422, "name_invalid"),
        ({"name": "A", "description": "x" * 501}, 422, "text_too_long"),
        ({"name": "A", "types": ["keypoints"]}, 422, "type_unknown"),
        ({"name": "Taken"}, 409, "name_taken"),
        ({"name": "taken"}, 409, "name_taken"),
        ({}, 422, "invalid_request"),
        ({"name": "A", "unknown": 1}, 422, "invalid_request"),
        ({"name": "A", "types": ["detection"], "multi_label": True}, 422, "multi_label_needs_classification"),
        ({"name": "A", "template": "t0001", "multi_label": True}, 422, "invalid_request"),
    ],
)
def test_create_project_errors(client, body, status, code):
    create(client, "Taken")
    response = client.post("/api/projects", json=body)
    assert response.status_code == status
    assert response.json()["code"] == code


def test_get_project(client):
    created = create(client)
    assert client.get(f"/api/projects/{created['id']}").json() == created


def test_get_unknown_project_is_404(client):
    response = client.get("/api/projects/p0042")
    assert response.status_code == 404
    assert response.json()["code"] == "project_not_found"
    assert response.json()["params"] == {"project": "p0042"}


def test_get_damaged_project_is_a_409_that_names_the_file_and_no_path(client, settings):
    created = create(client)
    (settings.workspace / "projects" / created["id"] / "project.json").write_text("{oops", encoding="utf-8")
    response = client.get(f"/api/projects/{created['id']}")
    assert response.status_code == 409
    assert response.json()["code"] == "damaged_file"
    assert response.json()["params"] == {"file": "project.json"}
    assert str(settings.workspace) not in response.text


@pytest.mark.parametrize("name", ["project.json", "tasks.json", "images.json"])
def test_a_damaged_project_file_is_listed_with_its_name_and_goes_to_the_trash(client, settings, name):
    created = create(client)
    folder = settings.workspace / "projects" / created["id"]
    (folder / name).write_text("{trunc", encoding="utf-8")
    listing = client.get("/api/projects").json()
    assert listing["projects"] == []
    assert listing["damaged"] == [{"id": created["id"], "code": "damaged_file", "file": name}]
    assert client.delete(f"/api/projects/{created['id']}").status_code == 204
    assert not folder.exists() and client.get("/api/projects").json()["damaged"] == []


def test_a_damaged_tasks_file_answers_409_on_the_pages_of_the_project(client, settings):
    created = create(client)
    (settings.workspace / "projects" / created["id"] / "tasks.json").write_text("{trunc", encoding="utf-8")
    response = client.get(f"/api/projects/{created['id']}/tasks")
    assert response.status_code == 409
    assert response.json()["params"] == {"file": "tasks.json"}


def test_patch_project_name_and_description(client):
    created = create(client, description="old")
    renamed = client.patch(f"/api/projects/{created['id']}", json={"name": "Birds"})
    assert renamed.status_code == 200
    assert (renamed.json()["name"], renamed.json()["description"]) == ("Birds", "old")
    described = client.patch(f"/api/projects/{created['id']}", json={"description": "new"})
    assert (described.json()["name"], described.json()["description"]) == ("Birds", "new")
    both = client.patch(f"/api/projects/{created['id']}", json={"name": "Fish", "description": ""})
    assert (both.json()["name"], both.json()["description"]) == ("Fish", "")
    assert both.json()["updated"] >= created["updated"]


def test_patch_project_errors_change_nothing(client):
    created = create(client, "A", description="old")
    create(client, "Taken")
    unknown = client.patch("/api/projects/p0042", json={"name": "x"})
    assert (unknown.status_code, unknown.json()["code"]) == (404, "project_not_found")
    taken = client.patch(f"/api/projects/{created['id']}", json={"name": "taken", "description": "new"})
    assert (taken.status_code, taken.json()["code"]) == (409, "name_taken")
    empty = client.patch(f"/api/projects/{created['id']}", json={"name": " "})
    assert (empty.status_code, empty.json()["code"]) == (422, "name_empty")
    wrong = client.patch(f"/api/projects/{created['id']}", json={"name": 1})
    assert (wrong.status_code, wrong.json()["code"]) == (422, "invalid_request")
    assert client.get(f"/api/projects/{created['id']}").json() == created


def test_delete_project_moves_it_to_the_trash(client, settings):
    created = create(client)
    response = client.delete(f"/api/projects/{created['id']}")
    assert response.status_code == 204 and response.content == b""
    assert client.get("/api/projects").json()["projects"] == []
    assert client.get(f"/api/projects/{created['id']}").status_code == 404
    assert len(list((settings.workspace / "trash").iterdir())) == 1


def test_delete_unknown_project_is_404(client):
    assert client.delete("/api/projects/p0042").json()["code"] == "project_not_found"


def test_delete_busy_project_is_409(client, app):
    created = create(client)
    app.state.projects.mark_busy(created["id"], "job j1")
    response = client.delete(f"/api/projects/{created['id']}")
    assert response.status_code == 409
    assert response.json()["code"] == "project_busy"
    assert response.json()["params"] == {
        "project": "Flowers",
        "project_id": created["id"],
        "reason": "job j1",
    }
    assert created["id"] not in response.json()["detail"] and "Flowers" in response.json()["detail"]
    app.state.projects.clear_busy(created["id"], "job j1")
    assert client.delete(f"/api/projects/{created['id']}").status_code == 204


def test_classes_of_a_new_project_are_empty(client):
    created = create(client)
    response = client.get(f"/api/projects/{created['id']}/types/classification/classes")
    assert response.status_code == 200 and response.json() == {"classes": []}


def test_list_classes_of_unknown_project_is_404(client):
    assert (
        client.get("/api/projects/p0042/types/classification/classes").json()["code"] == "project_not_found"
    )


def test_create_class_with_the_next_palette_colour_or_a_chosen_one(client):
    project_id = create(client)["id"]
    first = client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": " Rose "})
    assert first.status_code == 201
    assert first.json() == {
        "id": "c001",
        "name": "Rose",
        "color": "#1f5fbf",
        "type": "classification",
        "reserved": False,
        "description": "",
    }
    second = client.post(
        f"/api/projects/{project_id}/types/classification/classes", json={"name": "Tulip", "color": "#112233"}
    )
    assert second.json() == {
        "id": "c002",
        "name": "Tulip",
        "color": "#112233",
        "type": "classification",
        "reserved": False,
        "description": "",
    }
    listed = client.get(f"/api/projects/{project_id}/types/classification/classes").json()["classes"]
    assert [c["id"] for c in listed] == ["c001", "c002"]


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"name": ""}, 422, "name_empty"),
        ({"name": "x" * 81}, 422, "name_too_long"),
        ({"name": "rose"}, 409, "name_taken"),
        ({"name": "Daisy", "color": "red"}, 422, "invalid_color"),
        ({"color": "#112233"}, 422, "invalid_request"),
    ],
)
def test_create_class_errors(client, body, status, code):
    project_id = create(client)["id"]
    client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": "Rose"})
    response = client.post(f"/api/projects/{project_id}/types/classification/classes", json=body)
    assert response.status_code == status
    assert response.json()["code"] == code


def test_create_class_in_unknown_project_is_404(client):
    response = client.post("/api/projects/p0042/types/classification/classes", json={"name": "Rose"})
    assert (response.status_code, response.json()["code"]) == (404, "project_not_found")


def test_patch_class_name_and_colour(client):
    project_id = create(client)["id"]
    client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": "Rose"})
    url = f"/api/projects/{project_id}/types/classification/classes/c001"
    assert client.patch(url, json={"name": "Tulip"}).json() == {
        "id": "c001",
        "name": "Tulip",
        "color": "#1f5fbf",
        "type": "classification",
        "reserved": False,
        "description": "",
    }
    assert client.patch(url, json={"color": "#445566"}).json() == {
        "id": "c001",
        "name": "Tulip",
        "color": "#445566",
        "type": "classification",
        "reserved": False,
        "description": "",
    }
    both = client.patch(url, json={"name": "Daisy", "color": "#ABCDEF"})
    assert both.json()["color"] == "#abcdef"  # lower case


def test_patch_class_errors_change_nothing(client):
    project_id = create(client)["id"]
    client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": "Rose"})
    client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": "Tulip"})
    url = f"/api/projects/{project_id}/types/classification/classes/c001"
    assert client.patch(url, json={"name": "tulip"}).json()["code"] == "name_taken"
    assert client.patch(url, json={"name": "Ok", "color": "red"}).json()["code"] == "invalid_color"
    assert client.patch(url, json={"name": ""}).json()["code"] == "name_empty"
    assert client.patch(
        f"/api/projects/{project_id}/types/classification/classes/c099", json={"name": "x"}
    ).json()["code"] == ("class_not_found")
    assert (
        client.patch("/api/projects/p0042/types/classification/classes/c001", json={"name": "x"}).status_code
        == 404
    )
    assert (
        client.get(f"/api/projects/{project_id}/types/classification/classes").json()["classes"][0]["name"]
        == "Rose"
    )


def test_delete_class(client):
    project_id = create(client)["id"]
    client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": "Rose"})
    client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": "Tulip"})
    response = client.delete(f"/api/projects/{project_id}/types/classification/classes/c001")
    assert response.status_code == 204 and response.content == b""
    assert [
        c["id"]
        for c in client.get(f"/api/projects/{project_id}/types/classification/classes").json()["classes"]
    ] == ["c002"]
    again = client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": "Daisy"})
    assert again.json()["id"] == "c003"  # ids are never reused


def test_delete_class_errors(client, app):
    project_id = create(client)["id"]
    client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": "Rose"})
    missing = client.delete(f"/api/projects/{project_id}/types/classification/classes/c099")
    assert (missing.status_code, missing.json()["code"]) == (404, "class_not_found")
    assert (
        client.delete("/api/projects/p0042/types/classification/classes/c001").json()["code"]
        == "project_not_found"
    )
    app.state.classes.count_labels = lambda project, item, annotation_type: 3
    in_use = client.delete(f"/api/projects/{project_id}/types/classification/classes/c001")
    assert (in_use.status_code, in_use.json()["code"]) == (409, "class_in_use")
    assert in_use.json()["params"] == {"name": "Rose", "count": 3}
    app.state.projects.mark_busy(project_id, "job j2")
    app.state.classes.count_labels = lambda project, item, annotation_type: 0
    busy = client.delete(f"/api/projects/{project_id}/types/classification/classes/c001")
    assert (busy.status_code, busy.json()["code"]) == (409, "project_busy")


def test_reorder_classes(client):
    project_id = create(client)["id"]
    for name in ("Rose", "Tulip", "Daisy"):
        client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": name})
    url = f"/api/projects/{project_id}/types/classification/classes/order"
    response = client.put(url, json={"order": ["c003", "c001", "c002"]})
    assert response.status_code == 200
    assert [c["id"] for c in response.json()] == ["c003", "c001", "c002"]
    assert [
        c["id"]
        for c in client.get(f"/api/projects/{project_id}/types/classification/classes").json()["classes"]
    ] == [
        "c003",
        "c001",
        "c002",
    ]


def test_rename_classes_swaps_names(client):
    project_id = create(client)["id"]
    for name in ("Rose", "Tulip"):
        client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": name})
    url = f"/api/projects/{project_id}/types/classification/classes/names"
    response = client.put(url, json={"names": {"c001": "Tulip", "c002": "Rose"}})
    assert response.status_code == 200
    assert [(c["id"], c["name"]) for c in response.json()] == [("c001", "Tulip"), ("c002", "Rose")]
    response = client.put(url, json={"names": {"c001": "rose"}})
    assert (response.status_code, response.json()["code"]) == (409, "name_taken")


def test_reorder_classes_errors(client):
    project_id = create(client)["id"]
    for name in ("Rose", "Tulip"):
        client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": name})
    url = f"/api/projects/{project_id}/types/classification/classes/order"
    for order in (["c001"], ["c001", "c001"], ["c001", "c002", "c003"], ["c001", "cXXX"], []):
        response = client.put(url, json={"order": order})
        assert (response.status_code, response.json()["code"]) == (422, "invalid_class_order")
    assert client.put(url, json={"order": "c001"}).json()["code"] == "invalid_request"
    assert (
        client.put("/api/projects/p0042/types/classification/classes/order", json={"order": []}).status_code
        == 404
    )
    assert [
        c["id"]
        for c in client.get(f"/api/projects/{project_id}/types/classification/classes").json()["classes"]
    ] == ["c001", "c002"]


def test_a_missing_project_is_told_without_its_id_in_both_languages(client):
    for header, word in (("en", "does not exist"), ("pt-BR", "não existe")):
        response = client.get("/api/projects/p9999", headers={"Accept-Language": header})
        assert response.status_code == 404 and response.json()["params"] == {"project": "p9999"}
        assert word in response.json()["detail"] and "p9999" not in response.json()["detail"]


def test_create_with_types_and_the_removed_task_field(client):
    assert create(client, "A", types=["classification"])["types"] == ["classification"]
    old = client.post("/api/projects", json={"name": "B", "task": "classification"})
    assert (old.status_code, old.json()["code"]) == (422, "invalid_request")
    empty = client.post("/api/projects", json={"name": "C", "types": []})
    assert (empty.status_code, empty.json()["code"]) == (422, "type_required")
    blank = client.post("/api/projects", json={"name": "C", "types": [""]})
    assert (blank.status_code, blank.json()["code"]) == (422, "type_unknown")


def test_the_classes_of_a_type_are_listed_changed_ordered_and_deleted(client):
    project_id = create(client)["id"]
    base = f"/api/projects/{project_id}/types/classification/classes"
    rose = client.post(base, json={"name": "Rose"}).json()
    tulip = client.post(base, json={"name": "Tulip"}).json()
    assert client.get(base).json() == {"classes": [rose, tulip]}
    assert client.patch(f"{base}/{rose['id']}", json={"name": "Daisy"}).json()["name"] == "Daisy"
    assert [c["id"] for c in client.put(f"{base}/order", json={"order": ["c002", "c001"]}).json()] == [
        "c002",
        "c001",
    ]
    assert client.delete(f"{base}/c002").status_code == 204
    other = client.get(f"/api/projects/{project_id}/types/detection/classes")
    assert (other.status_code, other.json()["code"]) == (404, "type_not_found")
    assert (
        client.post(f"/api/projects/{project_id}/types/detection/classes", json={"name": "X"}).status_code
        == 404
    )


def test_patch_sets_the_labeling_instructions_and_the_description_of_a_class(client):
    project_id = create(client)["id"]
    client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": "Rose"})
    saved = client.patch(f"/api/projects/{project_id}", json={"instructions": "Label the main flower."})
    assert saved.status_code == 200 and saved.json()["instructions"] == "Label the main flower."
    assert client.get(f"/api/projects/{project_id}").json()["instructions"] == "Label the main flower."
    url = f"/api/projects/{project_id}/types/classification/classes/c001"
    assert client.patch(url, json={"description": "Red petals"}).json()["description"] == "Red petals"
    listed = client.get(f"/api/projects/{project_id}/types/classification/classes").json()["classes"]
    assert listed[0]["description"] == "Red petals"


def test_too_long_instructions_or_description_change_nothing(client):
    project_id = create(client)["id"]
    client.post(f"/api/projects/{project_id}/types/classification/classes", json={"name": "Rose"})
    refused = client.patch(f"/api/projects/{project_id}", json={"name": "Other", "instructions": "x" * 5001})
    assert refused.status_code == 422
    assert client.get(f"/api/projects/{project_id}").json()["name"] != "Other"
    url = f"/api/projects/{project_id}/types/classification/classes/c001"
    assert client.patch(url, json={"name": "Tulip", "description": "x" * 301}).status_code == 422
    assert (
        client.get(f"/api/projects/{project_id}/types/classification/classes").json()["classes"][0]["name"]
        == "Rose"
    )


def test_a_project_shows_the_time_of_its_last_data_write_as_updated(client):
    body = create(client)
    folder = client.app.state.settings.workspace / "projects" / body["id"]
    stamp = 4_000_000_000
    (folder / "tags.json").write_text("{}", encoding="utf-8")
    os.utime(folder / "tags.json", (stamp, stamp))
    assert client.get(f"/api/projects/{body['id']}").json()["updated"].startswith("2096")
    assert client.get("/api/projects").json()["projects"][0]["updated"].startswith("2096")
