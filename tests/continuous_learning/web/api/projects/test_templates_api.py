import json

from continuous_learning.web.api.projects.template_support import AUTO_LEARN


def make_project(client, name="Welds", **extra):
    response = client.post("/api/projects", json={"name": name, **extra})
    assert response.status_code == 201, response.text
    return response.json()


def add_class(client, project_id, name, color):
    response = client.post(
        f"/api/projects/{project_id}/types/classification/classes", json={"name": name, "color": color}
    )
    assert response.status_code == 201, response.text


def save(client, project_id, name="Weld check"):
    return client.post("/api/templates", json={"project_id": project_id, "name": name})


def test_no_templates_at_first(client):
    assert client.get("/api/templates").json() == {"templates": []}


def test_save_then_list_gives_the_classes_in_order(client):
    project = make_project(client)
    add_class(client, project["id"], "Porosity", "#112233")
    add_class(client, project["id"], "Crack", "#445566")
    response = save(client, project["id"])
    assert response.status_code == 201
    body = response.json()
    assert (body["id"], body["name"], body["types"]) == ("t0001", "Weld check", ["classification"])
    assert [(c["name"], c["color"]) for c in body["classes"]] == [
        ("Porosity", "#112233"),
        ("Crack", "#445566"),
    ]
    assert client.get("/api/templates").json()["templates"][0]["id"] == "t0001"


def test_save_keeps_the_type_settings(client):
    project = make_project(client)
    add_class(client, project["id"], "A", "#112233")
    put = client.put(
        f"/api/projects/{project['id']}/types/classification/auto-learn", json={"enabled": True, "every": 40}
    )
    assert put.status_code == 200, put.text
    body = save(client, project["id"]).json()
    assert body["settings"]["classification"][AUTO_LEARN] == {"enabled": True, "every": 40}


def test_a_taken_name_and_a_missing_project(client):
    project = make_project(client)
    save(client, project["id"])
    assert save(client, project["id"]).status_code == 409
    assert save(client, "p9999", "Other").status_code == 404


def test_delete_a_template_and_the_error_for_a_missing_one(client):
    project = make_project(client)
    save(client, project["id"])
    assert client.delete("/api/templates/t0001").status_code == 204
    assert client.delete("/api/templates/t0001").json()["code"] == "template_not_found"


def test_create_from_a_template_brings_classes_and_settings_but_no_images(client, settings):
    source = make_project(client)
    add_class(client, source["id"], "Porosity", "#112233")
    add_class(client, source["id"], "Crack", "#445566")
    client.put(
        f"/api/projects/{source['id']}/types/classification/auto-learn", json={"enabled": True, "every": 40}
    )
    save(client, source["id"])
    made = make_project(client, "Plant 2", template="t0001")
    classes = client.get(f"/api/projects/{made['id']}/types/classification/classes").json()["classes"]
    assert [(c["id"], c["name"], c["color"]) for c in classes] == [
        ("c001", "Porosity", "#112233"),
        ("c002", "Crack", "#445566"),
    ]
    setting = client.get(f"/api/projects/{made['id']}/types/classification/auto-learn").json()
    assert setting == {"enabled": True, "every": 40}
    assert client.get(f"/api/projects/{made['id']}/images").json()["total"] == 0


def test_create_from_the_classes_of_another_project_leaves_the_settings(client):
    source = make_project(client, types=["classification", "anomaly"])
    add_class(client, source["id"], "Porosity", "#112233")
    client.put(
        f"/api/projects/{source['id']}/types/classification/auto-learn", json={"enabled": True, "every": 40}
    )
    made = make_project(client, "Copy", classes_from=source["id"])
    assert made["types"] == ["classification", "anomaly"]
    names = [
        c["name"]
        for c in client.get(f"/api/projects/{made['id']}/types/classification/classes").json()["classes"]
    ]
    assert names == ["Porosity"]
    assert (
        client.get(f"/api/projects/{made['id']}/types/classification/auto-learn").json()["enabled"] is False
    )
    anomaly = client.get(f"/api/projects/{made['id']}/types/anomaly/classes").json()["classes"]
    assert anomaly[0]["name"] == "Normal"


def test_a_missing_source_and_a_body_with_two_ways_are_refused(client):
    assert (
        client.post("/api/projects", json={"name": "A", "template": "t0001"}).json()["code"]
        == "template_not_found"
    )
    assert client.post("/api/projects", json={"name": "A", "classes_from": "p9999"}).status_code == 404
    both = client.post("/api/projects", json={"name": "A", "template": "t0001", "types": ["classification"]})
    assert both.status_code == 422


def test_the_draft_of_a_project_shows_what_would_be_kept(client):
    project = make_project(client)
    add_class(client, project["id"], "Porosity", "#112233")
    draft = client.get(f"/api/projects/{project['id']}/template-draft").json()
    assert draft["id"] == "" and draft["classes"][0]["name"] == "Porosity"


def test_the_template_file_is_in_the_home_folder(client, settings):
    project = make_project(client)
    save(client, project["id"])
    path = settings.workspace / "templates" / "t0001.json"
    assert json.loads(path.read_text(encoding="utf-8"))["name"] == "Weld check"
