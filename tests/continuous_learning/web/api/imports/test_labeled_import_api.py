import threading

import pytest
from tests.continuous_learning.web.conftest import wait_for_job

WAIT = 20


def create(client, name="Tiles"):
    response = client.post("/api/projects", json={"name": name})
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.fixture
def pid(client):
    return create(client)


@pytest.fixture
def root(tmp_path, dataset):
    return dataset.build(
        tmp_path / "mt", {"MT_Crack": 3, "MT_Free": 4, "MT_Fray": 2}, inner=("Imgs",), masks=True
    )


def preview(client, pid, root, **body):
    return client.post(f"/api/projects/{pid}/labeled-import/folder/preview", json={"path": str(root), **body})


def class_list(client, pid):
    return client.get(f"/api/projects/{pid}/types/classification/classes").json()["classes"]


def test_preview_lists_the_names_with_counts_levels_and_the_prefix_suggestion(client, pid, root):
    client.post(f"/api/projects/{pid}/types/classification/classes", json={"name": "Free"})
    answer = preview(client, pid, root)
    assert answer.status_code == 200, answer.text
    data = answer.json()
    assert (data["anchor"], data["level"]) == ("root", 1)  # the suggested level: the folder under the root
    assert [(g["name"], g["images"], g["masks"]) for g in data["groups"]] == [
        ("MT_Crack", 3, 3),
        ("MT_Fray", 2, 2),
        ("MT_Free", 4, 4),
    ]
    assert data["total_images"] == 9 and data["total_masks"] == 9 and data["unclassified"] == 0
    assert data["prefix"] == "MT_" and data["strip_prefix"] is False
    assert data["groups"][0]["suggestion"] == {"action": "new", "class_id": None, "name": "MT_Crack"}
    levels = {(item["anchor"], item["level"]) for item in data["levels"]}
    assert ("root", 1) in levels and ("file", 2) not in levels  # the grandparent gives the same classes
    assert data["suggested"]["names"] == 3


def test_preview_with_the_prefix_stripped_matches_the_stripped_names(client, pid, root):
    free = client.post(f"/api/projects/{pid}/types/classification/classes", json={"name": "free"}).json()[
        "id"
    ]
    data = preview(client, pid, root, anchor="file", level=2, strip_prefix=True).json()
    by_name = {group["name"]: group for group in data["groups"]}
    assert data["strip_prefix"] is True and (data["anchor"], data["level"]) == ("file", 2)
    assert by_name["MT_Free"]["suggestion"]["class_id"] == free and by_name["MT_Free"]["label"] == "Free"
    assert by_name["MT_Crack"]["suggestion"]["name"] == "Crack"


def test_preview_copies_nothing(client, pid, root, tmp_path):
    preview(client, pid, root)
    assert client.get(f"/api/projects/{pid}/images").json()["total"] == 0
    assert not (client.app.state.workspace.root / "store").exists()


def test_preview_refuses_a_folder_that_does_not_exist_and_a_bad_level(client, pid, tmp_path, root):
    missing = preview(client, pid, tmp_path / "nope")
    assert missing.status_code == 422 and missing.json()["code"] == "folder_not_found"
    assert preview(client, pid, root, level=0).status_code == 422
    assert preview(client, pid, root, anchor="up", level=1).status_code == 422
    assert (
        client.post("/api/projects/p9999/labeled-import/folder/preview", json={"path": str(root)}).status_code
        == 404
    )


def apply(client, pid, root, choices, **body):
    return client.post(
        f"/api/projects/{pid}/labeled-import/folder",
        json={"path": str(root), "choices": choices, **body},
    )


def test_apply_imports_labels_and_creates_the_classes(client, pid, root):
    existing = client.post(
        f"/api/projects/{pid}/types/classification/classes", json={"name": "Trinca"}
    ).json()["id"]
    choices = [
        {"name": "MT_Crack", "action": "existing", "class_id": existing},
        {"name": "MT_Free", "action": "new", "new_name": "Sem defeito"},
        {"name": "MT_Fray", "action": "ignore"},
    ]
    response = apply(client, pid, root, choices, anchor="file", level=2)
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["kind"] == "import_images" and job["params"]["labeled"] == 1
    assert job["params"]["anchor"] == "file" and job["params"]["level"] == 2
    done = wait_for_job(client, job["id"])
    assert done["state"] == "done"
    assert done["result"]["labels"]["set"] == 7 and done["result"]["labels"]["classes_created"] == [
        "Sem defeito"
    ]
    summary = client.get(f"/api/projects/{pid}/types/classification/labels/summary").json()
    classes = {c["id"]: c["name"] for c in class_list(client, pid)}
    assert {classes[key]: value for key, value in summary["per_class"].items()} == {
        "Trinca": 3,
        "Sem defeito": 4,
    }
    listed = client.get(f"/api/projects/{pid}/images").json()["items"]
    assert {item["label"]["source"] for item in listed} == {"human"}


def test_apply_uses_the_suggested_level_when_none_is_given_and_ignores_unchosen_names(client, pid, root):
    response = apply(client, pid, root, [{"name": "MT_Crack", "action": "new"}])
    done = wait_for_job(client, response.json()["id"])
    assert done["params"]["level"] == 1 and done["result"]["labels"]["set"] == 3
    assert done["result"]["labels"]["skipped"] == 12


def test_apply_replace_option_is_remembered_in_the_job_and_replaces(client, pid, root):
    first = [{"name": "MT_Crack", "action": "new", "new_name": "A"}]
    wait_for_job(client, apply(client, pid, root, first).json()["id"])
    second = [{"name": "MT_Crack", "action": "new", "new_name": "B"}]
    kept = wait_for_job(client, apply(client, pid, root, second).json()["id"])
    assert kept["result"]["labels"]["kept"] == 3 and kept["params"]["conflicts"] == "keep"
    replaced = wait_for_job(client, apply(client, pid, root, second, conflicts="replace").json()["id"])
    assert replaced["result"]["labels"]["replaced"] == 3 and replaced["params"]["conflicts"] == "replace"


def test_apply_with_a_bad_choice_changes_nothing(client, pid, root):
    bad = apply(
        client,
        pid,
        root,
        [{"name": "A", "action": "new"}, {"name": "B", "action": "existing", "class_id": "c9"}],
    )
    assert bad.status_code == 404 and bad.json()["code"] == "class_not_found"
    assert class_list(client, pid) == []
    assert apply(client, pid, root, [{"name": "A", "action": "dance"}]).status_code == 422
    assert (
        apply(client, pid, root, [{"name": "A", "action": "new", "new_name": " "}]).json()["code"]
        == "name_empty"
    )


@pytest.fixture
def table(tmp_path, dataset):
    root = dataset.build(tmp_path / "csvset", {"photos": 4})
    rows = [
        "file;class",
        "photos/0.jpg;Trinca",
        "photos/1.jpg;Trinca",
        "photos/2.jpg;Bolha",
        "photos/gone.jpg;Bolha",
    ]
    text = "\ufeff" + "\n".join(rows) + "\n"
    path = root / "labels.csv"
    path.write_bytes(text.encode("utf-8"))
    return path


def csv_preview(client, pid, path, **body):
    return client.post(f"/api/projects/{pid}/labeled-import/csv/preview", json={"path": str(path), **body})


def test_csv_preview_detects_the_delimiter_columns_and_missing_files(client, pid, table):
    client.post(f"/api/projects/{pid}/types/classification/classes", json={"name": "trinca"})
    answer = csv_preview(client, pid, table)
    assert answer.status_code == 200, answer.text
    data = answer.json()
    assert (data["delimiter"], data["columns"], data["rows"]) == (";", ["file", "class"], 4)
    assert (data["file_column"], data["class_column"]) == ("file", "class")
    assert [(g["name"], g["images"]) for g in data["groups"]] == [("Trinca", 2), ("Bolha", 1)]
    assert data["groups"][0]["suggestion"]["action"] == "existing"
    assert data["missing"] == ["photos/gone.jpg"] and data["missing_count"] == 1
    assert data["total_masks"] == 0 and data["prefix"] is None


def test_csv_preview_proposes_the_first_columns_when_no_name_is_usual(client, pid, tmp_path, table):
    odd = table.parent / "odd.csv"
    odd.write_text(
        "foto_x;tipo_x\n" + "\n".join(f"photos/{n}.jpg;Trinca" for n in range(2)), encoding="utf-8"
    )
    shown = csv_preview(client, pid, odd).json()
    assert (shown["file_column"], shown["class_column"], shown["guessed"]) == ("foto_x", "tipo_x", False)
    portuguese = table.parent / "pt.csv"
    portuguese.write_text("nome_arquivo,r\u00f3tulo\nphotos/0.jpg,Trinca\n", encoding="utf-8")
    known = csv_preview(client, pid, portuguese).json()
    assert (known["file_column"], known["class_column"], known["guessed"]) == (
        "nome_arquivo",
        "r\u00f3tulo",
        True,
    )
    assert known["groups"][0]["name"] == "Trinca"
    one = tmp_path / "one.csv"
    one.write_text("photos\nphotos/0.jpg\n", encoding="utf-8")
    assert csv_preview(client, pid, one).json()["code"] == "csv_too_few_columns"


def test_csv_preview_errors(client, pid, table, tmp_path):
    assert csv_preview(client, pid, tmp_path / "nope.csv").json()["code"] == "file_not_found"
    bad = csv_preview(client, pid, table, file_column="path")
    assert bad.status_code == 422 and bad.json()["code"] == "column_missing"
    assert bad.json()["params"] == {"column": "path", "columns": "file, class"}
    assert "file, class" in bad.json()["detail"]
    assert csv_preview(client, pid, table, delimiter="|").status_code == 422
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    assert csv_preview(client, pid, empty).json()["code"] == "table_not_readable"
    garbage = tmp_path / "garbage.csv"
    garbage.write_bytes(bytes(range(32)) * 4)
    assert csv_preview(client, pid, garbage).json()["code"] == "csv_not_text"


def test_csv_apply_imports_labels_and_reports_the_missing_rows(client, pid, table):
    choices = [
        {"name": "Trinca", "action": "new"},
        {"name": "Bolha", "action": "new", "new_name": "Bolhas"},
    ]
    response = client.post(
        f"/api/projects/{pid}/labeled-import/csv",
        json={"path": str(table), "choices": choices, "delimiter": ";"},
    )
    assert response.status_code == 202, response.text
    done = wait_for_job(client, response.json()["id"])
    assert done["params"]["source"] == "csv" and done["state"] == "done"
    labels = done["result"]["labels"]
    assert labels["set"] == 3 and labels["missing"] == ["photos/gone.jpg"] and labels["missing_count"] == 1
    assert labels["classes_created"] == ["Trinca", "Bolhas"]
    assert done["result"]["counts"]["added"] == 3


def test_a_csv_with_several_classes_per_image_imports_every_class_and_none(client, dataset, tmp_path):
    response = client.post("/api/projects", json={"name": "Scenes", "multi_label": True})
    pid = response.json()["id"]
    root = dataset.build(tmp_path / "scenes", {"photos": 3})
    path = root / "labels.csv"
    rows = "file,class_name\nphotos/0.jpg,Sky;Tree\nphotos/1.jpg,_none\nphotos/2.jpg,Tree\n"
    path.write_text(rows, encoding="utf-8")
    shown = csv_preview(client, pid, path).json()
    assert [(group["name"], group["images"]) for group in shown["groups"]] == [("Sky", 1), ("Tree", 2)]
    assert shown["none_of_these"] == 1
    choices = [{"name": "Sky", "action": "new"}, {"name": "Tree", "action": "new"}]
    response = client.post(
        f"/api/projects/{pid}/labeled-import/csv",
        json={"path": str(path), "choices": choices, "purpose": "teach_all"},
    )
    done = wait_for_job(client, response.json()["id"])
    assert done["state"] == "done" and done["result"]["labels"]["set"] == 3
    names = {item["name"]: item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]}
    found = {name: client.get(labels_url(pid, image)).json() for name, image in names.items()}
    assert {name: [item["class_id"] for item in label["image_classes"]] for name, label in found.items()} == {
        "0.jpg": ["c001", "c002"],
        "1.jpg": [],
        "2.jpg": ["c002"],
    }
    assert found["1.jpg"]["complete"] is True and found["1.jpg"]["state"] == "labeled"


def test_images_kept_to_measure_in_a_project_of_several_classes_keep_their_class_as_a_set(
    client, dataset, tmp_path
):
    pid = client.post("/api/projects", json={"name": "Scenes", "multi_label": True}).json()["id"]
    root = dataset.build(tmp_path / "scenes", {"photos": 2})
    path = root / "labels.csv"
    path.write_text("file,class_name\nphotos/0.jpg,Sky;Tree\nphotos/1.jpg,Tree\n", encoding="utf-8")
    choices = [{"name": "Sky", "action": "new"}, {"name": "Tree", "action": "new"}]
    body = {"path": str(path), "choices": choices, "purpose": "measure_all"}
    queued = client.post(f"/api/projects/{pid}/labeled-import/csv", json=body)
    done = wait_for_job(client, queued.json()["id"])
    assert done["state"] == "done" and done["result"]["labels"]["reference"] == 2
    names = {item["name"]: item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]}
    found = {name: client.app.state.labels.get(pid, image).reference for name, image in names.items()}
    assert {name: reference.classes for name, reference in found.items()} == {
        "0.jpg": ("c001", "c002"),
        "1.jpg": ("c002",),
    }
    assert {reference.marker for reference in found.values()} == {"boxes"}  # what the measure of a set reads


def test_a_folders_export_of_several_classes_per_image_comes_back_with_every_class_and_none(
    client, dataset, tmp_path
):
    pid = client.post("/api/projects", json={"name": "Scenes", "multi_label": True}).json()["id"]
    root = dataset.build(tmp_path / "scenes", {"photos": 3})
    path = root / "labels.csv"
    path.write_text(
        "file,class_name\nphotos/0.jpg,Sky;Tree\nphotos/1.jpg,_none\nphotos/2.jpg,Tree\n", encoding="utf-8"
    )
    choices = [{"name": "Sky", "action": "new"}, {"name": "Tree", "action": "new"}]
    body = {"path": str(path), "choices": choices, "purpose": "teach_all"}
    wait_for_job(client, client.post(f"/api/projects/{pid}/labeled-import/csv", json=body).json()["id"])
    out = tmp_path / "out"
    queued = client.post(f"/api/projects/{pid}/export", json={"folder": str(out), "scope": "labeled"})
    wait_for_job(client, queued.json()["id"])
    other = client.post("/api/projects", json={"name": "Back", "multi_label": True}).json()["id"]
    shown = preview(client, other, out).json()
    assert [(g["name"], g["images"]) for g in shown["groups"]] == [("Sky", 1), ("Tree", 2)]
    assert shown["none_of_these"] == 1
    again = [{"name": "Sky", "action": "new"}, {"name": "Tree", "action": "new"}]
    done = wait_for_job(client, apply(client, other, out, again, purpose="teach_all").json()["id"])
    assert done["state"] == "done" and done["result"]["labels"]["set"] == 3
    names = {item["name"]: item["id"] for item in client.get(f"/api/projects/{other}/images").json()["items"]}
    found = {name: client.get(labels_url(other, image)).json() for name, image in names.items()}
    assert {name: [item["class_id"] for item in label["image_classes"]] for name, label in found.items()} == {
        "0.jpg": ["c001", "c002"],
        "1.jpg": [],
        "2.jpg": ["c002"],
    }
    assert found["1.jpg"]["complete"] is True
    single = client.post("/api/projects", json={"name": "Plain"}).json()["id"]
    assert preview(client, single, out).json()["none_of_these"] == 0


def test_apply_can_import_images_without_a_label(client, pid, tmp_path, dataset, make_image):
    root = dataset.build(tmp_path / "plain", {"_unlabeled": 1, "cats": 1})
    make_image(root / "loose.jpg", seed=5)
    data = preview(client, pid, root).json()
    actions = {group["name"]: group["suggestion"]["action"] for group in data["groups"]}
    assert actions == {"_unlabeled": "unlabeled", "cats": "new"} and data["unclassified"] == 1
    choices = [{"name": "_unlabeled", "action": "unlabeled"}, {"name": "cats", "action": "new"}]
    done = wait_for_job(client, apply(client, pid, root, choices, unclassified="import").json()["id"])
    labels = done["result"]["labels"]
    assert labels["set"] == 1 and labels["unlabeled"] == 2 and labels["skipped"] == 0
    assert client.get(f"/api/projects/{pid}/types/classification/labels/summary").json()["unlabeled"] == 2
    assert apply(client, pid, root, choices, unclassified="maybe").status_code == 422


def test_a_system_folder_is_warned_by_the_preview_and_the_apply_until_confirmed(
    client, tmp_path, dataset, monkeypatch
):
    pid = client.post("/api/projects", json={"name": "Tiles"}).json()["id"]
    root = dataset.build(tmp_path / "src", {"Crack": 2, "Free": 3})
    monkeypatch.setattr("continuous_learning.core.system_folders.system_roots", lambda: [root])
    base = f"/api/projects/{pid}/labeled-import/folder"
    for url, body in ((f"{base}/preview", {"path": str(root)}), (base, {"path": str(root), "choices": []})):
        response = client.post(url, json=body)
        assert response.status_code == 409 and response.json()["code"] == "folder_is_system"
    assert client.post(f"{base}/preview", json={"path": str(root), "confirmed": True}).status_code == 200


def test_the_folder_preview_says_when_the_folder_is_an_export_and_suggests_its_class_level(
    client, pid, tmp_path, dataset
):
    root = dataset.build(tmp_path / "src", {"Crack": 2, "Free": 3}, masks=True)
    choices = [{"name": "Crack", "action": "new"}, {"name": "Free", "action": "new"}]
    wait_for_job(client, apply(client, pid, root, choices).json()["id"])
    out = tmp_path / "out"
    queued = client.post(
        f"/api/projects/{pid}/export", json={"folder": str(out), "scope": "labeled", "masks": True}
    )
    wait_for_job(client, queued.json()["id"])
    other = client.post("/api/projects", json={"name": "Back"}).json()["id"]
    shown = client.post(
        f"/api/projects/{other}/labeled-import/folder/preview", json={"path": str(out)}
    ).json()
    assert (shown["anchor"], shown["level"]) == ("root", 2)
    assert shown["export"] == {
        "layout": "folders",
        "root": str(out.resolve()),
        "csv": str((out / "labels.csv").resolve()),
        "is_root": True,
    }
    assert [(g["name"], g["images"], g["masks"]) for g in shown["groups"]] == [
        ("Crack", 2, 2),
        ("Free", 3, 3),
    ]
    assert (shown["total_images"], shown["total_masks"], shown["masks_unsure"]) == (5, 5, 0)
    assert {"anchor": "root", "level": 2} == {key: shown["suggested"][key] for key in ("anchor", "level")}
    plain = client.post(
        f"/api/projects/{other}/labeled-import/folder/preview", json={"path": str(root)}
    ).json()
    assert plain["export"] is None


def test_apply_with_a_choice_for_an_unknown_name_creates_no_class(client, pid, root):
    choices = [{"name": "MT_Crack", "action": "new", "new_name": "A"}, {"name": "images", "action": "new"}]
    done = wait_for_job(client, apply(client, pid, root, choices).json()["id"])
    assert done["state"] == "done"
    assert [c["name"] for c in class_list(client, pid)] == ["A"]


def test_a_labeled_import_is_refused_while_the_project_has_an_import_and_creates_nothing(client, pid, root):
    started, gate = threading.Event(), threading.Event()

    def hold(context):
        started.set()
        assert gate.wait(WAIT)
        return {}

    client.app.state.scheduler.submit("demo", hold)
    assert started.wait(WAIT)
    first = apply(client, pid, root, [{"name": "MT_Crack", "action": "new", "new_name": "A"}])
    assert first.status_code == 202
    second = apply(client, pid, root, [{"name": "MT_Free", "action": "new", "new_name": "B"}])
    assert second.status_code == 409 and second.json()["code"] == "import_in_progress"
    assert [c["name"] for c in class_list(client, pid)] == ["A"]
    gate.set()
    assert wait_for_job(client, first.json()["id"])["state"] == "done"


def test_the_import_with_classes_goes_to_a_type_of_the_project(client, pid, root):
    missing = preview(client, pid, root, type="detection")
    assert (missing.status_code, missing.json()["code"]) == (404, "type_not_found")
    choices = [{"name": "MT_Crack", "action": "new"}]
    body = {"path": str(root), "choices": choices, "type": "detection"}
    refused = client.post(f"/api/projects/{pid}/labeled-import/folder", json=body)
    assert (refused.status_code, refused.json()["code"]) == (404, "type_not_found")
    body["type"] = "classification"
    done = wait_for_job(
        client, client.post(f"/api/projects/{pid}/labeled-import/folder", json=body).json()["id"]
    )
    assert done["params"]["type"] == "classification" and done["result"]["labels"]["set"] == 3


def test_a_labelled_import_of_a_folder_makes_a_named_task_with_jobs(client, pid, root):
    choices = [{"name": "MT_Crack", "action": "new"}, {"name": "MT_Free", "action": "new"}]
    response = apply(client, pid, root, choices, anchor="file", level=2, task_name="Tiles", job_size=4)
    assert response.status_code == 202, response.text
    done = wait_for_job(client, response.json()["id"])
    assert done["result"]["task"] == {"id": 1, "name": "Tiles", "images": 7, "open": False}
    assert done["params"]["task_name"] == "Tiles" and done["params"]["job_size"] == 4
    jobs = client.get(f"/api/projects/{pid}/tasks/1/jobs").json()["jobs"]
    assert [(j["n"], j["images"], j["labeled"]) for j in jobs] == [(1, 4, 4), (2, 3, 3)]


def test_a_labelled_import_with_a_bad_task_changes_nothing(client, pid, root, table):
    choices = [{"name": "MT_Crack", "action": "new"}]
    bad = apply(client, pid, root, choices, anchor="file", level=2, job_size=0)
    assert bad.status_code == 422 and bad.json()["code"] == "job_size_invalid"
    assert (
        client.get(f"/api/projects/{pid}/types/classification/classes").json()["classes"] == []
    )  # no class was created either
    taken_first = apply(client, pid, root, choices, anchor="file", level=2, task_name="One")
    wait_for_job(client, taken_first.json()["id"])
    again = apply(client, pid, root, choices, anchor="file", level=2, task_name="one")
    assert again.status_code == 409 and again.json()["code"] == "task_name_taken"
    csv_choices = [{"name": "Trinca", "action": "new"}]
    refused = client.post(
        f"/api/projects/{pid}/labeled-import/csv",
        json={"path": str(table), "choices": csv_choices, "delimiter": ";", "task_name": "One"},
    )
    assert refused.status_code == 409 and refused.json()["code"] == "task_name_taken"
    made = client.post(
        f"/api/projects/{pid}/labeled-import/csv",
        json={
            "path": str(table),
            "choices": csv_choices,
            "delimiter": ";",
            "task_name": "Sheet",
            "job_size": 2,
        },
    )
    done = wait_for_job(client, made.json()["id"])
    assert done["result"]["task"]["name"] == "Sheet"
    assert done["result"]["task"]["images"] == done["result"]["counts"]["added"] > 0


def import_with_purpose(client, pid, root, **body):
    choices = [{"name": "MT_Crack", "action": "new"}, {"name": "MT_Free", "action": "new"}]
    response = apply(client, pid, root, choices, anchor="file", level=2, **body)
    assert response.status_code == 202, response.text
    return wait_for_job(client, response.json()["id"])


def labels_url(pid, tail):
    return f"/api/projects/{pid}/types/classification/labels/{tail}"


def test_the_default_teaches_ten_per_class_and_keeps_the_rest_as_reference(client, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "big", {"MT_Crack": 14, "MT_Free": 4}, inner=("Imgs",))
    done = import_with_purpose(client, pid, root)
    labels = done["result"]["labels"]
    assert (labels["purpose"], labels["per_class"], labels["taught"], labels["reference"]) == (
        "teach_some",
        10,
        14,
        4,
    )
    summary = client.get(labels_url(pid, "summary")).json()
    assert summary["labeled"] == 14 and summary["per_class"] == {"c001": 10, "c002": 4}
    assert summary["reference"] == {
        "total": 4,
        "per_class": {"c001": 4, "c002": 0},
        "seen": 0,
        "paired": 0,
        "agree": 0,
        "floor": 10,
    }


def test_the_purpose_and_the_number_per_class_are_chosen_in_the_request(client, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "big", {"MT_Crack": 6, "MT_Free": 6}, inner=("Imgs",))
    done = import_with_purpose(client, pid, root, purpose="teach_some", per_class=2, seed=5)
    assert done["result"]["labels"]["taught"] == 4 and done["result"]["labels"]["seed"] == 5
    assert done["params"]["per_class"] == 2
    other = create(client, "All")
    done = import_with_purpose(client, other, root, purpose="measure_all")
    assert done["result"]["labels"]["reference"] == 12
    assert client.get(labels_url(other, "summary")).json()["labeled"] == 0
    third = create(client, "Teach")
    import_with_purpose(client, third, root, purpose="teach_all")
    assert client.get(labels_url(third, "summary")).json()["reference"]["total"] == 0
    refused = apply(client, pid, root, [], purpose="none")
    assert refused.status_code == 422 and refused.json()["code"] == "invalid_request"
    assert apply(client, pid, root, [], per_class=0).status_code == 422


def test_the_list_filters_by_role_and_shows_the_reference_class_only_when_asked(
    client, pid, tmp_path, dataset
):
    root = dataset.build(tmp_path / "big", {"MT_Crack": 5, "MT_Free": 3}, inner=("Imgs",))
    import_with_purpose(client, pid, root, purpose="teach_some", per_class=2)
    url = f"/api/projects/{pid}/images"
    roles = {
        role: client.get(url, params={"role": role}).json() for role in ("reference", "support", "unlabeled")
    }
    assert {role: data["total"] for role, data in roles.items()} == {
        "reference": 4,
        "support": 4,
        "unlabeled": 0,
    }
    blind = roles["reference"]["items"][0]
    assert blind["label"] is None and blind["reference"] == {"class_id": None, "seen": False, "classes": []}
    shown = client.get(url, params={"role": "reference", "show_reference": True}).json()["items"]
    assert {item["reference"]["class_id"] for item in shown} == {"c001", "c002"}
    assert all(item["reference"] is None for item in roles["support"]["items"])
    assert client.get(url, params={"role": "other"}).status_code == 422


def test_labelling_a_reference_image_takes_it_out_and_the_label_hides_the_reference(
    client, pid, tmp_path, dataset
):
    root = dataset.build(tmp_path / "big", {"MT_Crack": 3, "MT_Free": 3}, inner=("Imgs",))
    import_with_purpose(client, pid, root, purpose="measure_all")
    items = client.get(
        f"/api/projects/{pid}/images", params={"role": "reference", "show_reference": True}
    ).json()["items"]
    first = items[0]
    label = client.get(labels_url(pid, first["id"])).json()
    assert label["state"] == "unlabeled" and label["has_reference"] is True
    assert "reference" not in label and first["reference"]["class_id"] not in str(label)
    wrong = "c002" if first["reference"]["class_id"] == "c001" else "c001"
    put = client.put(labels_url(pid, first["id"]), json={"class_id": wrong, "rev": 0})
    assert put.status_code == 200
    summary = client.get(labels_url(pid, "summary")).json()["reference"]
    assert (summary["total"], summary["seen"], summary["paired"], summary["agree"]) == (5, 1, 1, 0)
    left = client.get(f"/api/projects/{pid}/images", params={"role": "reference"}).json()
    assert left["total"] == 5 and first["id"] not in [item["id"] for item in left["items"]]


def test_promoting_turns_references_into_human_labels_and_reports_the_rest(client, pid, tmp_path, dataset):
    root = dataset.build(tmp_path / "big", {"MT_Crack": 3, "MT_Free": 2}, inner=("Imgs",))
    import_with_purpose(client, pid, root, purpose="measure_all")
    items = client.get(f"/api/projects/{pid}/images", params={"role": "reference"}).json()["items"]
    ids = [item["id"] for item in items]
    client.put(labels_url(pid, ids[0]), json={"class_id": "c001", "rev": 0})
    answer = client.post(labels_url(pid, "promote"), json={"image_ids": ids[:3]})
    assert answer.status_code == 200, answer.text
    data = answer.json()
    assert data["updated"] == ids[1:3]
    assert [(item["image_id"], item["code"]) for item in data["failed"]] == [(ids[0], "no_reference")]
    label = client.get(labels_url(pid, ids[1])).json()
    assert (label["class_id"], label["source"], label["has_reference"]) == ("c001", "human", False)
    assert label["image_classes"][0]["via"] == "import"
    assert client.get(labels_url(pid, "summary")).json()["reference"]["total"] == 2
    bad = client.post(labels_url(pid, "promote"), json={"image_ids": ["x"], "other": 1})
    assert bad.status_code == 422


def test_the_data_folder_of_the_app_is_neither_previewed_nor_imported(client, pid):
    inside = client.app.state.workspace.root
    for response in (preview(client, pid, inside), apply(client, pid, inside, [])):
        assert response.status_code == 422 and response.json()["code"] == "export_folder_inside_workspace"
