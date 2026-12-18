"""Tests of the routes of the image flags and checks."""

import pytest

from continuous_learning.data.media.image_marks import NOTE_MAX

WAIT = 10


@pytest.fixture
def pid(client):
    project = client.post("/api/projects", json={"name": "Flowers"}).json()["id"]
    client.post(f"/api/projects/{project}/types/classification/classes", json={"name": "Rose"})
    client.post(f"/api/projects/{project}/types/classification/classes", json={"name": "Tulip"})
    return project


@pytest.fixture
def ids(client, pid, tmp_path, make_image):
    folder = tmp_path / "photos"
    for number in range(3):
        make_image(folder / f"{number}.jpg", seed=number, size=(80, 60))
    queued = client.post(f"/api/projects/{pid}/images/import-folder", json={"path": str(folder)}).json()
    client.app.state.scheduler.wait(queued["id"], WAIT)
    return [item["id"] for item in client.get(f"/api/projects/{pid}/images").json()["items"]]


def label(client, pid, image_id, class_id="c001"):
    url = f"/api/projects/{pid}/types/classification/labels/{image_id}"
    rev = client.get(url).json()["rev"]
    return client.put(url, json={"class_id": class_id, "rev": rev})


def counts(client, pid):
    return client.get(f"/api/projects/{pid}/types/classification/marks").json()


def test_images_are_flagged_with_a_note_and_unflagged(client, pid, ids):
    url = f"/api/projects/{pid}/flags"
    assert client.post(url + "/add", json={"ids": [ids[0], "nope"], "note": "wrong class"}).json() == {
        "ids": [ids[0]]
    }
    assert client.post(url + "/add", json={"ids": ids[:2]}).json() == {"ids": ids[:2]}
    assert counts(client, pid)["flagged"] == 2
    assert client.post(url + "/remove", json={"ids": ids}).json() == {"ids": ids[:2]}
    assert counts(client, pid)["flagged"] == 0


def test_a_long_note_is_refused(client, pid, ids):
    body = {"ids": ids[:1], "note": "x" * (NOTE_MAX + 1)}
    answer = client.post(f"/api/projects/{pid}/flags/add", json=body)
    assert answer.status_code == 422 and answer.json()["code"] == "flag_note_too_long"


def test_only_labelled_images_are_checked_and_a_new_label_clears_it(client, pid, ids):
    for image_id in ids[:2]:
        assert label(client, pid, image_id).status_code == 200
    url = f"/api/projects/{pid}/types/classification/checked"
    assert client.post(url + "/add", json={"ids": ids}).json() == {"ids": ids[:2]}
    expected = {"flagged": 0, "labeled": 2, "checked": 2, "not_checked": 0, "open_notes": 0}
    assert counts(client, pid) == expected
    assert label(client, pid, ids[0], "c002").status_code == 200
    expected = {"flagged": 0, "labeled": 2, "checked": 1, "not_checked": 1, "open_notes": 0}
    assert counts(client, pid) == expected
    history = client.get(f"/api/projects/{pid}/types/classification/labels/{ids[0]}").json()
    assert [item["class"] for item in history["history"]] == ["c001"]
    assert client.post(url + "/remove", json={"ids": [ids[1]]}).json() == {"ids": [ids[1]]}
    assert counts(client, pid)["checked"] == 0


def test_marks_never_change_the_labels(client, pid, ids):
    label(client, pid, ids[0])
    before = client.get(f"/api/projects/{pid}/types/classification/labels/{ids[0]}").json()
    client.post(f"/api/projects/{pid}/flags/add", json={"ids": ids[:1], "note": "look"})
    client.post(f"/api/projects/{pid}/types/classification/checked/add", json={"ids": ids[:1]})
    assert client.get(f"/api/projects/{pid}/types/classification/labels/{ids[0]}").json() == before


def test_an_unknown_type_or_project_is_a_404(client, pid, ids):
    assert client.post(f"/api/projects/{pid}/types/nope/checked/add", json={"ids": ids}).status_code == 404
    assert client.get("/api/projects/nope/types/classification/marks").status_code == 404
    assert client.post("/api/projects/nope/flags/remove", json={"ids": ids}).status_code == 404


def test_the_counts_follow_the_class_filter_like_the_list_of_images(client, pid, ids):
    assert label(client, pid, ids[0], "c001").status_code == 200
    assert label(client, pid, ids[1], "c002").status_code == 200
    base = f"/api/projects/{pid}"
    client.post(f"{base}/flags/add", json={"ids": ids[:2]})
    client.post(f"{base}/types/classification/checked/add", json={"ids": ids[:1]})
    url = f"{base}/types/classification/marks"
    assert client.get(url).json() == {
        "flagged": 2,
        "labeled": 2,
        "checked": 1,
        "not_checked": 1,
        "open_notes": 0,
    }
    assert client.get(url + "?class_id=c001").json() == {
        "flagged": 1,
        "labeled": 1,
        "checked": 1,
        "not_checked": 0,
        "open_notes": 0,
    }
    both = client.get(url + "?class_id=c001&class_id=c002").json()
    assert both["labeled"] == 2 and both["flagged"] == 2
    assert client.get(url + "?class_id=nope").json()["labeled"] == 0
    many = "&".join(f"class_id=c{number:03d}" for number in range(60))
    assert client.get(url + "?" + many).status_code == 422


def test_the_counts_follow_the_task_and_job_on_screen(client, pid, ids):
    for image_id in ids:
        assert label(client, pid, image_id).status_code == 200
    base = f"/api/projects/{pid}"
    task = client.post(f"{base}/tasks/from-images", json={"image_ids": ids, "job_size": 2}).json()["id"]
    client.post(f"{base}/flags/add", json={"ids": ids})
    url = f"{base}/types/classification/marks"
    assert client.get(f"{url}?task={task}").json()["labeled"] == 3
    second = client.get(f"{url}?task={task}&job=2").json()
    assert second["labeled"] == 1 and second["flagged"] == 1 and second["not_checked"] == 1
    assert client.get(f"{url}?job=2").status_code == 422
    assert client.get(f"{url}?task=99").status_code == 404
