import pytest


@pytest.fixture
def pid(client):
    return client.post("/api/projects", json={"name": "Parts", "types": ["detection"]}).json()["id"]


def url(pid, kind="detection"):
    return f"/api/projects/{pid}/types/{kind}/evaluate-options"


def test_the_default_is_off(client, pid):
    assert client.get(url(pid)).json() == {"leave_out_difficult": False}


def test_the_choice_round_trips(client, pid):
    saved = client.put(url(pid), json={"leave_out_difficult": True})
    assert saved.status_code == 200 and saved.json() == {"leave_out_difficult": True}
    assert client.get(url(pid)).json() == {"leave_out_difficult": True}
    client.put(url(pid), json={"leave_out_difficult": False})
    assert client.get(url(pid)).json() == {"leave_out_difficult": False}


@pytest.mark.parametrize("value", [1, "true", None])
def test_a_value_that_is_not_true_or_false_is_refused(client, pid, value):
    assert client.put(url(pid), json={"leave_out_difficult": value}).status_code == 422
    assert client.get(url(pid)).json() == {"leave_out_difficult": False}


def test_a_missing_or_extra_field_is_refused(client, pid):
    assert client.put(url(pid), json={}).status_code == 422
    assert client.put(url(pid), json={"leave_out_difficult": True, "other": 1}).status_code == 422


def test_an_unknown_project_or_a_type_it_lacks_is_not_found(client, pid):
    assert client.get(url("p9999")).status_code == 404
    assert client.get(url(pid, "segmentation")).status_code == 404
    assert client.put(url(pid, "segmentation"), json={"leave_out_difficult": True}).status_code == 404
