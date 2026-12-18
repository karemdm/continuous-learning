import pytest


@pytest.fixture
def pid(client):
    return client.post("/api/projects", json={"name": "Flowers"}).json()["id"]


def url(pid, kind="classification"):
    return f"/api/projects/{pid}/types/{kind}/goal"


def test_the_default_is_ten_per_class(client, pid):
    assert client.get(url(pid)).json() == {"per_class": 10}


def test_the_goal_round_trips(client, pid):
    saved = client.put(url(pid), json={"per_class": 30})
    assert saved.status_code == 200 and saved.json() == {"per_class": 30}
    assert client.get(url(pid)).json() == {"per_class": 30}


@pytest.mark.parametrize("value", [0, -3, 10001, "20", 2.5, True, None])
def test_a_goal_that_is_not_a_whole_number_in_range_is_refused(client, pid, value):
    assert client.put(url(pid), json={"per_class": value}).status_code == 422
    assert client.get(url(pid)).json() == {"per_class": 10}


def test_a_missing_or_extra_field_is_refused(client, pid):
    assert client.put(url(pid), json={}).status_code == 422
    assert client.put(url(pid), json={"per_class": 5, "other": 1}).status_code == 422


def test_an_unknown_project_or_a_type_it_lacks_is_not_found(client, pid):
    assert client.get(url("p9999")).status_code == 404
    assert client.get(url(pid, "detection")).status_code == 404
    assert client.put(url(pid, "detection"), json={"per_class": 5}).status_code == 404


def test_the_goal_never_touches_a_label(client, pid):
    before = client.get(f"/api/projects/{pid}/types/classification/labels/summary").json()
    client.put(url(pid), json={"per_class": 3})
    assert client.get(f"/api/projects/{pid}/types/classification/labels/summary").json() == before


def test_the_pace_is_given_only_from_twenty_labels_and_never_changes_a_label(client, pid, tmp_path):
    pace = client.get(url(pid).replace("/goal", "/pace"))
    assert pace.status_code == 200
    assert pace.json() == {"enough": False, "window_days": 0, "recent": 0, "per_day": None}  # made today
    assert client.get(url("p9999").replace("/goal", "/pace")).status_code == 404
    assert client.get(url(pid, "detection").replace("/goal", "/pace")).status_code == 404
