import pytest

from continuous_learning.web.api.models import auto_learn_api

TYPE = "types/classification"


def url(pid, kind="classification"):
    return f"/api/projects/{pid}/types/{kind}/auto-learn"


def test_the_default_is_off_with_ten(client, pid):
    assert client.get(url(pid)).json() == {"enabled": False, "every": 20}


def test_the_setting_round_trips(client, pid):
    saved = client.put(url(pid), json={"enabled": True, "every": 50})
    assert saved.status_code == 200 and saved.json() == {"enabled": True, "every": 50}
    assert client.get(url(pid)).json() == {"enabled": True, "every": 50}


def test_every_defaults_to_ten_when_left_out(client, pid):
    assert client.put(url(pid), json={"enabled": True}).json() == {"enabled": True, "every": 20}


@pytest.mark.parametrize("every", [4, 1001, 0, -1, "ten", "20", 12.5, True, None])
def test_a_number_out_of_range_is_refused(client, pid, every):
    response = client.put(url(pid), json={"enabled": True, "every": every})
    assert response.status_code == 422
    assert client.get(url(pid)).json() == {"enabled": False, "every": 20}


@pytest.mark.parametrize("enabled", ["yes", "true", 1, 0, None])
def test_a_switch_that_is_not_a_boolean_is_refused(client, pid, enabled):
    response = client.put(url(pid), json={"enabled": enabled, "every": 10})
    assert response.status_code == 422
    assert client.get(url(pid)).json() == {"enabled": False, "every": 20}


def test_a_missing_switch_or_extra_field_is_refused(client, pid):
    assert client.put(url(pid), json={"every": 10}).status_code == 422
    assert client.put(url(pid), json={"enabled": True, "other": 1}).status_code == 422


def test_an_unknown_project_is_not_found(client):
    assert client.get(url("p9999")).status_code == 404


def test_a_type_the_project_does_not_have_is_not_found(client, pid):
    assert client.get(url(pid, "detection")).status_code == 404


def test_a_type_of_boxes_has_the_setting(client, pid):
    assert client.post(f"/api/projects/{pid}/types", json={"type": "detection"}).status_code == 201
    saved = client.put(url(pid, "detection"), json={"enabled": True, "every": 5})
    assert saved.status_code == 200
    assert client.get(url(pid, "detection")).json() == {"enabled": True, "every": 5}


class BrokenCheck:
    def check(self, project_id, annotation_type):
        raise ValueError("cannot check")


def test_switching_on_is_saved_even_when_the_first_check_fails(client, pid, monkeypatch):
    monkeypatch.setattr(auto_learn_api, "auto_learn_of", lambda request: BrokenCheck())
    saved = client.put(url(pid), json={"enabled": True, "every": 30})
    assert saved.status_code == 200 and saved.json() == {"enabled": True, "every": 30}
    assert client.get(url(pid)).json() == {"enabled": True, "every": 30}
