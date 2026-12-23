import dataclasses

import pytest
from fastapi.testclient import TestClient

from continuous_learning.web.app import create_app
from continuous_learning.web.guard import UNSAFE_METHODS, allowed_hosts, is_own_origin

PORT = 8096  # same as conftest.py
BASE_URL = f"http://127.0.0.1:{PORT}"

OWN = f"http://127.0.0.1:{PORT}"
OWN_LOCALHOST = f"http://localhost:{PORT}"
FOREIGN = "http://evil.example"


def test_allowed_hosts_are_loopback_with_the_port():
    assert allowed_hosts(8096) == {"127.0.0.1:8096", "localhost:8096"}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (OWN, True),
        (OWN_LOCALHOST + "/page?x=1", True),
        ("HTTP://LOCALHOST:8096", True),
        (FOREIGN, False),
        (f"https://127.0.0.1:{PORT}", False),  # this server does not speak https
        ("http://127.0.0.1", False),
        ("http://127.0.0.1:9999", False),
        ("null", False),
        ("", False),
        ("http://[::1", False),  # does not parse
    ],
)
def test_is_own_origin(value, expected):
    assert is_own_origin(value, allowed_hosts(PORT)) is expected


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "localhost", "evil.example", "evil.example:8096", "127.0.0.1:9999"]
)
def test_a_host_that_is_not_this_server_is_refused(client, host):
    response = client.get("/api/health", headers={"Host": host})
    assert response.status_code == 403
    body = response.json()
    assert body["code"] == "host_not_allowed"
    assert body["params"] == {"host": host}
    assert host in body["detail"]


def test_a_missing_host_header_is_refused(client):
    response = client.get("/api/health", headers={"Host": ""})
    assert response.status_code == 403 and response.json()["code"] == "host_not_allowed"


@pytest.mark.parametrize("host", [f"127.0.0.1:{PORT}", f"localhost:{PORT}", f"LocalHost:{PORT}"])
def test_this_servers_own_names_are_accepted(client, host):
    assert client.get("/api/health", headers={"Host": host}).status_code == 200


def test_a_foreign_host_is_refused_before_the_route_is_found(client):
    response = client.get("/no/such/route", headers={"Host": "evil.example"})
    assert response.status_code == 403 and response.json()["code"] == "host_not_allowed"


@pytest.mark.parametrize("method", sorted(UNSAFE_METHODS))
def test_a_cross_site_origin_is_refused_on_every_changing_method(client, method):
    response = client.request(method, "/api/projects", headers={"Origin": FOREIGN}, json={})
    assert response.status_code == 403
    assert response.json()["code"] == "origin_not_allowed"
    assert response.json()["params"] == {"origin": FOREIGN}


def test_a_refused_origin_changes_nothing(client):
    refused = client.post("/api/projects", json={"name": "A"}, headers={"Origin": FOREIGN})
    assert refused.status_code == 403
    assert client.get("/api/projects").json()["projects"] == []


def test_the_origin_null_of_a_sandboxed_page_is_refused(client):
    response = client.post("/api/projects", json={"name": "A"}, headers={"Origin": "null"})
    assert response.status_code == 403 and response.json()["code"] == "origin_not_allowed"


def test_a_cross_site_referer_is_refused(client):
    response = client.post("/api/projects", json={"name": "A"}, headers={"Referer": FOREIGN + "/attack.html"})
    assert response.status_code == 403 and response.json()["code"] == "origin_not_allowed"


@pytest.mark.parametrize("origin", [OWN, OWN_LOCALHOST])
def test_this_servers_own_origin_and_referer_are_accepted(client, origin):
    assert client.post("/api/projects", json={"name": origin}, headers={"Origin": origin}).status_code == 201
    referer = origin + "/index.html"
    assert (
        client.post("/api/projects", json={"name": referer}, headers={"Referer": referer}).status_code == 201
    )


def test_a_request_without_origin_or_referer_is_accepted(client):
    assert client.post("/api/projects", json={"name": "From a script"}).status_code == 201


def test_reading_is_allowed_with_a_foreign_origin(client):
    assert client.get("/api/health", headers={"Origin": FOREIGN}).status_code == 200


def test_the_refusal_is_translated_by_accept_language(client):
    response = client.get(
        "/api/health", headers={"Host": "evil.example", "Accept-Language": "pt-BR,pt;q=0.9"}
    )
    assert "não é deste app" in response.json()["detail"]


def test_the_refusal_falls_back_to_the_language_of_the_settings(settings):
    portuguese = dataclasses.replace(settings, language="pt")
    with TestClient(create_app(portuguese), base_url=BASE_URL) as client:
        response = client.get("/api/health", headers={"Host": "evil.example"})
    assert "não é deste app" in response.json()["detail"]


def test_the_port_of_the_settings_is_the_port_of_the_guard(settings):
    other = dataclasses.replace(settings, port=9123)
    with TestClient(create_app(other), base_url="http://127.0.0.1:9123") as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/health", headers={"Host": f"127.0.0.1:{PORT}"}).status_code == 403


@pytest.mark.parametrize("site", ["cross-site", "same-site", "Cross-Site"])
def test_a_read_of_the_api_from_another_page_is_refused(client, site):
    response = client.get("/api/browse", headers={"Sec-Fetch-Site": site})
    assert response.status_code == 403
    assert response.json()["code"] == "origin_not_allowed"
    assert response.json()["params"] == {"origin": site}


def test_the_refusal_names_the_referer_of_the_other_page(client):
    headers = {"Sec-Fetch-Site": "cross-site", "Referer": FOREIGN + "/attack.html"}
    response = client.get("/api/health", headers=headers)
    assert response.json()["params"] == {"origin": FOREIGN + "/attack.html"}


@pytest.mark.parametrize("site", ["same-origin", "none"])
def test_the_own_pages_and_a_typed_address_read_the_api(client, site):
    assert client.get("/api/health", headers={"Sec-Fetch-Site": site}).status_code == 200


def test_a_link_from_another_site_still_opens_the_page(client):
    assert client.get("/", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 200
