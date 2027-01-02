import dataclasses

import pytest
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException

from continuous_learning.core.errors import ERROR_CODES, AppError
from continuous_learning.web.app import create_app
from continuous_learning.web.errors import STATUS_BY_CODE, pick_language, status_of

PORT = 8096  # same as conftest.py
BASE_URL = f"http://127.0.0.1:{PORT}"


def raise_app_error(code: str) -> None:
    raise AppError(code, {"path": "x", "name": "n"})


def raise_unexpected() -> None:
    raise RuntimeError("secret-internal-detail C:/Users/someone/file.json")


def raise_teapot() -> None:
    raise HTTPException(status_code=418)


@pytest.fixture
def failing(app):
    app.add_api_route("/boom/{code}", raise_app_error)
    app.add_api_route("/crash", raise_unexpected)
    app.add_api_route("/teapot", raise_teapot)
    with TestClient(app, base_url=BASE_URL, raise_server_exceptions=False) as opened:
        yield opened


@pytest.mark.parametrize(
    ("header", "default", "expected"),
    [
        (None, "en", "en"),
        ("", "pt", "pt"),
        ("pt", "en", "pt"),
        ("pt-BR,pt;q=0.9,en;q=0.8", "en", "pt"),
        ("en-US,en;q=0.9,pt;q=0.8", "pt", "en"),
        ("fr,pt;q=0.5,en;q=0.9", "pt", "en"),
        ("de,fr", "pt", "pt"),
        ("*", "en", "en"),
        ("pt;q=0,en;q=0.1", "pt", "en"),
        ("pt;q=oops,en;q=0.2", "pt", "en"),
        ("pt,en", "en", "pt"),  # a tie keeps the first
        ("EN", "pt", "en"),
    ],
)
def test_pick_language(header, default, expected):
    assert pick_language(header, default) == expected


def test_status_of_known_and_unknown_codes():
    assert status_of("project_not_found") == 404
    assert status_of("something_new") == 500


def test_every_mapped_code_is_a_registered_code():
    assert set(STATUS_BY_CODE) <= ERROR_CODES


@pytest.mark.parametrize(
    ("code", "status"),
    [
        ("project_not_found", 404),
        ("class_not_found", 404),
        ("project_busy", 409),
        ("name_taken", 409),
        ("class_in_use", 409),
        ("label_conflict", 409),
        ("label_protected", 409),
        ("no_reference", 409),
        ("invalid_provenance", 422),
        ("workspace_in_use", 409),
        ("port_in_use", 409),
        ("app_already_running", 409),
        ("name_empty", 422),
        ("name_too_long", 422),
        ("text_too_long", 422),
        ("invalid_color", 422),
        ("invalid_class_order", 422),
        ("type_not_available", 422),
        ("type_unknown", 422),
        ("invalid_request", 422),
        ("write_failed", 503),
        ("export_write_failed", 503),
        ("export_path_too_long", 422),
        ("disk_full", 507),
        ("damaged_file", 409),
        ("track_file_too_large", 422),
        ("unsupported_format_version", 500),
        ("unknown", 500),
    ],
)
def test_each_code_has_its_http_status_and_the_contract_body(failing, code, status):
    response = failing.get(f"/boom/{code}")
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"detail", "code", "params"}
    assert body["code"] == code
    assert isinstance(body["detail"], str) and body["detail"]
    assert body["params"] == {"name": "n"}  # the path goes to the log only


def test_detail_follows_accept_language(failing):
    pt = failing.get("/boom/name_empty", headers={"Accept-Language": "pt-BR"}).json()["detail"]
    en = failing.get("/boom/name_empty", headers={"Accept-Language": "en"}).json()["detail"]
    assert pt == "O nome não pode ficar vazio."
    assert en == "The name cannot be empty."


def test_detail_falls_back_to_the_language_of_the_settings(settings):
    portuguese = dataclasses.replace(settings, language="pt")
    app = create_app(portuguese)
    app.add_api_route("/boom/{code}", raise_app_error)
    with TestClient(app, base_url=BASE_URL) as client:
        assert client.get("/boom/name_empty").json()["detail"] == "O nome não pode ficar vazio."
        assert (
            client.get("/boom/name_empty", headers={"Accept-Language": "fr"})
            .json()["detail"]
            .startswith("O nome")
        )
        assert (
            client.get("/boom/name_empty", headers={"Accept-Language": "en"})
            .json()["detail"]
            .startswith("The name")
        )


def test_an_unknown_route_gives_the_contract(client):
    response = client.get("/api/no-such-route")
    assert response.status_code == 404
    assert response.json() == {
        "detail": "Nothing was found at this address.",
        "code": "not_found",
        "params": {},
    }


def test_a_wrong_method_gives_the_contract(client):
    response = client.delete("/api/health")
    assert response.status_code == 405
    assert response.json()["code"] == "method_not_allowed"


def test_a_framework_error_without_a_registered_code_is_unknown_with_its_status(failing):
    response = failing.get("/teapot")
    assert response.status_code == 418
    assert response.json()["code"] == "unknown"
    assert response.json()["params"] == {"code": "418"}


def test_a_validation_error_uses_the_contract_and_names_only_the_fields(client):
    response = client.post("/api/projects", json={"name": 5, "extra": "SECRET-VALUE"})
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "invalid_request"
    assert body["params"] == {"fields": "extra, name"}
    assert "SECRET-VALUE" not in response.text


def test_a_missing_or_broken_body_is_invalid_request(client):
    missing = client.post("/api/projects", json={})
    assert missing.status_code == 422 and missing.json()["params"] == {"fields": "name"}
    broken = client.post("/api/projects", content=b"{not json", headers={"Content-Type": "application/json"})
    assert broken.status_code == 422 and broken.json()["params"] == {"fields": "body"}
    nothing = client.post("/api/projects")
    assert nothing.status_code == 422 and nothing.json()["params"] == {"fields": "body"}


def test_a_form_body_that_cannot_be_parsed_is_invalid_request(client):
    headers = {"Content-Type": "multipart/form-data"}  # no boundary
    broken = client.post("/api/projects/p0001/images/upload", content=b"garbage", headers=headers)
    assert broken.status_code == 422
    assert broken.json()["code"] == "invalid_request" and broken.json()["params"] == {"fields": "body"}


def test_a_value_outside_a_list_names_the_allowed_values(client):
    pid = client.post("/api/projects", json={"name": "P"}).json()["id"]
    response = client.get(f"/api/projects/{pid}/images", params={"sort": "size"})
    assert response.status_code == 422
    assert response.json()["params"] == {"fields": "sort (import, review, useful, different)"}
    assert "size" not in response.text


def test_the_validation_text_is_translated(client):
    response = client.post("/api/projects", json={}, headers={"Accept-Language": "pt"})
    assert response.json()["detail"] == "O pedido não é válido. Verifique: name."


def test_an_unexpected_failure_never_leaks_details(failing, caplog):
    response = failing.get("/crash")
    assert response.status_code == 500
    body = response.json()
    assert body["code"] == "unknown"
    assert set(body) == {"detail", "code", "params"}
    assert "secret-internal-detail" not in response.text
    assert "Traceback" not in response.text and "RuntimeError" not in response.text
    assert "secret-internal-detail" in caplog.text  # the log keeps it for the operator
