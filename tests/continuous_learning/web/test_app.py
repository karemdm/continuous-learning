import dataclasses
import inspect
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from continuous_learning.core.errors_projects import DamagedFile, WorkspaceInUse
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace, read_lock
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.project_models import ProjectListing
from continuous_learning.projects.projects import Projects
from continuous_learning.web.app import add_remakes, check_projects, create_app, warm_routes

PORT = 8096  # same as conftest.py
BASE_URL = f"http://127.0.0.1:{PORT}"


def test_the_workspace_is_opened_on_startup_and_released_on_shutdown(app, settings):
    lock = settings.workspace / "workspace.lock"
    assert not lock.exists()  # creating the app opens nothing
    with TestClient(app, base_url=BASE_URL):
        assert lock.is_file()
        assert isinstance(app.state.workspace, Workspace)
        assert isinstance(app.state.projects, Projects)
        assert isinstance(app.state.classes, Classes)
        assert app.state.projects.workspace is app.state.workspace
        assert (
            isinstance(app.state.scheduler, Scheduler)
            and app.state.scheduler.workspace is app.state.workspace
        )
    assert not lock.exists()
    with Workspace.open(settings.workspace):  # the lock is free again
        pass


@pytest.mark.parametrize(("served", "port"), [(False, None), (True, PORT)])
def test_the_lock_names_the_port_only_when_the_app_is_served(app, settings, served, port):
    if served:
        app.state.server = SimpleNamespace()  # what ``serve`` sets before it runs the app
    with TestClient(app, base_url=BASE_URL):
        assert read_lock(settings.workspace / "workspace.lock").port == port


def test_a_second_instance_on_the_same_workspace_does_not_start(client, settings):
    other = create_app(dataclasses.replace(settings))
    with pytest.raises(WorkspaceInUse):
        with TestClient(other, base_url=BASE_URL):
            pass


def test_a_server_that_finds_the_workspace_held_asks_itself_to_exit_without_an_error(client, settings):
    other = create_app(dataclasses.replace(settings))
    other.state.server = SimpleNamespace(should_exit=False)
    with TestClient(other, base_url=BASE_URL):
        pass
    assert other.state.server.should_exit is True
    assert isinstance(other.state.refusal, WorkspaceInUse)


def test_the_lock_is_released_even_when_the_server_fails(app, settings):
    with pytest.raises(RuntimeError):
        with TestClient(app, base_url=BASE_URL):
            raise RuntimeError("boom")
    assert not (settings.workspace / "workspace.lock").exists()


def test_settings_are_kept_in_the_state(app, settings):
    assert app.state.settings is settings


def test_interactive_docs_are_off_and_the_schema_is_under_api(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    schema = client.get("/api/openapi.json")
    assert schema.status_code == 200
    assert "/api/health" in schema.json()["paths"]


def test_the_schema_is_built_without_a_duplicate_operation_id(app):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        schema = app.openapi()
    assert not [str(item.message) for item in caught if "Duplicate Operation ID" in str(item.message)]
    assert "head" not in schema["paths"]["/api/images/{image_id}/thumb"]


def test_the_image_files_answer_head_as_well_as_get(client):
    for name in ("thumb", "file", "view"):
        assert client.head(f"/api/images/{'f' * 16}/{name}").status_code == 404


def test_spooled_uploads_of_a_stopped_run_are_removed_on_startup(app, settings):
    leftover = settings.workspace / "tmp" / "upload-abc"
    leftover.mkdir(parents=True)
    (leftover / "00001.jpg").write_bytes(b"x")
    with TestClient(app, base_url=BASE_URL):
        assert not (settings.workspace / "tmp").exists()


def test_a_damaged_project_does_not_stop_the_start_and_is_listed_as_damaged(app, settings):
    folder = settings.workspace / "projects" / "p0001"
    folder.mkdir(parents=True)
    (folder / "project.json").write_text("{x", encoding="utf-8")
    with TestClient(app, base_url=BASE_URL) as client:
        listing = client.get("/api/projects").json()
    assert listing["damaged"] == [{"id": "p0001", "code": "damaged_file", "file": "project.json"}]


class FakeLabels:
    """A label store that clears one suggestion per project and cannot read the project ``bad``."""

    def __init__(self):
        self.checked = []

    def drop_unknown_classes(self, project):
        self.checked.append(project.id)
        if project.id == "bad":
            raise DamagedFile(Path("labels/x.json"))
        return 1


def test_the_start_clears_suggestions_of_deleted_classes_and_a_bad_project_does_not_stop_it():
    listing = ProjectListing([SimpleNamespace(id="bad"), SimpleNamespace(id="good")])
    labels = FakeLabels()
    check_projects(SimpleNamespace(scan=lambda: listing), labels)
    assert labels.checked == ["bad", "good"]


def test_every_job_that_resumes_is_made_again_by_its_function_with_the_stores_in_order(tmp_path):
    seen = {}
    queue = SimpleNamespace(remakes=SimpleNamespace(add=seen.__setitem__))
    add_remakes(queue, "images", "labels", "families", "components", "devices", "projects", "tasks")
    assert len(seen) == 29
    for name, remake in seen.items():
        given = dict(zip(inspect.signature(remake.func).parameters, remake.args, strict=False))
        assert given.pop("scheduler") is queue, name
        assert all(key == value for key, value in {**given, **remake.keywords}.items()), name


def test_every_route_is_matched_once_when_the_app_is_built_so_the_first_page_does_not_prepare_them():
    seen = []
    routes = [
        SimpleNamespace(matches=lambda scope, name=name: seen.append((name, scope["path"]))) for name in "ab"
    ]
    warm_routes(SimpleNamespace(router=SimpleNamespace(routes=routes)))
    assert seen == [("a", "/"), ("b", "/")]


@pytest.mark.parametrize("warm", [False, True])
def test_only_a_served_app_warms_the_pages_and_routes_when_it_is_built(settings, monkeypatch, warm):
    warmed = []
    monkeypatch.setattr("continuous_learning.web.app.pages.warm", lambda: warmed.append("pages"))
    monkeypatch.setattr("continuous_learning.web.app.warm_routes", lambda app: warmed.append("routes"))
    app = create_app(settings, warm=warm)
    assert app.state.warm is warm
    assert warmed == (["pages", "routes"] if warm else [])  # a command makes one call: it needs neither


def test_a_module_of_the_page_is_matched_before_any_api_route(app):
    # each of the ~300 modules of a page was matched against every API route first: most of its answer time
    paths = [getattr(route, "path", None) for route in app.router.routes]
    versioned = paths.index("/static/v")
    assert paths[:versioned] == [app.openapi_url]  # only the schema FastAPI adds itself comes before
    assert paths[versioned + 1] == "/static"


def test_an_app_with_some_routers_has_only_their_routes_and_no_pages(settings):
    app = create_app(settings, routers=("system.jobs_api",))
    with TestClient(app, base_url=BASE_URL) as client:
        assert client.get("/api/jobs").status_code == 200
        assert client.get("/api/projects").status_code == 404
        assert client.get("/").status_code == 404
        assert client.get("/static/favicon.svg").status_code == 404
