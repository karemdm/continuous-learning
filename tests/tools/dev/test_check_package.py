"""The built package check (tools/dev/check_package.py)."""

import subprocess
import urllib.error
import zipfile

import pytest

from tools.dev import check_package

PAGE = (
    '<link href="/static/css/app.css?v=1"><script src="/static/js/app.js"></script><img src="/static/a.svg">'
)


def test_missing_files_lists_tracked_package_files_absent_from_the_wheel():
    tracked = ["src/continuous_learning/a.py", "src/continuous_learning/web/t.html", "tests/x.py", "README"]
    names = ["continuous_learning/a.py", "continuous_learning-1.dist-info/METADATA"]
    assert check_package.missing_files(tracked, names) == ["src/continuous_learning/web/t.html"]


def test_static_paths_drop_the_query_and_repeats():
    expected = ["/static/css/app.css", "/static/js/app.js", "/static/a.svg"]
    assert check_package.static_paths(PAGE + PAGE) == expected


def fake_wheel(tmp_path, names):
    wheel = tmp_path / "p.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in names:
            archive.writestr(name, "")
    return wheel


def fake_ls_files(monkeypatch, paths):
    answer = subprocess.CompletedProcess([], 0, stdout="\n".join(paths) + "\n")
    monkeypatch.setattr(check_package.subprocess, "run", lambda *args, **kwargs: answer)


def test_a_complete_wheel_passes(tmp_path, monkeypatch, capsys):
    fake_ls_files(monkeypatch, ["src/continuous_learning/a.py"])
    wheel = fake_wheel(tmp_path, ["continuous_learning/a.py"])
    assert check_package.main(["wheel", str(wheel)], tmp_path) == 0
    assert "holds the 1 tracked files" in capsys.readouterr().out


def test_a_wheel_without_a_tracked_file_fails(tmp_path, monkeypatch, capsys):
    fake_ls_files(monkeypatch, ["src/continuous_learning/a.py", "src/continuous_learning/b.txt"])
    wheel = fake_wheel(tmp_path, ["continuous_learning/a.py"])
    assert check_package.main(["wheel", str(wheel)], tmp_path) == 1
    assert "src/continuous_learning/b.txt" in capsys.readouterr().err


class FakeServer:
    """Answers the routes it was given and records what was requested."""

    def __init__(self, routes):
        self.routes = routes
        self.requested = []

    def fetch(self, url):
        self.requested.append(url)
        path = url.removeprefix("http://h")
        if path not in self.routes:
            raise check_package.PackageError(f"{url} answered 404")
        return self.routes[path]


def serve_from(monkeypatch, routes):
    server = FakeServer(routes)
    monkeypatch.setattr(check_package, "fetch", server.fetch)
    monkeypatch.setattr(check_package.time, "sleep", lambda seconds: None)
    return server.requested


ROUTES = {"/api/health": "{}", "/": PAGE, "/api/i18n/en": "{}", "/api/i18n/pt": "{}"}
STATIC = {"/static/css/app.css": "", "/static/js/app.js": "", "/static/a.svg": ""}


def test_a_server_with_every_file_passes(monkeypatch, capsys):
    requested = serve_from(monkeypatch, ROUTES | STATIC)
    assert check_package.main(["serve", "http://h/"]) == 0
    assert "3 pages and 3 static files answered" in capsys.readouterr().out
    assert "http://h/static/js/app.js" in requested


def test_a_missing_static_file_fails(monkeypatch, capsys):
    serve_from(monkeypatch, ROUTES | {"/static/css/app.css": "", "/static/a.svg": ""})
    assert check_package.main(["serve", "http://h"]) == 1
    assert "app.js answered 404" in capsys.readouterr().err


def test_a_page_without_static_files_fails(monkeypatch):
    serve_from(monkeypatch, ROUTES | {"/": "<p>no links</p>"})
    with pytest.raises(check_package.PackageError, match="no static file"):
        check_package.check_server("http://h")


def test_a_server_that_never_answers_fails(monkeypatch):
    serve_from(monkeypatch, {})
    with pytest.raises(check_package.PackageError, match="did not answer"):
        check_package.check_server("http://h", seconds=0.05)


class Answer:
    """A body of the server, as urlopen gives it."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return "olá".encode()


def refuse(url, timeout):
    raise urllib.error.HTTPError(url, 500, "error", {}, None)


def test_fetch_reads_a_body_and_turns_an_error_answer_into_a_package_error(monkeypatch):
    monkeypatch.setattr(check_package.urllib.request, "urlopen", lambda url, timeout: Answer())
    assert check_package.fetch("http://h/") == "olá"
    monkeypatch.setattr(check_package.urllib.request, "urlopen", refuse)
    with pytest.raises(check_package.PackageError, match="answered 500"):
        check_package.fetch("http://h/")
