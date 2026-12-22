"""Checks of static/js/main.js: the router and the views it shows."""

import re
from pathlib import Path

import pytest
from tests.continuous_learning.web.page_helpers import read_label_screen, read_static

from continuous_learning.web.pages import STATIC_DIR


@pytest.mark.parametrize(
    ("path", "kind"),
    [("/static/js/main.js", "text/javascript"), ("/static/css/app.css", "text/css")],
)
def test_static_files_have_the_type_a_browser_needs(client, path, kind):
    # a browser refuses a module script that is not served as JavaScript
    assert client.get(path).headers["content-type"].startswith(kind)


def test_the_data_area_is_drawn_from_its_own_template_and_stylesheet(client):
    router = (STATIC_DIR / "js" / "main.js").read_text(encoding="utf-8")
    assert 'data: "view-data"' in router and "showData(" in router
    assert "/static/css/data.css" in client.get("/").text


def test_the_label_area_is_drawn_from_its_own_template(client):
    router = (STATIC_DIR / "js" / "main.js").read_text(encoding="utf-8")
    assert 'label: "view-label"' in router and "showLabel(" in router
    assert "view-soon" not in client.get("/").text  # every section has its own screen


def test_label_opens_on_a_job_from_the_address_and_scopes_the_queue_and_the_progress():
    router = read_static("js", "main.js")
    assert "showLabel(page, () => renderRoute(false), route.scope)" in router
    assert "#/p/<id>/<section>" in read_static("js", "shell", "routes.js")
    screen = read_label_screen()
    assert (
        "scope: s.queueScope" in screen
        and "readScopeSummary(" in screen
        and "ui.label.end.job_done" in screen
    )
    scope = read_static("js", "components", "label", "label-scope.js")
    assert (
        "ui.label.scope.finish" in scope
        and "ui.label.scope.previous" in scope
        and "ui.label.scope.next" in scope
    )


def test_the_title_is_the_new_section_and_the_page_shows_a_placeholder_while_the_project_is_read():
    main = read_static("js", "main.js")
    assert "currentProject()?.id === route.projectId ? currentProject().name" in main
    assert "startLoading(view, SECTION_SHAPES[route.section]" in main and "waiting?.();" in main
    project = read_static("js", "pages", "project.js")
    assert 'startLoading(root.querySelector("#project-loading"), "cards"' in project
    assert "draw(s).finally(stopLoading);" in project
    template = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="project-loading"' in template


def test_the_evaluate_area_is_drawn_from_its_own_template_and_script(client):
    page = client.get("/").text
    assert '<template id="view-evaluate">' in page and 'id="evaluate-body"' in page
    router = (STATIC_DIR / "js" / "main.js").read_text(encoding="utf-8")
    assert 'evaluate: "view-evaluate"' in router and "showEvaluate(" in router


def test_evaluate_is_drawn_again_when_the_language_changes():
    """The router draws Evaluate again with the new language, as its script writes the body."""
    router = read_static("js", "main.js")
    language = router[router.index('"cl:language"') :]
    assert '["overview", "settings", "models", "evaluate"].includes(route.section)' in language


def test_the_type_switcher_is_drawn_again_when_the_types_of_the_project_change():
    main = read_static("js", "main.js")
    assert 'document.addEventListener("cl:types", (event) => drawTypeSwitcher(event.detail.projectId' in main


def test_an_unreachable_app_is_not_shown_as_a_missing_project():
    # any failure to read the project said "Project not found", with no way to try again
    main = read_static("js", "main.js")
    assert 'kind: failure === null ? "not-found" : "offline"' in main
    assert 'offline: "view-offline"' in main
    assert 'page.querySelectorAll("[data-retry]")' in main
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    offline = page[page.index('<template id="view-offline">') :]
    offline = offline[: offline.index("</template>")]
    assert 'data-i18n="ui.offline.title"' in offline and "data-retry" in offline
    for name in ("data", "label", "models", "evaluate"):
        section = page[page.index(f'id="{name}-error-text"') :]
        assert "data-retry" in section[: section.index("</section>")]


def test_the_palette_offers_activity_new_project_import_and_learn_and_suggest():
    script = read_static("js", "main.js")
    for command in ("go.activity", "go.trash", "project.new", "project.import", "project.learn"):
        assert f'["{command}"' in script


STATIC_IMPORT = re.compile(r'^\s*(?:import|export)\s[^;]*?from\s+"(\.[^"]+)"|^\s*import\s+"(\.[^"]+)"', re.M)


def static_graph(module: Path) -> set[Path]:
    """Give the modules a browser reads with ``module`` before it runs: its static imports, transitively.

    Args:
        module: the entry module.

    Returns:
        The modules, the entry included (``import()`` is left out: it is read later).
    """
    found: set[Path] = set()
    waiting = [module.resolve()]
    while waiting:
        current = waiting.pop()
        if current not in found:
            found.add(current)
            text = current.read_text(encoding="utf-8")
            waiting += [(current.parent / (a or b)).resolve() for a, b in STATIC_IMPORT.findall(text)]
    return found


def test_the_first_screen_loads_the_shell_and_the_projects_page_only():
    # the whole application (about 230 modules) was read before the projects list could draw
    js = STATIC_DIR / "js"
    graph = static_graph(js / "main.js")
    pages = {path.name for path in graph if path.parent == js / "pages"}
    assert pages == {"projects.js"}
    assert len(graph) < 100
    router = read_static("js", "main.js")
    for name in ("project", "data", "label", "models", "evaluate", "activity"):
        assert f'import("./pages/{name}.js")' in router
