import json
import posixpath
import re

import pytest

from continuous_learning.errors import texts
from continuous_learning.images import EXTENSIONS
from continuous_learning.web.pages import ACTIVE_AREAS, STATIC_DIR

ASSET = re.compile(r'(?:href|src)="(/static/[^"?]+)')


def test_the_shell_is_served_at_the_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    assert (
        '<main id="main"' in page and 'class="skip-link"' in page and 'aria-label="Main navigation"' in page
    )
    for area in ACTIVE_AREAS:
        assert f'href="#/{area}"' in page
    # areas without a screen yet are not in the navigation
    assert set(re.findall(r'data-nav="(\w+)"', page)) == set(ACTIVE_AREAS)


def test_the_page_is_written_in_the_language_of_the_request(client):
    assert 'lang="en"' in client.get("/").text
    page = client.get("/", headers={"Accept-Language": "pt-BR,pt;q=0.9"})
    assert 'lang="pt"' in page.text
    assert "Ir para o conteúdo" in page.text and "Navegação principal" in page.text


def test_every_file_the_page_loads_is_served(client):
    paths = set(ASSET.findall(client.get("/").text))
    assert {"/static/css/tokens.css", "/static/css/app.css", "/static/js/main.js"} <= paths
    for path in paths:
        assert client.get(path).status_code == 200, path


def test_every_module_imported_by_the_scripts_is_served(client):
    for script in sorted((STATIC_DIR / "js").rglob("*.js")):
        folder = script.parent.relative_to(STATIC_DIR).as_posix()
        for target in re.findall(r'from "(\.{1,2}/[^"]+)"', script.read_text(encoding="utf-8")):
            path = posixpath.normpath(posixpath.join("/static", folder, target))
            assert client.get(path).status_code == 200, (script.name, target)


@pytest.mark.parametrize(
    ("path", "kind"),
    [("/static/js/main.js", "text/javascript"), ("/static/css/app.css", "text/css")],
)
def test_static_files_have_the_type_a_browser_needs(client, path, kind):
    # a browser refuses a module script that is not served as JavaScript
    assert client.get(path).headers["content-type"].startswith(kind)


def test_an_unknown_static_file_is_the_error_contract(client):
    response = client.get("/static/nothing.js")
    assert response.status_code == 404
    assert response.json()["code"] == "not_found"


@pytest.mark.parametrize("lang", ["pt", "en"])
def test_the_texts_route_gives_the_texts_of_the_language(client, lang):
    response = client.get(f"/api/i18n/{lang}")
    assert response.status_code == 200
    assert response.json() == texts(lang)
    assert response.json()["ui.close"] == {"pt": "Fechar", "en": "Close"}[lang]


def test_the_texts_route_refuses_another_language(client):
    response = client.get("/api/i18n/fr")
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


def test_the_texts_route_is_json_with_plural_forms(client):
    data = json.loads(client.get("/api/i18n/en").text)
    assert {"ui.projects.count.zero", "ui.projects.count.one", "ui.projects.count.other"} <= data.keys()


def test_the_projects_view_has_the_list_the_empty_state_and_the_new_project_button(client):
    page = client.get("/").text
    assert 'id="view-projects"' in page and 'id="project-grid"' in page and 'id="new-project"' in page
    # the three first steps, in order, step 1 being the one to do now
    steps = re.findall(r'<li class="step (step-current|step-upcoming)" data-area="(\w+)"', page)
    assert steps == [("step-current", "projects"), ("step-upcoming", "data"), ("step-upcoming", "label")]
    assert "Create my first project" in page and "Import images" in page and "Label a few" in page
    assert 'id="damaged"' in page  # damaged folders are listed apart from the projects


def test_the_project_view_has_the_classes_panel(client):
    page = client.get("/").text
    assert 'id="view-project"' in page and 'id="class-panel"' in page
    assert 'id="project-edit"' in page and "Delete project (goes to the trash)" in page


def test_the_rail_and_the_top_bar_have_a_place_for_the_current_project(client):
    page = client.get("/").text
    assert page.count("data-current-project") == 2  # the rail and the compact one of the phone top bar
    assert 'id="project-note"' in page  # Data and Label say which project they will work on


def test_the_projects_view_is_written_in_the_language_of_the_request(client):
    page = client.get("/", headers={"Accept-Language": "pt-BR"}).text
    assert "Criar meu primeiro projeto" in page and "Apagar projeto (vai para a lixeira)" in page
    assert "Create my first project" not in page


def test_the_data_view_has_both_import_buttons_the_drop_zone_and_the_grid(client):
    page = client.get("/").text
    assert 'id="view-data"' in page
    # the header and the empty state each have "choose files" and "import a folder"
    assert page.count('data-import="files"') == 2 and page.count('data-import="folder"') == 2
    markers = (
        'id="data-empty"',
        'id="data-library"',
        'id="data-grid"',
        'id="drop-overlay"',
        'id="data-busy"',
    )
    for marker in markers:
        assert marker in page, marker
    # the project picker and the progress and report slots
    assert 'id="data-picker"' in page and 'id="data-progress"' in page and 'id="data-report"' in page
    # filters: all and unlabeled, as toggles
    filters = re.findall(r'data-filter="(\w+)" aria-pressed="(\w+)"', page)
    assert filters == [("all", "true"), ("unlabeled", "false")]


def test_the_file_chooser_accepts_exactly_what_the_server_imports(client):
    page = client.get("/").text
    accept = re.search(r'id="file-input"[^>]*accept="([^"]+)"', page)
    assert accept is not None
    assert tuple(accept.group(1).split(",")) == EXTENSIONS


def test_the_scripts_know_the_same_image_extensions_as_the_server():
    script = (STATIC_DIR / "js" / "components" / "dropped-files.js").read_text(encoding="utf-8")
    listed = re.search(r"IMAGE_EXTENSIONS = \[([^\]]+)\]", script)
    assert listed is not None
    assert tuple(re.findall(r'"([^"]+)"', listed.group(1))) == EXTENSIONS


def test_the_data_area_is_drawn_from_its_own_template_and_stylesheet(client):
    router = (STATIC_DIR / "js" / "main.js").read_text(encoding="utf-8")
    assert 'data: "view-data"' in router and "showData(" in router
    assert "/static/css/data.css" in client.get("/").text


def test_the_data_stylesheet_uses_only_tokens_and_no_raw_colours():
    css = re.sub(r"/\*.*?\*/", "", (STATIC_DIR / "css" / "data.css").read_text(encoding="utf-8"), flags=re.S)
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgb\(|hsl\(", css), "colours belong in tokens.css"
    defined: set[str] = set()
    for sheet in ("tokens.css", "app.css", "projects.css", "data.css"):
        sheet_text = (STATIC_DIR / "css" / sheet).read_text(encoding="utf-8")
        defined.update(re.findall(r"(--[\w-]+)\s*:", sheet_text))
    used = set(re.findall(r"var\((--[\w-]+)", css))
    assert not used - defined, f"undefined custom properties: {sorted(used - defined)}"


def test_the_data_view_is_written_in_the_language_of_the_request(client):
    page = client.get("/", headers={"Accept-Language": "pt-BR"}).text
    assert "Escolher arquivos para importar" in page and "Importar uma pasta" in page
    assert "Choose files to import" not in page
    assert "Este projeto ainda não tem imagens" in page
