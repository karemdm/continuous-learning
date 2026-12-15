import itertools
import json
import posixpath
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from continuous_learning.core.errors import texts
from continuous_learning.data.importing.reference_split import plan_sets
from continuous_learning.data.media import masks
from continuous_learning.data.media.image_records import EXTENSIONS
from continuous_learning.labeling.boxes.status import STATUSES, box_status
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.web.pages import PROJECT_SECTIONS, STATIC_DIR

ASSET = re.compile(r'(?:href|src)="(/static/[^"?]+)')
NODE = shutil.which("node")


def test_the_shell_is_served_at_the_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    assert (
        '<main id="main"' in page and 'class="skip-link"' in page and 'aria-label="Main navigation"' in page
    )
    # the application items and the six sections of a project (their addresses are filled in by the script)
    assert 'href="#/projects"' in page and 'href="#/settings"' in page
    assert set(re.findall(r'data-nav="([\w-]+)"', page)) == {"projects", "app-settings", *PROJECT_SECTIONS}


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


def test_the_projects_list_is_a_table_with_search_sort_and_a_remembered_view(client):
    page = client.get("/").text
    assert 'id="project-rows"' in page and 'id="projects-search"' in page and 'id="projects-sort"' in page
    assert re.findall(r'data-view="(\w+)"', page) == ["list", "tiles"]
    headers = re.findall(r'<th scope="col"[^>]*data-i18n="ui\.projects\.col\.(\w+)"', page)
    assert headers == ["name", "type", "classes", "images", "labeled", "updated"]
    script = read_static("js", "pages", "projects.js")
    assert 'readSetting("projects_view"' in script and 'writeSetting("projects_view"' in script
    assert all(f"{key}:" in script for key in ("updated", "name", "images"))


def test_a_new_project_opens_after_it_is_created():
    # issue #1155: the dialog closed on the list, so the person had to find and open the new project
    script = read_static("js", "pages", "projects.js")
    create = script[script.index("const create = () =>") : script.index('root.querySelector("#new-project")')]
    assert "openProject(project.id);" in create and "refresh(project.id)" not in create
    assert 'rename: (project) => editProjectDialog(project, "name", (saved) => refresh(saved.id))' in script


def test_the_project_view_has_the_classes_panel(client):
    page = client.get("/").text
    assert 'id="view-project"' in page and 'id="class-panel"' in page
    assert 'id="project-edit"' in page
    # Delete sits alone in the danger zone at the end of Settings; the next step, the numbers, the tasks, the
    # classes and the types have their places
    assert 'id="project-danger"' in page and 'id="project-delete"' in page and 'id="project-more"' not in page
    for part in ("next-step", "project-metrics", "project-types", "project-tasks", "project-classes"):
        assert f'id="{part}"' in page, part


def test_the_shell_has_a_sidebar_a_top_bar_and_a_bottom_bar(client):
    page = client.get("/").text
    for marker in (
        'id="sidebar"',
        'id="project-switcher"',  # the project switcher at the top of the project block
        'id="sidebar-toggle"',  # the collapse button
        'class="topbar"',
        'id="breadcrumb"',
        'id="topbar-type"',  # the annotation type switcher (empty with one type)
        'id="activity-button"',
        'id="app-menu"',
        'id="bottombar"',
        'id="more-button"',
    ):
        assert marker in page, marker
    # the sections come in this order in the sidebar, and the first four in the bottom bar (then More)
    sidebar = page[page.index('id="project-nav"') : page.index('class="sidebar-foot"')]
    assert re.findall(r'data-section="(\w+)"', sidebar) == list(PROJECT_SECTIONS)
    bottom = page[page.index('id="bottombar"') : page.index('id="toasts"')]
    assert re.findall(r'<a class="nav-item"[^>]*data-section="(\w+)"', bottom)[:4] == list(
        PROJECT_SECTIONS[:4]
    )
    # theme and language are two groups of one menu, not buttons of their own in the top bar
    assert "theme-toggle" not in page and "lang-toggle" not in page
    assert page.count('role="menuitemradio"') == 5
    assert "data-current-project" not in page


def test_a_button_with_visible_words_is_named_with_them(client):
    """WCAG 2.5.3: the project switcher and the task button are named from what they show (#1180)."""
    sidebar = read_static("js", "shell", "sidebar.js")
    assert 't("ui.nav.switch_project_named", { name: state.name })' in sidebar
    assert "data-i18n-aria-label" not in client.get("/").text.split('id="project-switcher"')[1].split(">")[0]
    summary = read_static("js", "components", "project-summary.js")
    assert '"aria-label": t("ui.tasks.open_named", { name: task.name })' in summary
    en = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert en["ui.tasks.open_named"].startswith(en["ui.tasks.open"])
    assert en["ui.nav.switch_project_named"].startswith("{name}")


def test_the_views_of_the_routes_exist_and_the_pickers_of_the_old_pages_are_gone(client):
    page = client.get("/").text
    for view in (
        "view-projects",
        "view-project",
        "view-data",
        "view-label",
        "view-soon",
        "view-notfound",
        "view-settings",
    ):
        assert f'<template id="{view}">' in page, view
    assert 'id="notfound-text"' in page and 'href="#/projects"' in page
    assert (
        'id="data-picker"' not in page and 'id="label-picker"' not in page
    )  # every project page has its project
    # Overview and Settings share one template; each marks the panels that are its own
    assert page.count("only-overview") == 5 and page.count("only-settings") == 5


def test_the_scripts_build_every_address_with_the_route_helpers():
    old_address = re.compile(r"""["'`]#/(data|label|overview|models|evaluate|projects/)""")
    for path, text in scripts():
        code = [line for line in text.splitlines() if not line.lstrip().startswith(("*", "//", "/*"))]
        assert not [line for line in code if old_address.search(line)], path.name


def test_the_projects_view_is_written_in_the_language_of_the_request(client):
    page = client.get("/", headers={"Accept-Language": "pt-BR"}).text
    assert "Criar meu primeiro projeto" in page and "Todos os projetos" in page
    assert "Create my first project" not in page


def test_the_data_view_has_the_menus_the_tabs_the_drop_zone_and_the_grid(client):
    page = client.get("/").text
    assert 'id="view-data"' in page
    # the header has the Import and Export menus (drawn by the script); the empty state has the three buttons
    assert "data-import-menu" in page and "data-export-menu" in page
    assert page.count('data-import="files"') == 1 and page.count('data-import="folder"') == 1
    # the two tabs, Tasks and Images, and the checkbox for masks is no longer on the page
    assert (
        re.findall(r'data-tab="(\w+)"', page) == ["tasks", "images", "curation"]
        and 'id="upload-masks"' not in page
    )
    markers = (
        'id="data-empty"',
        'id="data-library"',
        'id="data-grid"',
        'id="drop-overlay"',
        'id="data-busy"',
    )
    for marker in markers:
        assert marker in page, marker
    # the progress and report slots (the project is always the one of the address, so there is no picker)
    assert 'id="data-picker"' not in page and 'id="data-progress"' in page and 'id="data-report"' in page
    # the filter chips are drawn by components/filter-bar.js into this slot; a selection can be labelled
    assert 'id="data-filters"' in page and 'id="selection-label"' in page
    # the Tasks panel and the Task and Job selects have their slots (the type switcher is in the top bar); a
    # phone gets one "Add images" menu in each place that has the three buttons
    for marker in ('id="data-tasks"', 'id="data-scope"'):
        assert marker in page, marker
    # the toolbar is two rows: the segments with "Review in Label" and the size, then the task and the filters
    for marker in ("data-row-top", 'id="data-in-label"', "data-row-filters", 'id="data-class-filters"'):
        assert marker in page, marker
    assert 'id="data-type"' not in page
    # a project with two or more types says that the import and export follow the type chosen at the top
    library = read_data_page()
    assert (
        'id="data-type-hint"' in page and 'q("#data-type-hint")' in library and "ui.data.type_hint" in library
    )
    assert page.count("data-add-menu") == 1 and page.count('class="add-buttons"') == 1


def test_the_data_page_reads_the_counts_of_the_segments_again_when_an_import_ends():
    imports = read_static("js", "components", "data", "data-import.js")
    ended = imports[imports.index("async function finishImport(") : imports.index("export function follow(")]
    assert "readReview(s);" in ended and "finishImport(s, report, skipped)" in imports


def test_the_data_page_of_a_segmentation_project_speaks_of_shapes_and_draws_them_in_the_viewer():
    grid = read_static("js", "components", "image-grid.js")
    assert "SHAPE_TYPES.has(s.scope.type)" in grid and "stateText(image, wordsFor(shaped))" in grid
    assert 'icon(shaped ? "polygon" : "box")' in grid
    library = read_data_page()
    # one class for a whole image does not apply to regions: they are labelled in Label
    assert 'q("#selection-label").hidden = selected === 0 || SHAPE_TYPES.has(s.project.type);' in library
    assert "marks: createLabelOverlay({ projectId: project.id, type: project.type," in library
    lightbox = read_static("js", "components", "lightbox.js")
    assert (
        "marks?.show(image);" in lightbox
        and "new ResizeObserver(() => fitMarks(marks, picture)).observe(picture)" in lightbox
    )
    overlay = read_static("js", "components", "label-overlay.js")
    assert "`${path}/masks/${encodeURIComponent(shape.id)}.png`" in overlay
    assert 'fill("evenodd")' in read_static("js", "components", "shape-overlay.js")
    assert ".lightbox-marks { position: relative; pointer-events: none; }" in read_static("css", "data.css")


def test_the_image_viewer_is_a_named_modal_dialog_that_says_what_the_image_is():
    lightbox = read_static("js", "components", "lightbox.js")
    assert 'role: "dialog", "aria-modal": "true", "aria-labelledby": "lightbox-title"' in lightbox
    assert '"aria-describedby": "lightbox-meta"' in lightbox and "describe(image)," in lightbox
    grid = read_static("js", "components", "image-grid.js")
    assert "export function describeImage(image, classes, shaped)" in grid
    library = read_data_page()
    assert "describe: (image) => describeImage(image," in library


def test_the_data_page_remembers_its_tab_and_size_and_draws_its_menus_again_on_a_language_change():
    library = read_data_page()
    assert 'readSetting(TAB_KEY, "images")' in library and "writeSetting(TAB_KEY, next)" in library
    assert "SIZES = [6, 8, 12]" in library and 'showTab(s, "images")' in library
    # one function builds the Import, Add images and Export menus; it also runs on a language change
    assert 'document.addEventListener("cl:language", () => paintLanguage(s)' in library
    controls = read_static("js", "components", "data", "data-controls.js")
    assert "paintMenus(s);" in controls[controls.index("export function paintLanguage(") :]
    assert "[data-export-menu]" in library and "[data-import-menu]" in library
    filters = read_static("js", "components", "filter-bar.js")
    assert 'class: "segmented"' in filters and "segmented-levels" in filters  # filters are segmented controls
    tasks = read_static("js", "components", "task-list.js")
    assert 'class: "table tasks-table"' in tasks and "job-row" in tasks and "jobRows(s, task)" in tasks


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


def listed(script: str, name: str) -> tuple[str, ...]:
    found = re.search(name + r" = \[([^\]]+)\]", script)
    assert found is not None
    return tuple(re.findall(r'"([^"]+)"', found.group(1)))


def test_the_upload_grouping_knows_the_same_mask_rules_as_the_server():
    script = (STATIC_DIR / "js" / "components" / "upload-units.js").read_text(encoding="utf-8")
    assert set(listed(script, "MASK_EXTENSIONS")) == masks.MASK_EXTENSIONS
    assert listed(script, "MASK_SUFFIXES") == masks.MASK_SUFFIXES
    assert set(listed(script, "MASK_FOLDERS")) == masks.MASK_FOLDERS
    assert listed(script, "IMAGE_FOLDERS") == masks.IMAGE_FOLDERS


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


def test_every_control_of_a_grid_toolbar_row_shares_one_height_token():
    """Segments, chips, selects and buttons of one toolbar row had four heights (#1287)."""
    tokens = read_static("css", "tokens.css")
    assert "--control-row: var(--control-md);" in tokens
    assert tokens.count("--control-row: var(--hit-min);") == 2  # touch and under 768 px
    learn = read_static("css", "label-learn.css")
    for rule in (
        ".segmented > .review-segment { min-block-size: calc(var(--control-row) - 2px); }",
        ".segmented.review-segments { min-block-size: var(--control-row); }",
        ".review-row .btn-sm { min-block-size: var(--control-row); }",
        ".review-statuses .chip-status { min-block-size: var(--control-row); }",
    ):
        assert rule in learn, rule
    side = read_static("css", "label-side.css")
    for rule in (
        ".review-levels .chip-level { min-block-size: var(--control-row); }",
        ".review-order-select { min-block-size: var(--control-row);",
    ):
        assert rule in side, rule
    assert "min-block-size: 44px" not in learn[learn.index("@media (pointer: coarse) {") :].split("}\n}")[0]
    data = read_static("css", "data.css")
    for rule in (
        ".library-bar .segmented { min-block-size: var(--control-row); }",
        ".library-bar .segmented > button { min-block-size: calc(var(--control-row) - 2px);",
        ".library-bar .btn-sm { min-block-size: var(--control-row); }",
        ".library-bar .scope-field .input { min-block-size: var(--control-row);",
        ".library-bar .image-search .input { inline-size: 100%; min-block-size: var(--control-row);",
    ):
        assert rule in data, rule
    # the Classes page form shares the class name: its margins moved the "+ Class" button off the row centre
    assert ".class-filter .class-add { flex: none; margin: 0;" in read_static("css", "projects.css")


def test_the_chosen_grid_segment_keeps_the_weight_of_the_others():
    """A bold chosen segment changed its width when the choice moved (#1287)."""
    learn = read_static("css", "label-learn.css")
    chosen = learn[learn.index('.segmented > .review-segment[aria-checked="true"] {') :].split("}")[0]
    assert "font-weight: var(--weight-medium);" in chosen
    assert "box-shadow: inset 0 0 0 1px var(--brand);" in chosen
    size = read_static("css", "data.css")
    pressed = size[size.index('.size-control > button[aria-pressed="true"] {') :].split("}")[0]
    assert "font-weight: var(--weight-medium);" in pressed


def test_the_import_and_export_menus_of_data_open_from_the_left_edge_of_their_button():
    """A wide menu right-aligned to its button slid under the sidebar (#884)."""
    css = (STATIC_DIR / "css" / "data.css").read_text(encoding="utf-8")
    assert ".data-actions [data-import-menu] .menu-list { inset-inline: 0 auto;" in css
    desktop = css[css.index("@media (min-width: 768px) {") :][:160]
    assert ".data-actions [data-export-menu] .menu-list { inset-inline: 0 auto; }" in desktop


def test_the_scales_of_the_tokens_follow_the_design_system():
    css = re.sub(
        r"/\*.*?\*/", "", (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8"), flags=re.S
    )
    tokens: dict[str, str] = {}
    for name, value in re.findall(r"(--[\w-]+):\s*([^;]+);", css):
        tokens.setdefault(name, value)  # the first value is the desktop one; media queries override it later
    # type: 11, 12, 13, 14, 16, 20 and 24 px on a 16 px rem; the body is 14 px
    sizes = {
        name: float(tokens[f"--text-{name}"].removesuffix("rem")) * 16
        for name in ("xs", "sm", "base", "md", "lg", "xl", "2xl")
    }
    assert list(sizes.values()) == [11, 12, 13, 14, 16, 20, 24]
    assert "font: var(--text-md)" in (STATIC_DIR / "css" / "app.css").read_text(encoding="utf-8")
    # space: a 4 px scale
    steps = {"0_5": 2, "1": 4, "1_5": 6, "2": 8, "3": 12, "4": 16, "5": 20, "6": 24, "8": 32, "12": 48}
    assert {key: float(tokens[f"--space-{key}"].removesuffix("rem")) * 16 for key in steps} == steps
    # radii: 3 badges, 4 controls, 6 cards, 8 dialogs
    assert [tokens[f"--radius-{name}"] for name in ("xs", "sm", "md", "lg")] == ["3px", "4px", "6px", "8px"]
    # control heights: 28, 32 and 36 px with a mouse
    assert [tokens[f"--control-{name}"] for name in ("sm", "md", "lg")] == ["28px", "32px", "36px"]
    assert re.search(r"--control-md:\s*40px[^}]*--hit-min:\s*44px", css), (
        "touch: 40 px controls, 44 px hit area"
    )
    # only what floats has a shadow
    assert tokens["--elev-0"] == "none" and all(f"--elev-{n}" in tokens for n in (1, 2, 3))
    app = (STATIC_DIR / "css" / "app.css").read_text(encoding="utf-8")
    assert re.search(r"\.card\s*\{[^}]*border: 1px solid var\(--border\)", app, re.S)
    assert not re.search(r"\.card\s*\{[^}]*box-shadow", app, re.S)


def test_the_data_view_is_written_in_the_language_of_the_request(client):
    page = client.get("/", headers={"Accept-Language": "pt-BR"}).text
    assert "Escolher arquivos para importar" in page and "Importar uma pasta" in page
    assert "Choose files to import" not in page
    assert "Este projeto ainda não tem imagens" in page


def test_the_label_view_has_the_three_panels_the_progress_and_the_tools(client):
    page = client.get("/").text
    assert 'id="view-label"' in page
    for marker in (
        'id="label-progress"',
        'id="label-queue"',
        'id="label-filters"',
        'id="label-canvas"',
        'id="label-picker-host"',
        'id="label-current"',
        'id="label-save"',
        'id="label-auto"',
        'id="label-advance"',
        'id="label-undo"',
        'id="label-clear"',
        'id="label-keys"',
    ):
        assert marker in page, marker
    # the three panels are landmarks with a name; the save state is announced
    assert page.count('class="label-queue"') == 1 and page.count('class="label-classes"') == 1
    assert page.count('id="label-auto"') == 1  # the auto-learn bar; the advance checkbox has its own id
    assert re.search(r'id="label-save" role="status"', page)
    assert "/static/css/label.css" in page


def test_the_label_area_is_drawn_from_its_own_template(client):
    router = (STATIC_DIR / "js" / "main.js").read_text(encoding="utf-8")
    assert 'label: "view-label"' in router and "showLabel(" in router
    assert "view-soon" in client.get("/").text  # the placeholder stays for areas without a screen


def test_the_label_view_is_written_in_the_language_of_the_request(client):
    page = client.get("/", headers={"Accept-Language": "pt-BR"}).text
    assert "Imagens para rotular" in page and "Tirar o rótulo" in page and "Desfazer" in page
    assert "Images to label" not in page


def test_the_class_picker_goes_compact_above_thirty_classes_in_script_and_stylesheet():
    script = (STATIC_DIR / "js" / "components" / "class-picker.js").read_text(encoding="utf-8")
    threshold = re.search(r"COMPACT_ABOVE = (\d+)", script)
    assert threshold is not None and int(threshold.group(1)) == 30
    assert "dataset.compact = String(classes.length > COMPACT_ABOVE)" in script
    css = read_label_css()
    assert '.picker[data-compact="true"]' in css


def test_the_label_page_registers_every_shortcut_it_documents():
    script = read_label_screen()
    described = set(re.findall(r't\("(ui\.label\.keys\.[a-z_]+)"\)', script))
    expected = {
        "pick",
        "recent",
        "previous",
        "next",
        "first",
        "last",
        "clear",
        "undo",
        "search",
        "zoom_in",
        "zoom_out",
        "fit",
        "type",
        "accept",
        "confirm",
    }
    assert {key.rsplit(".", 1)[1] for key in described} == expected
    assert "registerScopedHotkeys(" in script


def read_static(*parts):
    return STATIC_DIR.joinpath(*parts).read_text(encoding="utf-8")


def read_data_page():
    """The Data page: `components/data-library.js` and the modules of `components/data/` joined."""
    folder = STATIC_DIR / "js" / "components"
    files = [folder / "data-library.js", *sorted((folder / "data").glob("*.js"))]
    return "\n".join(path.read_text(encoding="utf-8") for path in files)


REVIEW_CORE = ("review-answers.js", "review-view.js", "review-levels.js")


def read_review_core():
    """The review shared by every shape kind (`components/review/`) joined."""
    return "\n".join(read_static("js", "components", "review", name) for name in REVIEW_CORE)


def read_shapes_group(name):
    """A tool of `components/shapes` (`mask-<name>.js` and its parts `<name>-*.js`) joined.

    The review and the threshold also read the shared review modules.
    """
    folder = STATIC_DIR / "js" / "components" / "shapes"
    files = [folder / f"mask-{name}.js", *sorted(folder.glob(f"{name}-*.js"))]
    source = "\n".join(path.read_text(encoding="utf-8") for path in files)
    return "\n".join([source, read_review_core()]) if name in ("review", "threshold") else source


def read_label_css():
    """The stylesheets of the Label workspace joined in the order the page loads them."""
    page = (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    names = re.findall(r"/static/css/(label[a-z-]*[.]css)", page)
    return "\n".join(read_static("css", name) for name in names)


REVIEW_SHARED = ("review-scope.js", "conflict-dialog.js")


def read_label_screen():
    """The modules of the Label screen joined, with the review modules it shares.

    The screen is split in `components/label/label-*.js`.
    """
    folder = STATIC_DIR / "js" / "components" / "label"
    paths = [*sorted(folder.glob("label-*.js")), *(folder.parent / name for name in REVIEW_SHARED)]
    return "\n".join(path.read_text(encoding="utf-8") for path in paths)


def read_polygon_editor():
    """The modules of the polygon editor joined (the editor is split in `components/shapes/polygon-*.js`)."""
    folder = STATIC_DIR / "js" / "components" / "shapes"
    names = ("editor", "state", "dom", "view", "query", "edit", "pointer", "api", "helpers", "config")
    return "\n".join((folder / f"polygon-{name}.js").read_text(encoding="utf-8") for name in names)


def read_labeled_dialog():
    """The labelled import: the source dialog, the preview dialog and the parts both previews share."""
    names = ("labeled-dialog.js", "labeled-preview.js", "import-preview.js")
    return "\n".join(read_static("js", "components", name) for name in names)


BOX_SCREEN_MODULES = (
    "box-screen.js",
    "box-state.js",
    "box-open.js",
    "box-build.js",
    "box-hooks.js",
    "box-paint.js",
    "box-strip.js",
    "box-marks.js",
    "box-answers.js",
    "box-data.js",
    "box-nav.js",
    "box-shortcuts.js",
)


def read_box_screen():
    """The source of the box Label screen.

    Its modules in `components/boxes`, then the review modules it shares.
    """
    source = "\n".join(read_static("js", "components", "boxes", name) for name in BOX_SCREEN_MODULES)
    return "\n".join([source, *(read_static("js", "components", name) for name in REVIEW_SHARED)])


BOX_REVIEW_MODULES = (
    "box-review.js",
    "box-review-state.js",
    "box-review-view.js",
    "box-review-answers.js",
    "box-review-drag.js",
    "box-review-api.js",
)
BOX_EDITOR_MODULES = (
    "box-editor.js",
    "box-geometry.js",
    "box-editor-state.js",
    "box-editor-view.js",
    "box-editor-api.js",
    "box-editor-pointer.js",
)
BOX_DIALOG_MODULES = (
    "boxes-dialog.js",
    "boxes-dialog-parts.js",
    "boxes-dialog-source.js",
    "boxes-dialog-preview.js",
)
BOX_SPLIT = {
    "box-review.js": BOX_REVIEW_MODULES,
    "box-editor.js": BOX_EDITOR_MODULES,
    "boxes-dialog.js": BOX_DIALOG_MODULES,
}


def read_component(name):
    """A component by file name; the box screens live in `components/boxes`.

    The review, the editor and the import dialogs are each several modules, read joined.
    """
    if name == "box-screen.js":
        return read_box_screen()
    if name == "label-screen.js":
        return read_label_screen()
    if name in BOX_SPLIT:
        source = "\n".join(read_static("js", "components", "boxes", part) for part in BOX_SPLIT[name])
        return "\n".join([source, read_review_core()]) if name == "box-review.js" else source
    if name in BOX_SCREEN_MODULES:
        return read_static("js", "components", "boxes", name)
    return read_static("js", "components", *name.split("/"))


def test_the_label_workspace_has_the_strip_the_rail_the_work_area_and_the_tabs(client):
    page = client.get("/").text
    for marker in (
        'class="page-head page-head-actions label-head"',
        'id="label-progress"',
        'id="label-layout"',
        'id="label-queue-panel"',
        'id="label-queue-close"',
        'id="label-rail"',
        'id="label-work"',
        'id="label-tabs"',
        'id="label-panel-classes"',
        'id="label-panel-info"',
    ):
        assert marker in page, marker
    # the queue is hidden until the script opens it (a collapsed panel takes no room)
    assert re.search(r'<aside class="label-queue" id="label-queue-panel"[^>]*\bhidden\b', page)
    # the progress is in the header strip, before the workspace
    assert page.index('id="label-progress"') < page.index('id="label-layout"')


def test_the_label_stylesheet_fits_the_window_and_gives_the_phone_half_the_screen():
    css = read_label_css()
    assert "body[data-workspace] .shell { block-size: 100vh; block-size: 100dvh;" in css
    # the page scrolls only when the rows around the picture do not fit (#1370), never sideways
    assert "min-block-size: 0; overflow-x: hidden; overflow-x: clip; overflow-y: auto; }" in css
    # phones: image 45 to 49% of the height
    assert re.search(r"grid-template-rows: auto auto auto 4[5-9]dvh auto", css)
    assert '.label-layout[data-queue="open"]' in css
    screen = read_label_screen()
    assert 'document.body.dataset.workspace = "label"' in screen
    assert "delete document.body.dataset.workspace" in screen


def test_the_canvas_has_the_five_layers_in_order_and_the_filter_is_view_only():
    script = read_static("js", "components", "label-canvas.js")
    assert 'LAYERS = ["image", "labels", "suggestions", "errors", "heatmap", "handles"]' in script
    assert 'setAttribute("type", "gamma")' in script and "setTune" in script
    css = read_label_css()
    assert ".canvas-layer { position: absolute; inset: 0; pointer-events: none; }" in css


def test_the_canvas_fits_the_image_again_when_the_strips_around_it_settle():
    script = read_static("js", "components", "label-canvas.js")
    # the frame remembers the panel size it was placed for and checks it on the next animation frame: the
    # resize observer stays silent when the panel goes back to its size after a passing redraw (#682)
    assert "placedFor = `${box.width}x${box.height}`;" in script
    assert "s.settling = requestAnimationFrame(() => settled(s));" in script
    assert "if (`${box.width}x${box.height}` !== s.placedFor) {" in script
    assert "  s.onZoom(s.zoom);\n  settle(s);\n}" in script
    assert "new ResizeObserver(() => apply(s)).observe(element);" in script


def test_the_tool_rail_lists_only_tools_that_exist_and_the_tabs_only_panels_that_exist():
    tools = read_static("js", "components", "label-tools.js")
    assert re.search(r"export const TOOLS = \{\s*classification: \[\{", tools)
    # classification has one tool, detection Select, Box and Pan,
    # segmentation Select, Polygon, Brush, Eraser, Click-to-segment and Pan
    assert tools.count('{ id: "') == 10
    assert re.findall(r'\{ id: "([a-z]+)", icon', tools) == [
        "select",
        "polygon",
        "brush",
        "eraser",
        "segment",
        "pan",
        "classify",
        "select",
        "box",
        "pan",
    ]
    assert "segmentation: SHAPE_TOOLS" in tools and "instance_segmentation" not in tools
    screen = read_label_screen()
    ids = re.findall(r'\{ id: "([a-z]+)", label: "ui\.label\.(?:classes|tab\.[a-z]+)"', screen)
    assert ids == ["classes", "info"]


def test_the_image_adjustments_are_kept_per_project_and_can_go_back_to_the_original():
    script = read_static("js", "shell", "image-tune.js")
    assert "image_tune_${projectId}" in script
    assert "ORIGINAL = Object.freeze({ brightness: 100, contrast: 100, gamma: 1 })" in script
    panel = read_static("js", "components", "image-tune.js")
    # a visible Close and the way back to the original
    assert 'icon("close")' in panel and "ui.label.tune.reset" in panel and "ui.close" in panel
    assert 'event.key === "Escape"' in panel


def test_a_search_with_no_result_offers_to_create_the_class_on_the_label_screen_only():
    picker = read_static("js", "components", "class-picker.js")
    assert "onCreate" in picker and "ui.picker.create" in picker
    screen = read_label_screen()
    assert "onCreate: (...args) => createClass(s, ...args)" in screen and "${s.base}/classes" in screen
    # the dialogs of the Data screen only choose
    assert "onCreate" not in read_static("js", "components", "class-dialog.js")


def test_the_first_enter_on_create_only_highlights_it_and_the_second_creates():
    picker = read_static("js", "components", "class-picker.js")
    enter = picker[picker.index("function onEnter(s)") : picker.index("function onKey(s, event)")]
    assert "if (s.armed)" in enter and "create(s);" in enter and "s.armed = true;" in enter
    # armed first, created on the next press
    assert enter.index("s.armed = true;") > enter.index("if (s.armed)")
    assert picker.count("armed = false;") >= 3  # typing, clearing and creating all disarm it
    assert "ui.picker.create_armed" in picker  # announced to a screen reader through the status line


def test_below_1100_px_the_tabs_go_under_the_image_and_the_page_scrolls_so_the_canvas_keeps_a_floor():
    css = read_label_css()
    block = css[css.index("/* 768 to 1099 (a tablet") : css.index("/* under 768: one column")]
    assert "(min-width: 768px) and (max-width: 1099px)" in block
    assert "(min-height: 760px)" not in block  # upright or sideways, the same stacked layout
    assert "grid-template-columns: minmax(0, 1fr); grid-template-rows: auto auto auto;" in block
    assert ".label-classes { grid-column: 1; grid-row: 3;" in css
    assert (
        "body[data-workspace] .page { overflow-y: auto; }" in block
    )  # the page scrolls, the image is not squeezed
    assert (
        ".label-work { min-block-size: var(--picture-min); }" in css
    )  # the floor of every width from 768 px


def test_label_folds_the_model_banner_and_puts_the_answer_strip_under_the_image_on_a_phone():
    panel = read_static("js", "components", "learn-panel.js")
    fold = read_static("js", "components", "learn-fold.js")
    assert 'el("details", { class: "learn-fold"' in panel and "ui.learn.fold.details" in fold
    assert "fold: true" in read_label_screen()
    assert "ui.review.segment_short.review" in read_static("js", "components", "review-filter.js")
    css = read_label_css()
    phone = css[
        css.index("/* phones: a level chip shows its icon") : css.index(
            "/* the filter chips of the levels */"
        )
    ]
    assert "position: sticky; inset-block-end: calc(3.5rem" in phone  # the answers stay above the bottom bar
    assert ".label-stage-top > .label-current:has(.answer-buttons) { grid-row: 5;" in phone


def test_an_empty_list_clears_the_image_and_offers_one_button_in_label_and_data():
    screen = read_label_screen()
    assert (
        "canvas.clear();" in screen
        and '#label-save").hidden = !image' in screen
        and '#label-picker-host").inert = !image' in screen
    )
    assert "emptyList(" in screen and "emptyList(" in read_data_page()
    words = read_static("js", "components", "review-empty.js")
    for key in (
        "ui.review.empty.no_model",
        "ui.review.empty.done",
        "ui.label.empty.labeled",
        "ui.label.empty.unlabeled",
    ):
        assert key in words
    assert "library-nomatch-action" in read_data_page()


def test_an_empty_review_offers_the_images_left_to_label_before_the_ones_kept_to_measure():
    """Issue #1219: Include images kept to measure is the button only when no image waits to be labeled."""
    words = read_static("js", "components", "review-empty.js")
    held = words.index("ui.review.empty.held")
    assert "(review?.to_label ?? 0) === 0" in words[held - 200 : held]


def test_a_suggestion_chip_keeps_the_class_name_and_shows_the_level_word_only_in_a_wide_cell():
    css = read_label_css()
    assert ".suggest-chip.is-mini .suggest-name { flex: 1 1 auto; }" in css
    assert ".suggest-chip.is-mini .suggest-word { display: none; }" in css
    assert "@container (min-width: 11rem) { .suggest-chip.is-mini .suggest-word { display: inline; } }" in css
    assert "container-type: inline-size;" in read_static("css", "data.css")  # the cell is the container
    chip = read_static("js", "components", "provenance-chip.js")
    assert (
        'role: "img", "aria-label": said' in chip
        and "const said = suggestionText(item, level, rejected, anomaly)" in chip
    )  # without the word the name is still said


def test_the_overview_labels_card_is_a_four_column_grid_without_its_own_legend():
    summary = read_static("js", "components", "labels-card.js")
    assert "provenance-legend" not in summary and "createProvenanceLegend" not in summary
    assert 'class: "labels-marker"' in summary and "none: null" in summary  # To label: an empty marker cell
    css = read_static("css", "projects.css")
    assert ".labels-row { display: grid; grid-template-columns: 24px minmax(0, 1fr) 5rem auto;" in css
    assert ".labels-link { grid-column: 2 / -1;" in css  # under the name on a phone


def test_the_legend_draws_the_suggestion_as_a_neutral_chip_and_the_data_button_is_a_help_control():
    legend = read_static("js", "components", "provenance-legend.js")
    assert "legend-swatch" in legend and "legend-bar" in legend
    assert (
        "is-likely" not in legend and 'icon("check")' not in legend
    )  # no level icon: a lone check reads as accepted
    assert (
        'icon("help")' in legend and 'icon("question")' not in legend
    )  # the diamond is the level Don't know
    assert "help:" in read_static("js", "shell", "icons.js")
    assert "@media (min-width: 768px)" in read_label_css()


def test_the_label_calls_use_the_routes_of_the_classification_type():
    for name in ("label-screen.js", "label-session.js"):
        script = read_component(name)
        assert "/labels/" in script
        assert not re.search(r"/api/projects/\$\{[a-zA-Z.]+\}/(labels|classes)", script), name


def test_a_read_that_began_before_a_write_does_not_undo_the_label_of_the_last_image():
    """Keys pressed fast: a stale read of the next image showed it as unlabeled (#883)."""
    session = read_static("js", "components", "label-session.js")
    assert "changes += 1;" in session
    assert "if (at === changes) {" in session and "    changes: () => changes," in session
    screen = read_label_screen()
    assert "const wrote = s.session.changes();" in screen and "s.session.changes() !== wrote" in screen


def test_two_fast_undos_of_a_review_answer_send_one_request_and_the_second_finds_nothing_to_undo():
    """The second Ctrl+Z sent a revision the first was changing: a false "another person" conflict (#915)."""
    boxes = read_component("box-review.js")
    masks = read_shapes_group("review")
    for script, signature, end, held in (
        (boxes, "async function undo(s, id)", "\n}\n", "s."),
        (masks, "async function undo(s, id)", "\n}\n", "s."),
    ):
        body = script[script.index(signature) :]
        body = body[: body.index(end)]
        assert body.index(f"{held}undoable.delete(id);") < body.index(f"await ({held}chains.get(id)"), (
            signature
        )
        assert body.count(f"{held}undoable.delete(id)") == 1 and f"{held}undoable.add(id);" in body, signature


def test_the_queue_can_be_scoped_by_extra_query_parameters():
    script = read_static("js", "components", "label-queue.js")
    assert "setScope" in script and "[value].flat().map((one) => [key, one])" in script


def test_static_files_are_checked_again_before_reuse(client):
    first = client.get("/static/css/app.css")
    assert first.headers["cache-control"] == "no-cache"
    again = client.get("/static/css/app.css", headers={"If-None-Match": first.headers["etag"]})
    assert again.status_code == 304


def test_the_new_project_dialog_chooses_types_and_disables_the_ones_that_arrive_later():
    dialog = read_static("js", "components", "project-dialogs.js")
    assert "types }" in dialog and "disabled: !item.available" in dialog and "ui.type.soon" in dialog
    assert "loadCatalogue" in dialog and 'codeText("type_required")' in dialog


def test_the_type_switcher_shows_only_from_two_types():
    switcher = read_static("js", "components", "type-switcher.js")
    assert "types.length >= 2" in switcher and "hidden: !needsSwitcher(types)" in switcher


def scripts():
    """Every script of the interface with its path."""
    return [(path, path.read_text(encoding="utf-8")) for path in sorted((STATIC_DIR / "js").rglob("*.js"))]


def test_task_and_job_are_the_words_in_both_languages_and_the_type_is_tipo():
    en = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))
    pt = json.loads((STATIC_DIR.parents[1] / "i18n" / "pt.json").read_text(encoding="utf-8"))
    assert en["ui.tasks.title"] == pt["ui.tasks.title"] == "Tasks"
    assert en["ui.tasks.job.name"] == pt["ui.tasks.job.name"] == "Job {n}"
    assert "Tipo" in pt["ui.type.switch"] and "type" in en["ui.type.switch"].lower()
    for key, text in pt.items():
        if key.startswith("ui.tasks."):
            assert "tarefa" not in text.lower() and "trabalho" not in text.lower(), key


def test_the_tasks_panel_lists_tasks_with_jobs_and_deletes_with_the_confirmed_count():
    panel = read_static("js", "components", "task-list.js")
    assert "/tasks?type=" in panel and "/jobs?type=" in panel and "ui.tasks.incomplete" in panel
    assert "labelJob(task.id, job.n)" in panel and 'sectionHref("label", task, job)' in panel
    dialogs = read_static("js", "components", "task-dialogs.js")
    assert (
        "?confirm=${impact.images}" in dialogs
        and 'method: "DELETE"' in dialogs
        and "ui.tasks.delete.body" in dialogs
    )
    assert "/impact?job=${job}" in dialogs and "ui.jobs.delete.renumber" in dialogs
    assert "deleteJobDialog(" in panel and "ui.jobs.menu.delete" in panel
    assert '{ method: "PATCH", body: { name: input.value }' in dialogs


def test_importing_asks_for_the_task_name_and_the_images_per_job_and_remembers_them():
    fields = read_static("js", "components", "task-fields.js")
    assert 'KEY_PREFIX = "job_size_"' in fields and "writeSetting(KEY_PREFIX + projectId" in fields
    for name in ("folder-dialog.js", "labeled-preview.js", "task-dialogs.js"):
        assert "createTaskFields" in read_static("js", "components", name), name
    assert "addFilesDialog(" in read_data_page()


def test_the_folder_import_says_how_to_copy_a_path_and_what_a_task_and_a_job_are():
    # issue #1146: a newcomer did not know how to get the full path, nor what "task" and "job" mean
    fields = read_static("js", "components", "task-fields.js")
    assert 't("ui.tasks.what")' in fields
    assert 't("ui.tasks.what")' in read_static("js", "components", "project-summary.js")  # the Overview tasks
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "Windows" in words["ui.data.folder.help"] and "Mac" in words["ui.data.folder.help"]
        assert "task" in words["ui.tasks.what"].lower() and "job" in words["ui.tasks.what"]
        assert "ImageFolder" not in words["ui.labeled.intro"]


def test_uploads_follow_the_open_task_close_protocol():
    session = read_static("js", "components", "import-session.js")
    assert "batchFields({ taskId, last: index === batches.length - 1" in session
    assert "body: { open: false }" in session  # a cancelled or failed upload closes the task it opened
    upload = read_static("js", "shell", "upload.js")
    assert "value !== null && value !== undefined" in upload


def test_a_phone_gets_one_add_images_menu_instead_of_three_buttons():
    css = read_static("css", "data.css")
    assert ".add-menu { display: none; }" in css
    block = css[css.index("@media (max-width: 899px)") :]
    assert ".add-buttons { display: none; }" in block and ".add-menu { display: block;" in block


def test_a_phone_turns_each_version_into_a_labelled_card_and_the_desktop_table_stays():
    css = read_static("css", "models.css")
    desktop_rule = ".versions-table { max-block-size: none; }"
    phone_media = "@media (max-width: 767px) {"
    desktop = css[: css.index(phone_media, css.index(desktop_rule))]
    # the desktop table has no scroll box of its own: the page scrolls
    assert desktop_rule in desktop
    start = css.index("/* phone: a version is a card")
    block = css[start : css.index("\n}\n", start)]
    # no horizontal scroll on a phone; line 1 version, family, menu; line 2 run and date; two labelled values
    assert phone_media in block and "overflow: visible" in block
    assert (
        '"ver fam fam menu" "run date date date" "ex ex ex ex" "ref ref ref ref" "make make make make"'
        in block
    )
    assert "grid-area: menu" in block and "grid-area: make" in block
    # the selected card is one fill with a 2 px brand rule, and no cell paints its own background over it
    assert (
        'tr[aria-selected="true"] { background: var(--brand-soft); box-shadow: inset 2px 0 0 var(--brand); }'
        in block
    )
    assert 'tr[aria-selected="true"] > * { background: transparent; }' in block
    assert "td:nth-child(6):empty { display: none; }" in block  # no empty block in the card
    assert "content: attr(data-label)" in block
    versions = read_static("js", "components", "version-list.js")
    # the menu cell that the phone rule places on the first line, and the labels of the two values
    assert 'el("td", { class: "row-menu" }' in versions
    assert '"data-label": t("ui.models.versions.card_measure")' in versions


def test_class_chips_of_a_run_wrap_as_whole_chips_and_the_label_filter_rules_stay_scoped():
    projects = read_static("css", "projects.css")
    chip = projects[projects.index("\n.class-chip {") :]
    chip = chip[: chip.index("}")]
    assert "white-space: nowrap" in chip  # a chip never breaks inside
    assert ".class-chip-name { min-inline-size: 0; overflow: hidden; text-overflow: ellipsis;" in projects
    assert "flex-wrap: wrap; gap: var(--space-1_5) var(--space-2)" in projects
    label = read_label_css()
    # the chips of the class filter (one scrolling row on a phone) must not reach the chips of a run
    assert not re.search(r"^\s*\.class-chips \{", label, re.MULTILINE)
    assert label.count(".class-filter .class-chips {") == 2
    models = read_static("css", "models.css")
    assert ".run-history-cards > li {" in models and ".run-history-cards li {" not in models


def test_a_phone_answers_a_suggestion_in_a_bar_under_the_image_with_short_labels():
    css = read_label_css()
    phone = css[css.index("/* the answers are in the flow, in the row under the image") :]
    phone = phone[: phone.index("\n@media (max-width: 479px)")]
    # in the flow (row 4 of the stage), sticky above the bottom bar until it is in place under the image
    assert ".label-stage-top > .label-current:has(.answer-buttons) { grid-row: 5;" in phone
    assert "position: sticky; inset-block-end: calc(3.5rem" in phone
    assert "grid-template-columns: 4fr 3fr 3fr" in phone  # Accept 40 %
    assert ".answer-buttons .btn { min-block-size: 44px; white-space: nowrap;" in phone
    assert "grid-template-rows: auto auto auto 46dvh auto auto auto" in css
    assert ".label-toolbar { grid-row: 6;" in css
    assert "@media (max-width: 479px) {\n  .answer-long { display: none; }" in css
    screen = read_label_screen()
    assert '"ui.review.pick_short"' in screen and '"ui.review.pick_class_short"' in screen


def test_label_keeps_the_auto_learn_setting_in_a_header_bar_with_a_popover_out_of_the_page_flow():
    bar = read_static("js", "components", "auto-learn-bar.js")
    assert (
        "createPopover({ wrapper: element, button, panel, onOpen: fit })" in bar
        and '"aria-haspopup": "dialog"' in bar
    )
    panel = read_static("js", "components", "learn-panel.js")
    # folded (Label): the model line and the row of the setting move into the popover (Models keeps its card)
    assert "createAutoLearnBar({ content: [s.foldRow, s.autoRow.element] })" in panel
    assert "s.autoRow && !s.autoBar ?" in panel and "autoBar: s.autoBar?.element ?? null" in panel
    assert 'id="label-auto"' in (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'q(s, "#label-auto").append(s.learn.autoBar)' in read_label_screen()
    css = read_label_css()
    popover = css[css.index(".auto-pop {") :]
    assert "position: absolute" in popover[: popover.index("}")]  # not part of the page flow
    # opens towards the right of its button: never cut off at the left of the window (#812)
    assert "inset-inline-start: 0;" in popover[: popover.index("}")]
    assert "inset-inline-end" not in popover[: popover.index("}")]
    # under 768 px the popover is a sheet above the bottom bar
    assert ".auto-pop { position: fixed; inset-inline: 0;" in css
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parent.parent / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert {"label", "off", "on", "working", "attention", "set_up"} <= {
            key.rsplit(".", 1)[1] for key in texts if key.startswith("ui.learn.auto.bar.")
        }


def test_the_auto_learn_popover_moves_left_when_the_bar_is_near_the_right_edge():
    """At 1280 px the header wraps and the bar sits at the right: the panel stayed 120 px outside (#889)."""
    bar = read_static("js", "components", "auto-learn-bar.js")
    assert "createPopover({ wrapper: element, button, panel, onOpen: fit })" in bar
    assert "window.innerWidth - margin - panel.offsetWidth - left" in bar
    assert 'getComputedStyle(panel).position === "fixed"' in bar  # the bottom sheet of a phone needs nothing


def test_the_queue_toolbar_has_two_rows_and_the_model_line_is_a_tooltip():
    source = read_static("js", "components", "review-filter.js")
    assert 'el("div", { class: "review-row review-row-lower" }, s.levels, s.statuses)' in source
    assert (
        "s.segments, s.orderBox, s.includeRow, s.everything" in source
    )  # the held toggle sits in the order row
    # only "Updated by m4" and the notice of a deleted version are drawn
    assert 's.source.classList.toggle("is-quiet", newer === null && !orphaned)' in source
    assert ': model === null ? "" : t("ui.review.source", { model })' in source
    css = read_label_css()
    assert ".review-row-lower:not(:has(> :not([hidden]))) { display: none; }" in css  # no empty second row
    phone = css[css.index("/* row 1: the three segments; row 2:") :]
    assert (
        "grid-template-columns: minmax(0, 56%) minmax(0, 1fr)" in phone
        and ".review-row-upper { display: contents; }" in phone
    )


def test_reject_is_not_offered_on_a_dont_know_and_the_key_does_nothing_there():
    screen = read_label_screen()
    assert (
        'guessed ? el("button", { type: "button", class: "btn btn-secondary", text: t("ui.review.rej'
        in screen
    )
    reject = screen[screen.index("function canReject(s) {") :]
    assert "return hasSuggestion(s) && s.openSuggestion.level !== DONT_KNOW;" in reject[: reject.index("}")]


def node_json(module: tuple[str, ...], names: str, expression: str):
    """Evaluate an expression with functions of a module in Node (pure functions need no browser).

    Args:
        module: the path of the module under ``static/js``.
        names: what to import, for example ``"pickNextStep"``.
        expression: the JavaScript expression whose value (as JSON) is returned.

    Returns:
        The value of the expression.
    """
    url = STATIC_DIR.joinpath("js", *module).as_uri()
    script = f'import {{ {names} }} from "{url}";\nconsole.log(JSON.stringify({expression}));'
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    return json.loads(done.stdout)


needs_node = pytest.mark.skipif(NODE is None, reason="Node is not installed")


@needs_node
def test_select_all_shown_becomes_clear_selection_when_every_shown_image_is_selected():
    # issue #1357: the button turned disabled and only the selection bar could clear the selection
    expression = "[[5, 5], [5, 2], [0, 0]].map(([n, k])=> allShownSelected({info: {loaded: n, selected: k}}))"
    module = ("components", "data", "data-paint.js")
    assert node_json(module, "allShownSelected", expression) == [True, False, False]
    paint = read_static("js", "components", "data", "data-paint.js")
    assert '"ui.data.selection.clear_all" : "ui.data.selection.select_all"' in paint
    assert "selectAll.disabled = loaded === 0;" in paint
    selection = read_static("js", "components", "data", "data-selection.js")
    assert "(allShownSelected(s) ? grid.clearSelection() : grid.selectAll())" in selection
    assert texts("en")["ui.data.selection.clear_all"] == "Clear selection ({count})"
    assert texts("pt")["ui.data.selection.clear_all"] == "Limpar seleção ({count})"


def test_removing_images_from_the_project_refreshes_the_chips_and_says_what_each_choice_does():
    # issue #1167: the chips (To label, To review, Labeled) kept the old count after "Remove from project"
    selection = read_static("js", "components", "data", "data-selection.js")
    removing = selection[
        selection.index("async function removeImages") : selection.index("function confirmRemove")
    ]
    assert "s.grid.removeIds(answer.removed);" in removing and "readReview(s);" in removing
    assert 't("ui.data.remove.mode_good_hint")' in selection
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.data.remove.mode_trash_hint"] and texts["ui.data.remove.mode_good_hint"]


def test_the_projects_list_counts_progress_without_the_images_kept_to_measure():
    # issue #1150: the list said 80% (240 of 300) while Overview and Data said 100% (240 of 240)
    card = read_static("js", "components", "project-card.js")
    assert "labelableImages(project.images ?? 0, project.references ?? 0)" in card
    assert "labeledCount(project) / project.images" not in card
    projects = read_static("js", "pages", "projects.js")
    assert "/labels/summary" in projects and ".reference?.total" in projects


def test_settings_draws_the_classes_and_the_danger_zone_only_after_the_types():
    # issue #1168: the Annotation types section arrived a second later and pushed the class table down
    page = read_static("js", "pages", "project.js")
    draw = page[page.index("async function draw()") : page.index("setCurrentProject(project);")]
    assert draw.index("await showSummary();") < draw.index("mountClassPanel(panel, project")
    assert 'q("#project-danger").hidden = true;' in draw and 'q("#project-danger").hidden = false;' in draw


@needs_node
def test_the_header_bar_says_in_one_word_what_the_setting_is_doing():
    expression = (
        '[barState(null), barState({enabled: false, state: "off"}),'
        ' barState({enabled: true, state: "counting"}),'
        ' barState({enabled: true, state: "running"}), barState({enabled: true, state: "pinned"})]'
    )
    shown = node_json(("components", "auto-learn-bar.js"), "barState", expression)
    assert [item["key"] for item in shown] == [
        "ui.learn.auto.bar.off",
        "ui.learn.auto.bar.off",
        "ui.learn.auto.bar.on",
        "ui.learn.auto.bar.working",
        "ui.learn.auto.bar.attention",
    ]
    assert [item["attention"] for item in shown] == [False, False, False, False, True]


@needs_node
def test_the_default_task_name_is_one_more_than_the_highest_task_number():
    names = "suggestTaskName, parseJobSize, jobCount"
    expression = (
        '[suggestTaskName([]), suggestTaskName([{name: "Task 1"}, {name: "task 7"}, {name: "Field trip"}]),'
        ' parseJobSize(""), parseJobSize(" 20 "), parseJobSize("0"), parseJobSize("2.5"),'
        ' parseJobSize("100001"), jobCount(57, 20), jobCount(57, null), jobCount(0, 5)]'
    )
    invalid = {"size": None, "valid": False}
    assert node_json(("components", "task-fields.js"), names, expression) == [
        "Task 1",
        "Task 8",
        {"size": None, "valid": True},
        {"size": 20, "valid": True},
        invalid,
        invalid,
        invalid,
        3,
        1,
        0,
    ]


@needs_node
def test_the_batches_of_an_upload_make_the_task_open_append_to_it_and_close_it():
    expression = (
        '[batchFields({taskId: null, last: false, taskName: "A", jobSize: 20}),'
        ' batchFields({taskId: 3, last: false, taskName: "A", jobSize: 20}),'
        ' batchFields({taskId: 3, last: true, taskName: "A", jobSize: 20}),'
        " batchFields({taskId: null, last: true, taskName: null, jobSize: null})]"
    )
    first, middle, last, single = node_json(("components", "import-session.js"), "batchFields", expression)
    assert first == {"task": None, "task_name": "A", "job_size": 20, "open": True}
    assert middle == {"task": 3, "task_name": None, "job_size": None, "open": True}
    assert last == {"task": 3, "task_name": None, "job_size": None, "open": None}  # no `open` closes the task
    assert single == {"task": None, "task_name": None, "job_size": None, "open": None}


@needs_node
def test_the_scope_of_the_grid_is_a_task_and_a_job_and_never_a_job_alone():
    expression = (
        "[scopeQuery(WHOLE), scopeQuery({task: 2, job: null}), scopeQuery({task: 2, job: 3}),"
        " scopeQuery({task: null, job: 3})]"
    )
    result = node_json(("components", "scope-bar.js"), "scopeQuery, WHOLE", expression)
    assert result == [{}, {"task": "2"}, {"task": "2", "job": "3"}, {}]


@needs_node
def test_a_segment_of_the_review_filters_the_classes_and_a_labeled_state_is_a_status():
    expression = (
        "[segmentFilter({classIds: ['a'], includeHeld: true, order: 'useful'}, 'review', 'low'),"
        " segmentFilter({classIds: [], includeHeld: false, order: 'default'}, 'labeled', null, 'complete')]"
    )
    result = node_json(("components", "review-scope.js"), "segmentFilter", expression)
    assert result == [
        {"kind": "review", "classIds": ["a"], "level": "low", "includeReference": True, "order": "useful"},
        {"kind": "status", "classIds": [], "status": ["complete"], "includeReference": False},
    ]


@needs_node
def test_the_file_name_search_asks_for_the_trimmed_text_and_nothing_when_blank():
    expression = "[searchQuery(''), searchQuery('   '), searchQuery('  IMG_01 '), SEARCH_MAX]"
    result = node_json(("components", "image-search.js"), "searchQuery, SEARCH_MAX", expression)
    assert result == [{}, {}, {"q": "IMG_01"}, 200]


def test_the_data_page_searches_by_file_name_next_to_the_scope_and_composes_it_with_the_filters():
    page = read_data_page()
    assert "createImageSearch(" in page and "...searchQuery(s.nameText)" in page
    assert page.count("grid.setScope(gridScope(s, ") >= 4 and 'q("#data-search")' in page
    assert (
        "imageSearch.refresh()" in page and "ui.data.search_empty" in page and "imageSearch.clear()" in page
    )
    box = read_static("js", "components", "image-search.js")
    assert 'type: "search"' in box and "SEARCH_DELAY_MS" in box and '"Escape"' in box
    assert 'id="data-search"' in (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")


@needs_node
def test_the_ids_filter_reads_the_address_and_asks_for_the_ids_and_nothing_when_there_are_none():
    expression = (
        "[idsFromRoute('#/p/p0001/data?ids=a1,%20b2,,a1,c3'), idsFromRoute('#/p/p0001/data'),"
        " idsFromRoute('#/p/p0001/data?ids=' + Array.from({length: 600}, (_, n) => 'i' + n).join(',')"
        ").length,"
        " idsQuery(['a1', 'b2']), idsQuery([]), routeWithIds('#/p/p0001/data?class=c001', ['a1', 'b2']),"
        " routeWithIds('#/p/p0001/data?ids=a1&class=c001', []), IDS_MAX,"
        " routeWithIds('#/p/p0001/data', ['a1'], 'red rose'),"
        " routeWithIds('#/p/p0001/data?ids=a1&text=x', []),"
        " textFromRoute('#/p/p0001/data?ids=a1&text=red%20rose'), textFromRoute('#/p/p0001/data?ids=a1')]"
    )
    names = "idsFromRoute, idsQuery, routeWithIds, textFromRoute, IDS_MAX"
    result = node_json(("components", "ids-chip.js"), names, expression)
    assert result == [
        ["a1", "b2", "c3"],
        [],
        500,
        {"ids": "a1,b2"},
        {},
        "#/p/p0001/data?class=c001&ids=a1,b2",
        "#/p/p0001/data?class=c001",
        500,
        "#/p/p0001/data?ids=a1&text=red%20rose",
        "#/p/p0001/data",
        "red rose",
        "",
    ]


def test_the_data_page_shows_the_ids_of_a_link_as_a_chip_that_composes_with_the_filters_and_can_be_cleared():
    page = read_data_page()
    assert "createIdsChip(" in page and "...idsQuery(s.ids)" in page and 'q("#data-ids")' in page
    assert "setIds(s, [])" in page and "idsEmptyText(s.idsText)" in page and "idsChip.refresh()" in page
    assert 'id="data-ids"' in (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    chip = read_static("js", "components", "ids-chip.js")
    assert "ui.data.ids.chip" in chip and "ui.data.ids.clear" in chip and "ui.data.ids.empty" in chip


def test_the_anomaly_version_card_links_to_the_normal_images_above_the_threshold_only_when_there_are_some():
    card = read_static("js", "components", "version-card.js")
    assert "export function normalAboveLink(card)" in card and "card.normal_above_threshold" in card
    assert 'sectionHref("data", null, null, { [IDS_KEY]:' in card and "ids.length === 0" in card
    assert "isAnomalyCard(card)" in card and "normalAboveLink(card)," in card
    assert "ui.models.card.normal_above" in card


@needs_node
def test_the_marks_of_an_image_say_what_the_type_draws_and_the_overlay_keeps_the_ratio():
    expression = (
        '[stateText({boxes: 2, complete: true}, (key) => "say:" + key), stateText({boxes: 0}, () => "x")]'
    )
    said, empty = node_json(("components", "status-mark.js"), "stateText", expression)
    assert said == "say:ui.boxes.count, say:ui.status.complete" and empty == ""
    sizes = node_json(
        ("components", "shape-overlay.js"),
        "overlaySize",
        "[overlaySize(4000, 2000), overlaySize(80, 60), overlaySize(1000, 3200)]",
    )
    assert sizes == [
        {"width": 1600, "height": 800},
        {"width": 80, "height": 60},
        {"width": 500, "height": 1600},
    ]


@needs_node
def test_the_image_viewer_draws_the_label_of_every_type_behind_a_show_labels_check():
    kinds, held = node_json(
        ("components", "label-overlay.js"),
        "overlayKind, heldBack",
        '[["classification", "anomaly", "detection", "segmentation"].map(overlayKind),'
        " [heldBack({reference: {seen: false}}), heldBack({reference: {seen: true}}), heldBack({})]]",
    )
    assert kinds == ["class", "class", "boxes", "shapes"] and held == [True, False, False]
    box = node_json(
        ("components", "shape-overlay.js"),
        "boxRect",
        "boxRect([0.1, 0.2, 0.5, 0.25], {width: 800, height: 400})",
    )
    assert box == {"x": 80, "y": 80, "width": 400, "height": 100}
    overlay = read_static("js", "components", "label-overlay.js")
    assert "drawBox(context, layer.shape, layer.item.color, size);" in overlay
    assert "classChip(item)" in overlay and "classSwatch(item)" in overlay
    assert "s.plates.append(boxPlate(layer.shape, layer.item));" in overlay
    assert (
        'readSetting(SETTING, "on") !== "off"' in overlay and 't("ui.data.lightbox.show_labels")' in overlay
    )
    assert "marks?.control, closeX" in read_static("js", "components", "lightbox.js")


@needs_node
def test_open_in_label_of_the_viewer_opens_that_image_among_every_image_of_its_task():
    first, review, image, none = node_json(
        ("components", "review-scope.js"),
        "askedFilter, reviewSegment, askedImage",
        "[askedFilter({classIds: []}, {segment: null, level: null}).kind,"
        ' ["status", "all", "class", "review"].map((kind) => reviewSegment({kind})),'
        ' askedImage({segment: null, imageId: "i1"}), askedImage(null)]',
    )
    assert first == "all" and review == ["labeled", None, None, "review"]
    assert image == {"id": "i1", "index": 0} and none is None
    lightbox = read_static("js", "components", "lightbox.js")
    assert 'hidden: !openInLabel, text: t("ui.data.lightbox.open_in_label")' in lightbox
    assert "close();\n    openInLabel(image);" in lightbox
    data = read_static("js", "components", "data", "data-selection.js")
    assert (
        "requestReview(s.project.id, { segment: null, level: null, includeReference: false, imageId: image.id"
        in data
    )
    assert 'window.location.hash = sectionHref("label", image.task ?? null);' in data
    for path in (("components", "label", "label-screen.js"), ("components", "boxes", "box-build.js")):
        assert "s.queue.reload(s.filter, askedImage(s.asked));" in read_static("js", *path)


@needs_node
def test_the_mark_of_a_thumbnail_says_its_state_what_it_means_and_the_count():
    say = '(key, p = {}) => key + (Object.keys(p).length ? "(" + Object.values(p).join("|") + ")" : "")'
    none, done, empty = node_json(
        ("components", "status-mark.js"),
        "stateHint",
        f"[stateHint({{boxes: 0, complete: true}}, {say}), stateHint({{boxes: 2, complete: true}}, {say}),"
        f" stateHint({{boxes: 0}}, {say})]",
    )
    assert none == "ui.status.mark(ui.status.no_object|ui.status.hint.no_object|ui.boxes.count(0))"
    assert (
        done == "ui.status.mark(ui.status.complete|ui.status.hint.complete|ui.boxes.count(2))" and empty == ""
    )
    grid = read_static("js", "components", "image-grid.js")
    assert "const said = stateHint(image, wordsFor(shaped));" in grid
    assert (
        '{ class: "thumb-marks", title: said }' in grid
        and 'el("span", { class: "sr-only", text: said })' in grid
    )


def test_the_end_of_list_note_of_label_is_written_again_when_the_counts_change():
    screen = read_label_screen()
    assert "s.endNote = false;" in screen and "function showEnd(s) {" in screen
    refresh = screen[screen.index("async function refreshSummary(s)") :]
    refresh = refresh[: refresh.index("s.learn.refresh();")]
    assert "if (s.endNote) {" in refresh and "showEnd(s);" in refresh
    assert "s.endNote = false;" in screen[screen.index("function showNote(") :][:200]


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
    scope = read_static("js", "components", "label-scope.js")
    assert (
        "ui.label.scope.job" in scope
        and "ui.label.scope.previous" in scope
        and "ui.label.scope.next" in scope
    )


def test_a_label_address_with_no_such_task_or_job_links_back_to_the_label_of_the_project():
    """The error keeps the project and hides the keyboard shortcuts button (#876)."""
    scope = read_static("js", "components", "label-scope.js")
    assert "export function showLabelError(root, message, projectId, scoped)" in scope
    assert 'link.href = projectHref(projectId, "label");' in scope
    assert 'root.querySelector("#label-keys").hidden = true;' in scope
    for name in ("label-screen.js", "box-open.js"):
        screen = read_component(name)
        assert "s.project.id, s.scope !== null);" in screen and "showLabelError" in screen, name
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="label-error-link"' in page


def test_every_page_that_shows_a_project_reads_its_types_from_the_type_route():
    for name in ("data.js", "label.js", "project.js", "projects.js"):
        assert "withTypes" in read_static("js", "pages", name), name
    types = read_static("js", "shell", "types.js")
    assert "/api/projects/${projectId}/types`" in types and "/types/${encodeURIComponent(type)}" in types
    assert "project.classes" not in types and ".tasks" not in types
    # the type switcher is in the top bar, for every page of the project (hidden below two types)
    assert "createTypeSwitcher" in read_static("js", "shell", "topbar.js")
    for path in ("components/data-library.js", "pages/project.js"):
        assert "createTypeSwitcher" not in read_static("js", *path.split("/")), path
    assert "createTypeSwitcher" not in read_data_page()


def test_the_label_side_panel_has_a_splitter_and_the_rail_is_icon_only(client):
    page = client.get("/").text
    assert 'id="label-splitter"' in page
    css = read_label_css()
    assert "--side-w: 280px" in css and ".label-splitter" in css
    assert re.search(
        r"\.tool-caption \{ display: none; \}", css
    )  # the name is the tooltip and the accessible name
    assert "mountSplitter(" in read_static("js", "pages", "label.js")


def test_the_shortcuts_dialog_is_written_again_when_the_language_changes():
    dialog = read_static("js", "shell", "shortcuts-dialog.js")
    assert 'addEventListener("cl:language"' in dialog and "buildBody()" in dialog


def test_the_help_button_opens_help_about_the_screen_and_not_only_the_shortcuts(client):
    # issue #1145: "?" only listed the shortcuts, so a first-time user found no help
    page = client.get("/").text
    button = page[page.index('id="help-button"') : page.index("</button>", page.index('id="help-button"'))]
    assert "ui.help.title" in button and "ui.hotkeys.title" not in button
    topbar = read_static("js", "shell", "topbar.js")
    assert 'getElementById("help-button").addEventListener("click", showHelp)' in topbar
    help_dialog = read_static("js", "shell", "help-dialog.js")
    assert "ui.help.screen.${screen}.what" in help_dialog and "ui.help.screen.${screen}.do" in help_dialog
    assert "showShortcuts()" in help_dialog and 'addEventListener("cl:language"' in help_dialog
    assert ".topbar-help { display: none; }" not in read_static("css", "shell.css")  # phones get help too
    screens = ("projects", "app_settings", "overview", "data", "label", "models", "evaluate", "settings")
    steps = ("data", "label", "learn", "review", "evaluate")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert all(texts[f"ui.help.screen.{screen}.{part}"] for screen in screens for part in ("what", "do"))
        assert all(texts[f"ui.help.loop.{step}"] for step in steps)


@needs_node
def test_the_help_names_the_screen_of_each_address():
    routes = (
        '[{kind: "projects"}, {kind: "settings"}, {kind: "not-found"},'
        ' {kind: "project", section: "label"}, {kind: "project", section: "settings"}]'
    )
    screens = node_json(("shell", "help-dialog.js"), "helpScreen", f"{routes}.map(helpScreen)")
    assert screens == ["projects", "app_settings", "projects", "label", "settings"]


@needs_node
def test_the_side_panel_width_stays_between_240_and_520_pixels():
    expression = "[clampWidth(100), clampWidth(300.4), clampWidth(900), clampWidth(NaN), SIDE_WIDTH.default]"
    widths = node_json(("components", "label-splitter.js"), "clampWidth, SIDE_WIDTH", expression)
    assert widths == [240, 300, 520, 280, 280]


def test_the_project_page_picks_the_next_step_from_classes_images_and_labels():
    summary = read_static("js", "components", "project-summary.js")
    assert "pickNextStep" in summary and "ui.next.open_data" in summary and "ui.next.open_label" in summary
    assert 'sectionHref("data")' in summary and 'sectionHref("label")' in summary
    assert "requestTask(" in summary and "drawMetrics" in summary
    assert "ui.type.soon" not in summary  # types that arrive later are not advertised on the page


def test_a_training_started_before_the_page_was_drawn_is_followed_again():
    models = read_static("js", "pages", "models.js")
    assert "findActiveJob(project.id" in models and "job.kind === TRAIN_JOB" in models
    assert (
        "train.adopt(job)" in models
    )  # the card, the disabled button and the versions read again at its end
    train = read_static("js", "components", "train-panel.js")
    assert "adopt: (job)" in train and "await s.ctx.reload();" in train
    poll = read_static("js", "shell", "poll.js")
    assert "export async function findActiveJob" in poll and "FINISHED_STATES.includes(job.state)" in poll


def test_the_train_panel_says_how_many_in_progress_images_are_left_out_and_links_to_them():
    models = read_static("js", "pages", "models.js")
    assert "summary?.status?.in_progress" in models and "inProgress: data.inProgress" in models
    train = read_static("js", "components", "train-panel.js")
    assert "ui.models.train.in_progress" in train and 'status: ["in_progress"]' in train
    library = read_data_page()
    assert '"labeled", "status"' in library  # Data opens with the state a link asked for


def test_models_is_drawn_at_once_with_a_skeleton_and_reads_the_project_and_its_types_together():
    models = read_static("js", "pages", "models.js")
    # the shape of the screen is on the page before any data arrives; the tabs replace it when they are ready
    assert "startLoading(body," in models and "stopLoading();" in models
    loading = read_static("js", "shell", "loading.js")
    assert 'role: "status"' in loading and 'host.setAttribute("aria-busy", "true")' in loading
    assert 'host.removeAttribute("aria-busy")' in loading
    # the types need only the project id, so both requests go out at once (no chain of two round trips)
    assert "loadTypes(projectId).catch(() => [])" in models and ".then(withTypes)" not in models
    css = read_static("css", "models.css")
    assert ".models-skeleton" in css and ".skeleton-layout" in css and "@keyframes skeleton-pulse" in css
    assert "@media (prefers-reduced-motion: no-preference) {\n  .skeleton {" in css


def test_a_learning_that_was_queued_before_the_panel_was_drawn_is_followed_again():
    panel = read_static("js", "components", "learn-panel.js")
    assert "async function adopt(s)" in panel and "findActiveJob(s.projectId" in panel
    assert "item.params.learn_type === type" in panel  # the embedding that queues the learning counts too
    assert "adopt(s);" in panel and "await finish(s, ended);" in panel


def test_every_progress_bar_is_named_by_the_line_that_says_what_it_shows():
    """A `<progress>` needs a name (ARIA 1.2): each one points at its title or status line (#1212)."""
    for name in ("learn-panel", "example-dialog", "export-card", "import-card", "archive-card"):
        source = read_static("js", "components", f"{name}.js")
        assert (
            "aria-labelledby" in source[source.index('el("progress"') :][:200]
            or 'bar.setAttribute("aria-labelledby"' in source
        ), name


def test_the_learn_panel_reads_the_models_state_when_it_is_created_so_the_button_is_right_on_opening():
    panel = read_static("js", "components", "learn-panel.js")
    assert "refresh(s);\n  adopt(s);\n  return {" in panel
    label = read_label_screen()
    assert "createLearnPanel(" in label  # Label relies on the panel's own first read


def test_names_are_shown_and_read_out_instead_of_internal_ids():
    js = STATIC_DIR / "js"
    activity = (js / "shell" / "activity.js").read_text(encoding="utf-8")
    assert (
        "names.get(job.project)" in activity and '"/api/projects"' in activity
    )  # the project name, not p0001
    runs = (js / "components" / "run-list.js").read_text(encoding="utf-8")
    assert "text: runName(run)" in runs and "ui.models.runs.name" in runs and "text: run.job" not in runs
    picker = (js / "components" / "model-picker.js").read_text(encoding="utf-8")
    assert (
        "id: `pick-family-${item.id}-name`" in picker
        and '"aria-labelledby": `pick-family-${item.id}-name`' in picker
    )
    assert "aria-disabled" not in picker  # only usable families
    dialogs = (js / "components" / "project-dialogs.js").read_text(encoding="utf-8")
    assert '"aria-labelledby": `np-type-${item.id}-title`' in dialogs
    compare = (js / "components" / "compare-panel.js").read_text(encoding="utf-8")
    assert 'el("caption", { class: "sr-only", text: t("ui.models.compare.classes") })' in compare


def test_the_new_project_dialog_ticks_no_type_and_enter_without_one_goes_to_the_types():
    # issue #1367: Enter in the name created a classification project without the type ever being chosen
    dialogs = read_static("js", "components", "project-dialogs.js")
    assert "checked: first" not in dialogs
    assert "submitOnEnter(body, () => cards.hidden || typeChosen(body, general));" in dialogs
    chosen = dialogs[dialogs.index("function typeChosen(") : dialogs.index("function placeError(")]
    assert 'general.textContent = codeText("type_required");' in chosen
    assert "body.querySelector('input[name=\"np-type\"]:not(:disabled)')?.focus();" in chosen
    create = dialogs[dialogs.index("async function create()") : dialogs.index("const dialog = openDialog(")]
    assert "if (!cards.hidden && !typeChosen(body, general)) {" in create


@needs_node
def test_change_type_is_in_the_project_menu_and_the_overview_and_says_what_happens_to_the_classes():
    # issue #1367: a type chosen by mistake could only be fixed by deleting the project
    card = read_static("js", "components", "project-card.js")
    assert 'icon: "sliders", onSelect: () => actions.changeType(project)' in card
    page = read_static("js", "pages", "projects.js")
    assert "changeTypeDialog(project, project.type, () => refresh(project.id))" in page
    summary = read_static("js", "components", "project-summary.js")
    assert "onChange: (type) => changeTypeDialog(project, type, onTypeAdded)," in summary
    assert 'onclick: () => onChange(item.id) }, icon("sliders"), t("ui.project.menu.change_type"))' in summary
    dialog = read_static("js", "components", "change-type-dialog.js")
    # a type that holds work says why it cannot change, and nothing can be sent
    assert 'codeText("type_not_empty", { type: t(`ui.type.${type}.chip`) })' in dialog
    assert 's.submit.disabled = blocked || chosen(s) === "";' in dialog
    notes = node_json(
        ("components", "change-type-dialog.js"),
        "classNotes",
        '[classNotes("classification", "anomaly"), classNotes("anomaly", "detection")]',
    )
    assert notes == [
        ["ui.project.change_type.classes", "ui.project.change_type.to_anomaly"],
        ["ui.project.change_type.classes", "ui.project.change_type.from_anomaly"],
    ]
    for lang in ("en", "pt"):
        assert "{type}" in texts(lang)["error.type_not_empty"]


def test_the_suggestion_chip_is_shown_once_in_the_answer_bar_never_over_the_image():
    css = read_label_css()
    suggestion = read_static("js", "components", "label-suggestion.js")
    assert "suggest-overlay" not in css and "suggest-overlay" not in suggestion
    assert "suggestionChip" not in suggestion and "createSuggestionOutline" in suggestion
    screen = read_label_screen()
    assert screen.count("suggestionChip(") == 1  # the strip of the answer bar
    phone = css[css.index("@media (max-width: 767px)") :]
    assert ".label-current { flex-wrap: wrap;" in phone and ".current-chip { flex: 0 1 auto;" in phone
    projects = (STATIC_DIR / "css" / "projects.css").read_text(encoding="utf-8")
    assert ".metrics .metric-value { font-size: var(--text-xl); white-space: nowrap; }" in projects


def test_the_label_queue_panel_scrolls_inside_itself_and_its_filters_fit():
    css = read_label_css()
    assert "grid-template-rows: minmax(0, 1fr);" in css  # the workspace row is as tall as the window leaves
    assert "#label-queue { flex: 1; min-block-size: 0;" in css  # the host of the list may shrink
    assert "scrollbar-width: thin;" in css and "grid-auto-rows: max-content;" in css
    assert ".label-queue .segmented { flex-wrap: wrap; inline-size: 100%; }" in css


@needs_node
def test_the_label_scope_is_kept_per_project_as_text_and_read_back():
    names = "formatScope, parseScope"
    expression = (
        "[formatScope({task: null, job: null}), formatScope({task: 3, job: null}),"
        " formatScope({task: 3, job: 2}), parseScope('project'), parseScope(null), parseScope('7'),"
        " parseScope('7/12'), parseScope('7/x'), parseScope('')]"
    )
    seen = node_json(("components", "label-scope.js"), names, expression)
    assert seen == [
        "project",
        "3",
        "3/2",
        None,
        None,
        {"task": 7, "job": None},
        {"task": 7, "job": 12},
        None,
        None,
    ]


@needs_node
def test_an_image_with_objects_or_marked_complete_counts_as_labeled_in_the_scope_progress():
    expression = (
        "[hasLabel({label: {class_id: 'c1'}, boxes: 0, complete: false}),"
        " hasLabel({label: null, boxes: 3, complete: true}),"
        " hasLabel({label: null, boxes: 0, complete: true}),"
        " hasLabel({label: null, boxes: 0, complete: false}), hasLabel({label: null})]"
    )
    seen = node_json(("components", "label-scope.js"), "hasLabel", expression)
    assert seen == [True, True, True, False, False]


def test_label_has_the_task_and_job_selects_and_opens_where_the_person_left_it():
    screen = read_label_screen()
    assert "createScopeBar({ projectId: s.project.id" in screen and "function changeScope(s, next)" in screen
    assert "label_scope_${s.project.id}" in screen and "window.location.replace(sectionHref(" in screen
    assert "scopeExists(" in screen  # a task or job that is gone is not opened again
    css = read_label_css()
    assert ".label-scope-host .scope-bar" in css and ".label-scope-host[hidden]" in css


@needs_node
def test_a_name_with_no_class_picked_is_not_counted_as_labelled_and_blocks_the_import():
    expression = (
        "summarize([{name: 'a', images: 3}, {name: 'b', images: 2}], new Map(["
        "['a', {action: 'existing', classId: null, newName: 'a'}], "
        "['b', {action: 'existing', classId: 'c1', newName: 'b'}]]), [{id: 'c1', name: 'Normal'}])"
    )
    total = node_json(("components", "labeled-mapping.js"), "summarize", expression)
    assert (total["labelled"], total["unassigned"], total["ignored"]) == (2, 3, 0)
    dialog = read_labeled_dialog()
    assert "sum.unassigned > 0" in dialog and 'return t("ui.labeled.unassigned")' in dialog


@needs_node
def test_teaching_from_a_few_in_an_anomaly_project_gives_defect_no_example():
    totals = "[{key: 'id:c001', name: 'Normal', images: 14}, {key: 'id:c002', name: 'Defect', images: 12}]"
    only = "Infinity, new Set(['id:c001'])"
    expression = (
        f"[splitCounts({totals}, 'teach_some', 10, {only}), splitCounts({totals}, 'teach_some', 10), "
        f"splitCounts({totals}, 'teach_all', 10, {only})]"
    )
    anomaly, plain, everything = node_json(("components", "labeled-purpose.js"), "splitCounts", expression)
    assert [(row["name"], row["taught"], row["reference"]) for row in anomaly["rows"]] == [
        ("Normal", 10, 4),
        ("Defect", 0, 12),
    ]
    assert (anomaly["taught"], anomaly["reference"]) == (10, 16)
    assert plain["taught"] == 20 and everything["taught"] == 26
    dialog = read_labeled_dialog()
    assert "createPurposeChooser({ onChange: ignore, anomaly })" in dialog and "teachKeys" in dialog


@needs_node
def test_the_next_step_follows_the_classes_the_images_and_the_labels():
    expression = (
        "[[0, 0, 0], [2, 0, 0], [2, 5, 0], [2, 5, 2], [2, 5, 5]]"
        ".map(([classes, images, labeled]) => pickNextStep({classes, images, labeled}))"
    )
    steps = node_json(("components", "project-summary.js"), "pickNextStep", expression)
    assert steps == ["classes", "images", "label", "keep", "done"]


@needs_node
def test_the_next_step_points_at_the_review_when_only_suggestions_are_left():
    cases = "[[100, 5, 0, 95], [100, 5, 30, 65], [100, 5, 30, 0], [100, 100, 0, 0], [100, 0, 0, 100]]"
    expression = (
        f"{cases}.map(([images, labeled, toLabel, toReview]) =>"
        " pickNextStep({classes: 2, images, labeled, toLabel, toReview}))"
    )
    steps = node_json(("components", "project-summary.js"), "pickNextStep", expression)
    # suggestions wait and every image has one: review; images still to label, or none waiting: as before
    assert steps == ["review", "keep", "keep", "done", "review"]
    summary = read_static("js", "components", "project-summary.js")
    assert '["label", "keep", "review"].includes(step)' in summary
    assert "toReview: waiting?.to_review" in summary


@needs_node
def test_the_next_step_points_to_the_versions_once_the_project_has_some():
    cases = "[[0, false], [9, false], [9, true], [0, true], [1, false], [1, true]]"
    expression = (
        f"{cases}.map(([versions, hasCurrent]) => [0, 3].map((references) =>"
        " pickNextStep({classes: 2, images: 100, labeled: 100 - references, references,"
        " versions, hasCurrent})))"
    )
    steps = node_json(("components", "project-summary.js"), "pickNextStep", expression)
    # every image that can be labeled is labeled (the references are not labeled)
    # no versions: as before; versions and none current: choose one; one current: up to date; a single
    # version that is not current: make it current (issue #1155: there was nothing to choose among)
    expected = [["done", "ready"], ["versions", "versions"], ["current", "current"], ["done", "ready"]]
    assert steps == [*expected, ["version", "version"], ["current", "current"]]
    left = "pickNextStep({classes: 2, images: 100, labeled: 50, versions: 9, hasCurrent: false})"
    assert node_json(("components", "project-summary.js"), "pickNextStep", left) == "keep"
    unmeasured = "{classes: 2, images: 100, labeled: 100, versions: 1, hasCurrent: true, measured: false}"
    unmeasured = f"pickNextStep({unmeasured})"
    assert node_json(("components", "project-summary.js"), "pickNextStep", unmeasured) == "unmeasured"


def test_the_overview_reads_the_versions_and_opens_models_with_the_models_icon():
    summary = read_static("js", "components", "project-summary.js")
    assert "current: info.current" in summary and "versions: versions.models.length" in summary
    assert 'modelsHref(projectId, "versions")' in summary
    assert (
        '["version", "versions"].includes(step)' in summary
        and "firstVersion: versions.models[0]?.number" in summary
    )
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{model}" in texts["ui.next.version.text"] and texts["ui.next.version.title"]
    assert 'icon("tag"), t("ui.next.open_models")' not in summary
    icons = read_static("js", "shell", "icons.js")
    assert "models:" in icons


@needs_node
def test_hidden_reference_labels_are_not_work_to_do_in_the_next_step():
    cases = (
        "[[2, 100, 10, 90], [2, 100, 4, 90], [2, 100, 0, 90], "
        "[2, 100, 0, 100], [2, 100, 5, 0], [2, 100, 100, 0]]"
    )
    expression = (
        f"{cases}.map(([classes, images, labeled, references]) => "
        "pickNextStep({classes, images, labeled, references}))"
    )
    steps = node_json(("components", "project-summary.js"), "pickNextStep", expression)
    assert steps == ["ready", "keep", "label", "measure", "keep", "done"]
    sums = "[labelableImages(1344, 1284), labelableImages(5), labelableImages(3, 9)]"
    assert node_json(("components", "project-summary.js"), "labelableImages", sums) == [60, 5, 0]


@needs_node
def test_the_progress_is_counted_against_all_the_images():
    expression = "[progressFraction(59, 128), progressFraction(5, 0), progressFraction(9, 4)]"
    assert node_json(("shell", "progress.js"), "progressFraction", expression) == [59 / 128, 0, 1]


def test_every_screen_says_the_progress_with_the_same_function():
    # Overview, Label, Data and the task list share shell/progress.js; none divides on its own
    for parts in (
        ("components", "label-progress.js"),
        ("components", "task-list.js"),
        ("components", "data", "data-paint.js"),
        ("components", "project-summary.js"),
    ):
        source = read_static("js", *parts)
        assert "shell/progress.js" in source, parts
        assert not re.search(r"formatPercent\([^)]*/ ", source), parts
    texts_en = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert "{progress}" in texts_en["ui.data.context"] and "ui.tasks.progress" not in texts_en


def test_the_import_report_is_one_line_with_the_folder_name_and_the_details_on_demand():
    report = read_static("js", "components", "import-report.js")
    assert "report-compact" in report and "folderName(report.path)" in report and "aria-expanded" in report
    assert "ui.data.report.sum.done" in report and "hidden: !expanded" in report
    css = read_static("css", "data.css")
    assert ".report-more[hidden] { display: none; }" in css
    assert "folderName(state.path)" in read_static("js", "components", "import-card.js")


@needs_node
def test_a_report_names_the_folder_and_not_its_whole_path():
    windows = r'folderName("C:\\Users\\you\\MT_Crack")'
    expression = f'[{windows}, folderName("/home/you/MT_Crack/"), folderName("/"), folderName(null)]'
    assert node_json(("shell", "format.js"), "folderName", expression) == ["MT_Crack", "MT_Crack", "/", ""]


def test_no_script_uses_the_deprecated_routes_or_the_deprecated_project_fields():
    for path, text in scripts():
        assert not re.search(r"/api/projects/\$\{[\w.]+\}/(labels|classes)\b", text), path.name
        assert not re.search(r"(?<![\w.])project\.tasks\b", text), (
            path.name
        )  # a text key may say project.tasks.x
        assert "ui.task." not in text, path.name


@needs_node
def test_the_report_after_a_reload_adds_up_every_batch_of_the_task():
    expression = """(() => {
  const job = (id, added, images) => ({
    id, state: "done", params: {source: "upload"},
    result: {counts: {added, duplicates: 0, refused: 0, ignored: 0, total: added, masks: 0, masks_unsure: 0},
             task: {id: 4, name: "Upload test", images, open: false}},
  });
  const first = job("a", 200, 200), last = job("b", 10, 210);
  const report = reportOfLast(last, [last, first]);
  const alone = reportOfLast(last, [last]);
  return [report.counts.added, report.task.images, report.task.name, report.jobId, alone.counts.added];
})()"""
    result = node_json(("components", "import-session.js"), "reportOfLast", expression)
    assert result == [210, 210, "Upload test", "b", 10]


@needs_node
def test_the_query_of_an_address_is_read_written_and_kept_by_the_redirect():
    names = "parseHash, legacyRedirect, projectHref, readQuery, withQueryKey"
    expression = """(() => ({
  read: [readQuery("#/p/p0001/data?class=c001,c004"), readQuery("#/p/p0001/data"), readQuery("#/x?a=1&b=%20&a=2&=z&c")],
  parsed: parseHash("#/p/p0001/data?class=c001").query,
  href: [projectHref("p0001", "data", null, null, { class: "c001,c004" }), projectHref("p0001", "label", 3, 2, { class: "c002" }), projectHref("p0001", "data", null, null, { class: "" })],
  set: [withQueryKey("#/p/p0001/data", "class", "c001"), withQueryKey("#/p/p0001/data?class=c001&x=1", "class", ""), withQueryKey("#/p/p0001/data?x=1", "class", "c002,c003")],
  keep: [legacyRedirect("#/p/p0001/data?class=c001,c004", null), legacyRedirect("#/p/p0001/data/?class=c001", null)],
  broken: readQuery("#/p/p0001/data?class=%E0%A4%A"),
}))()"""  # noqa: E501 (JavaScript lines)
    result = node_json(("shell", "routes.js"), names, expression)
    assert result["read"] == [{"class": "c001,c004"}, {}, {"a": "2", "b": " ", "c": ""}]
    assert result["parsed"] == {"class": "c001"}
    assert result["href"] == [
        "#/p/p0001/data?class=c001,c004",
        "#/p/p0001/label/3/2?class=c002",
        "#/p/p0001/data",
    ]
    assert result["set"] == [
        "#/p/p0001/data?class=c001",
        "#/p/p0001/data?x=1",
        "#/p/p0001/data?x=1&class=c002,c003",
    ]
    assert result["keep"] == [
        None,
        "#/p/p0001/data?class=c001",
    ]  # a good address stays; a short one keeps its query
    assert result["broken"] == {}


@needs_node
def test_the_image_filter_takes_several_classes_and_composes_them_with_the_other_filters():
    names = "ALL, filterQuery"
    expression = """(() => ({
  query: [
    filterQuery(ALL),
    filterQuery({ kind: "class", classIds: ["c003"] }),
    filterQuery({ kind: "class", classIds: ["c003", "c004"] }),
    filterQuery({ kind: "labeled", classIds: ["c001"] }),
    filterQuery({ kind: "review", classIds: ["c001", "c002"], level: "uncertain", includeReference: true }),
    filterQuery({ kind: "to_label", classIds: [] }),
    filterQuery({ kind: "level", classIds: ["c002"], level: "likely" }),
    filterQuery({ kind: "reference", classIds: ["c001"] }),
    filterQuery({ kind: "unlabeled" }),
    filterQuery({ kind: "to_label", classIds: [], order: "useful" }),
    filterQuery({ kind: "review", classIds: [], level: "likely", order: "useful" }),
  ],
}))()"""
    result = node_json(("shell", "image-filter.js"), names, expression)
    assert result["query"] == [
        "state=all",
        "state=all&class_id=c003",
        "state=all&class_id=c003&class_id=c004",
        "state=labeled&class_id=c001",
        "suggested=true&sort=review&level=uncertain&include_reference=true&class_id=c001&class_id=c002",
        "suggested=false",
        "state=all&level=likely&class_id=c002",
        "role=reference",
        "state=unlabeled",
        "suggested=false&sort=useful",
        "suggested=true&sort=useful&level=likely",
    ]


@needs_node
def test_the_chip_check_lists_the_images_marked_as_having_no_object_where_a_version_found_a_box():
    expression = """[
  filterQuery({ kind: "review", classIds: ["c001"], level: CHECK }),
  filterQuery({ kind: "review", classIds: [], level: CHECK, order: "useful", includeReference: true }),
]"""
    result = node_json(("shell", "image-filter.js"), "CHECK, filterQuery", expression)
    assert result == [
        "suggested=true&check=true&sort=review&class_id=c001",
        "suggested=true&check=true&sort=useful&include_reference=true",
    ]
    chips = read_static("js", "components", "review-filter.js")
    assert "function checkChip(s)" in chips and "...(s.boxes ? [checkChip(s)] : [])" in chips
    assert '"ui.review.check"' in chips and '"ui.review.check_hint"' in chips and "count(s, CHECK)" in chips
    empty = read_static("js", "components", "review-empty.js")
    assert "level === CHECK" in empty and "ui.review.empty.check" in empty
    strip = read_box_screen()
    assert "guess?.check" in strip and "ui.boxreview.check_note" in strip


@needs_node
def test_choosing_classes_alone_shows_the_labelled_images_and_inside_a_segment_keeps_the_segment():
    expression = """(() => ({
  alone: [withClassIds(ALL, ["c001"]), withClassIds({ kind: "class", classIds: ["c001"] }, []), withClassIds({ kind: "reference", classIds: [] }, ["c002"])],
  segment: [withClassIds({ kind: "review", classIds: [], level: "uncertain", includeReference: true }, ["c001", "c002"]), withClassIds({ kind: "to_label", classIds: ["c001"] }, [])],
}))()"""  # noqa: E501 (JavaScript lines)
    result = node_json(("shell", "image-filter.js"), "ALL, withClassIds", expression)
    assert result["alone"] == [
        {"kind": "class", "classIds": ["c001"]},
        {"kind": "all", "classIds": []},
        {"kind": "class", "classIds": ["c002"]},
    ]
    assert result["segment"] == [
        {"kind": "review", "classIds": ["c001", "c002"], "level": "uncertain", "includeReference": True},
        {"kind": "to_label", "classIds": []},
    ]


@needs_node
def test_a_class_name_is_cut_at_eighteen_characters_and_an_empty_list_names_its_classes():
    expression = """(() => ({
  cut: [shortName("Hail"), shortName("a".repeat(18)), shortName("b".repeat(19))],
}))()"""
    result = node_json(("components", "class-filter.js"), "shortName", expression)
    assert result["cut"] == ["Hail", "a" * 18, "b" * 18 + "…"]
    empty = read_static("js", "components", "review-empty.js")
    assert "classNames.length > 0" in empty and "ui.filter.show_all_classes" in empty
    bar = read_static("js", "components", "filter-bar.js")
    assert "createClassFilter" in bar and "chip-class" not in bar


@needs_node
def test_the_browser_and_the_server_give_the_same_state_to_every_image_of_boxes():
    cases = list(itertools.product((0, 1, 3), (False, True), (0, 1, 2)))
    expression = f"{json.dumps(cases)}.map(([boxes, complete, absent]) => boxStatus(boxes, complete, absent))"
    browser = node_json(("shell", "image-filter.js"), "boxStatus", expression)
    server = [
        box_status(
            LabelEntry(
                "a" * 16,
                1,
                None,
                None,
                objects=boxes,
                boxes=(("c001", boxes),) if boxes else (),
                complete=complete,
                absent=tuple(f"c{number:03d}" for number in range(2, 2 + absent)),
            )
        )
        for boxes, complete, absent in cases
    ]
    assert browser == server and set(server) == set(STATUSES)


@needs_node
def test_the_filter_by_states_has_a_query_and_leaves_the_list_when_the_image_changes_state():
    names = "filterQuery, matchesStatus"
    expression = """(() => ({
  query: [
    filterQuery({ kind: "status", classIds: [], status: ["complete"] }),
    filterQuery({ kind: "status", classIds: ["c001"], status: ["complete", "no_object"], includeReference: true }),
    filterQuery({ kind: "status", classIds: [] }),
  ],
  match: [
    matchesStatus({ kind: "status", status: ["in_progress"] }, 2, false),
    matchesStatus({ kind: "status", status: ["in_progress"] }, 2, true),
    matchesStatus({ kind: "status", status: ["complete", "no_object"] }, 0, true),
    matchesStatus({ kind: "labeled" }, 0, false),
  ],
}))()"""  # noqa: E501 (JavaScript lines)
    result = node_json(("shell", "image-filter.js"), names, expression)
    assert result["query"] == [
        "state=all&status=complete",
        "state=all&status=complete&status=no_object&include_reference=true&class_id=c001",
        "state=all",
    ]
    assert result["match"] == [True, False, True, True]


@needs_node
def test_the_classes_of_the_filter_live_in_the_route_and_unknown_ones_are_dropped():
    names = "classIdsFromRoute, routeWithClasses, CLASS_FILTER_MAX"
    expression = """(() => {
  const classes = ["c001", "c002", "c003", "c004"].map((id) => ({ id }));
  return {
    read: [
      classIdsFromRoute("#/p/p0001/data?class=c004,c001", classes),
      classIdsFromRoute("#/p/p0001/data?class=c009,c002,c002", classes),
      classIdsFromRoute("#/p/p0001/data?class=c009", classes),
      classIdsFromRoute("#/p/p0001/data", classes),
      classIdsFromRoute("#/p/p0001/data?class=", classes),
    ],
    write: [
      routeWithClasses("#/p/p0001/data", ["c004", "c001"], classes),
      routeWithClasses("#/p/p0001/data?class=c001&x=1", [], classes),
      routeWithClasses("#/p/p0001/data", ["c009"], classes),
    ],
    round: classIdsFromRoute(routeWithClasses("#/p/p0001/data", ["c003", "c002"], classes), classes),
    max: CLASS_FILTER_MAX,
  };
})()"""
    result = node_json(("shell", "image-filter.js"), names, expression)
    assert result["read"] == [["c001", "c004"], ["c002"], [], [], []]
    assert result["write"] == ["#/p/p0001/data?class=c001,c004", "#/p/p0001/data?x=1", "#/p/p0001/data"]
    assert result["round"] == ["c002", "c003"]
    assert result["max"] == 50


@needs_node
def test_the_segment_of_the_filter_lives_in_the_route_and_another_one_is_a_step_back_undoes():
    # issue #1364: the segment was not in the address, so Back did not go to the segment before
    names = "segmentFromRoute, keepSegmentInRoute"
    expression = """(() => {
  const steps = [];
  globalThis.window = { location: { hash: "#/p/p0001/data?class=c001" }, history: {
    pushState: (state, title, url) => { steps.push(["push", url]); window.location.hash = url; },
    replaceState: (state, title, url) => { steps.push(["replace", url]); window.location.hash = url; },
  } };
  keepSegmentInRoute({ kind: "review", classIds: [] });
  keepSegmentInRoute({ kind: "review", classIds: [] });
  keepSegmentInRoute({ kind: "status", status: ["complete"] });
  keepSegmentInRoute({ kind: "all", classIds: [] });
  keepSegmentInRoute({ kind: "to_label", classIds: [] }, false);
  return {
    steps,
    read: ["?segment=review", "?segment=labeled&class=c001", "?segment=other", ""].map(
      (query) => segmentFromRoute(`#/p/p0001/data${query}`),
    ),
  };
})()"""
    result = node_json(("shell", "image-filter.js"), names, expression)
    assert result["steps"] == [
        ["push", "#/p/p0001/data?class=c001&segment=review"],
        ["push", "#/p/p0001/data?class=c001&segment=labeled"],
        ["push", "#/p/p0001/data?class=c001"],
        ["replace", "#/p/p0001/data?class=c001&segment=to_label"],
    ]
    assert result["read"] == ["review", "labeled", None, None]


@needs_node
def test_addresses_are_read_and_old_ones_are_rewritten_to_the_project_routes():
    names = "parseHash, legacyRedirect, projectHref"
    expression = """(() => {
  const read = (hash) => { const { kind, projectId, section, scope } = parseHash(hash); return [kind, projectId, section, scope]; };
  return {
    app: [read(""), read("#/projects"), read("#/settings"), read("#/whatever")],
    project: [read("#/p/p0001/overview"), read("#/p/p0001/data"), read("#/p/p0002/models"), read("#/p/p0001/settings")],
    label: [read("#/p/p0001/label"), read("#/p/p0001/label/3"), read("#/p/p0001/label/3/2"), read("#/p/p0001/label/x/2")],
    unknown_section: read("#/p/p0001/nope"),
    bad_id: [read("#/p/xyz/data"), read("#/p/")],
    href: [projectHref("p0001"), projectHref("p0001", "data"), projectHref("p0001", "label", 3), projectHref("p0001", "label", 3, 2), projectHref("p0001", "data", 3, 2)],
    old: ["#/data", "#/label", "#/label/3", "#/label/3/2", "#/models", "#/evaluate", "#/overview", "#/projects/p0007"].map((hash) => legacyRedirect(hash, "p0001")),
    no_project: ["#/data", "#/label/3/2"].map((hash) => legacyRedirect(hash, null)),
    keep: ["", "#/projects", "#/settings", "#/p/p0001/data", "#/p/p0001/label/3/2"].map((hash) => legacyRedirect(hash, "p0001")),
    complete: ["#/p/p0001", "#/p/p0001/", "#/p/p0001/nope", "#/p/p0001/data/"].map((hash) => legacyRedirect(hash, null)),
    unknown: ["#/foo", "#/foo/bar", "#/projects/", "#/settings/x", "#/nada?x=1"].map((hash) => legacyRedirect(hash, "p0001")),
  };
})()"""  # noqa: E501 (JavaScript lines)
    result = node_json(("shell", "routes.js"), names, expression)
    assert result["app"] == [
        ["projects", None, None, None],
        ["projects", None, None, None],
        ["settings", None, None, None],
        ["projects", None, None, None],
    ]
    assert [item[:3] for item in result["project"]] == [
        ["project", "p0001", "overview"],
        ["project", "p0001", "data"],
        ["project", "p0002", "models"],
        ["project", "p0001", "settings"],
    ]
    assert [item[3] for item in result["label"]] == [
        None,
        {"task": 3, "job": None},
        {"task": 3, "job": 2},
        None,
    ]
    assert result["unknown_section"][:3] == ["project", "p0001", "overview"]
    assert [item[0] for item in result["bad_id"]] == ["not-found", "not-found"]
    assert result["href"] == [
        "#/p/p0001/overview",
        "#/p/p0001/data",
        "#/p/p0001/label/3",
        "#/p/p0001/label/3/2",
        "#/p/p0001/data",  # only Label takes a task and a job
    ]
    assert result["old"] == [
        "#/p/p0001/data",
        "#/p/p0001/label",
        "#/p/p0001/label/3",
        "#/p/p0001/label/3/2",
        "#/p/p0001/models",
        "#/p/p0001/evaluate",
        "#/p/p0001/overview",
        "#/p/p0007/overview",
    ]
    assert result["no_project"] == ["#/projects", "#/projects"]  # nothing to open: the list of projects
    assert result["keep"] == [None] * 5
    assert result["complete"] == [
        "#/p/p0001/overview",
        "#/p/p0001/overview",
        "#/p/p0001/overview",
        "#/p/p0001/data",
    ]
    assert result["unknown"] == ["#/projects", "#/projects", "#/projects", "#/settings", "#/projects"]  # #876


@needs_node
def test_the_tab_of_models_is_part_of_its_address():
    names = "parseHash, legacyRedirect, modelsHref"
    expression = """(() => {
  const tab = (hash) => parseHash(hash).tab;
  return {
    tabs: ["#/p/p0001/models", "#/p/p0001/models/train", "#/p/p0001/models/runs", "#/p/p0001/models/versions", "#/p/p0001/models/nope", "#/p/p0001/data/runs"].map(tab),
    old_query: [tab("#/p/p0001/models?tab=versions"), tab("#/p/p0001/models?tab=nope"), tab("#/p/p0001/models/runs?tab=versions")],
    href: [modelsHref("p0001"), modelsHref("p0001", "versions"), modelsHref("p0001", "nope"), modelsHref("p0001", "train", { family: "cls-memory-dinov2" })],
    keep: ["#/p/p0001/models", "#/p/p0001/models/versions", "#/p/p0001/models/runs?run=j1"].map((hash) => legacyRedirect(hash, null)),
    rewrite: ["#/p/p0001/models?tab=runs", "#/p/p0001/models/nope", "#/p/p0001/models/versions/x", "#/models"].map((hash) => legacyRedirect(hash, "p0001")),
  };
})()"""  # noqa: E501 (JavaScript lines)
    result = node_json(("shell", "routes.js"), names, expression)
    assert result["tabs"] == [None, "train", "runs", "versions", None, None]  # only Models has tabs
    assert result["old_query"] == ["versions", None, "runs"]  # the path wins over an old `?tab=`
    assert result["href"] == [
        "#/p/p0001/models",
        "#/p/p0001/models/versions",
        "#/p/p0001/models",
        "#/p/p0001/models/train?family=cls-memory-dinov2",
    ]
    assert result["keep"] == [None, None, None]
    assert result["rewrite"] == [
        "#/p/p0001/models/runs",  # an old link with the tab in the query
        "#/p/p0001/models",
        "#/p/p0001/models/versions",
        "#/p/p0001/models",
    ]


def test_a_click_on_a_models_tab_is_a_step_of_the_history_and_the_first_tab_replaces_the_address():
    models = read_static("js", "pages", "models.js")
    assert 'window.history[opening ? "replaceState" : "pushState"]' in models
    assert "tabs = createTabs(project, panels, (name) => placeTab(project.id, name, opening));" in models
    assert "parseHash(window.location.hash).tab" in models
    assert "readQuery(window.location.hash).tab" not in models
    train = read_static("js", "components", "train-panel.js")
    assert 'modelsHref(projectId, "train", writeChoice(choice))' in train  # the family choice keeps the tab


def test_the_title_is_the_new_section_and_the_page_shows_a_placeholder_while_the_project_is_read():
    main = read_static("js", "main.js")
    assert "currentProject()?.id === route.projectId ? currentProject().name" in main
    assert "startLoading(view, SECTION_SHAPES[route.section]" in main and "waiting?.();" in main
    project = read_static("js", "pages", "project.js")
    assert 'startLoading(root.querySelector("#project-loading"), "cards"' in project
    assert "draw().finally(stopLoading);" in project
    template = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="project-loading"' in template


def test_an_import_report_is_shown_until_the_person_leaves_the_data_page():
    library = read_data_page()
    assert 'signal.addEventListener("abort", () => {' in library
    assert "writeSetting(DISMISSED_KEY, s.shownReport.report.jobId);" in library


@needs_node
def test_g_then_a_letter_goes_to_a_section_and_any_other_key_disarms_it():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
globalThis.HTMLElement = class {{}};
globalThis.document = {{ addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => null }};
const {{ initHotkeys, registerHotkey, listHotkeys }} = await import("{url}");
const seen = [];
registerHotkey({{ after: "KeyG", codes: ["KeyD"], label: "g d", description: () => "Go to Data", handler: () => seen.push("data") }});
registerHotkey({{ codes: ["KeyX"], label: "x", description: () => "plain", handler: () => seen.push("x") }});
initHotkeys();
const press = (code, extra = {{}}) => listener({{ code, key: "", target: null, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{}}, ...extra }});
press("KeyD");                       // d alone does nothing
press("KeyG"); press("KeyD");        // g then d goes
press("KeyG"); press("KeyX"); press("KeyD");  // g then another key: x runs, and d alone is idle again
press("KeyG", {{ ctrlKey: true }}); press("KeyD");  // Ctrl+G is not the first key
console.log(JSON.stringify({{ seen, listed: listHotkeys().map((item) => item.label) }}));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    result = json.loads(done.stdout)
    assert result["seen"] == ["data", "x"]
    assert result["listed"] == ["g d", "x"]


@needs_node
def test_a_page_letter_shortcut_does_not_swallow_the_g_sequences():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
globalThis.window = globalThis;
globalThis.HTMLElement = class {{}};
class Field extends HTMLElement {{
  value = ""; closest() {{ return this; }} dispatchEvent() {{}}
}}
globalThis.HTMLInputElement = Field;
const field = new Field();
globalThis.Event = class {{}};
globalThis.document = {{ activeElement: null, addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => null }};
const {{ initHotkeys, registerHotkey, registerScopedHotkeys }} = await import("{url}");
const seen = [];
registerHotkey({{ after: "KeyG", codes: ["KeyM"], label: "g m", description: () => "Models", handler: () => seen.push("models") }});
const letter = (event) => event.key.length === 1;
registerScopedHotkeys([{{ match: letter, label: "A-Z", description: () => "type", handler: (event) => {{ seen.push("search:" + event.key); document.activeElement = field; field.value = event.key; }} }}], new AbortController().signal);
initHotkeys();
const press = (key, code) => {{
  const event = {{ code, key, target: null, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{ this.defaultPrevented = true; }} }};
  listener(event);
}};
press("g", "KeyG"); press("m", "KeyM");   // the sequence wins over the letter
press("a", "KeyA");                        // a letter that starts no sequence searches at once
document.activeElement = null; field.value = "";
press("g", "KeyG"); press("a", "KeyA");   // g was the start of a class name: search "g", then "a" typed after it
const typed = field.value;
document.activeElement = null; field.value = "";
press("g", "KeyG");                        // alone: the search opens when the moment is over
const early = [...seen];
await new Promise((resolve) => setTimeout(resolve, 1700));
console.log(JSON.stringify({{ seen, early, typed, late: field.value }}));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    result = json.loads(done.stdout)
    assert result["seen"] == ["models", "search:a", "search:g", "search:g"]
    assert result["early"] == ["models", "search:a", "search:g"] and result["typed"] == "ga"
    assert result["late"] == "g"


# ---------- Models: Train and Runs ----------


def test_the_models_area_is_drawn_from_its_own_template_script_and_stylesheet(client):
    page = client.get("/").text
    assert '<template id="view-models">' in page and 'id="models-body"' in page
    assert "/static/css/models.css" in page
    router = (STATIC_DIR / "js" / "main.js").read_text(encoding="utf-8")
    assert 'models: "view-models"' in router and "showModels(" in router


def test_the_models_stylesheet_uses_only_tokens_and_no_raw_colours():
    css = re.sub(
        r"/\*.*?\*/", "", (STATIC_DIR / "css" / "models.css").read_text(encoding="utf-8"), flags=re.S
    )
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgb\(|hsl\(", css), "colours belong in tokens.css"
    defined: set[str] = set()
    for sheet in ("tokens.css", "app.css", "projects.css", "models.css"):
        defined.update(
            re.findall(r"(--[\w-]+)\s*:", (STATIC_DIR / "css" / sheet).read_text(encoding="utf-8"))
        )
    used = set(re.findall(r"var\((--[\w-]+)", css))
    assert not used - defined, f"undefined custom properties: {sorted(used - defined)}"


def test_the_models_scripts_call_the_routes_of_the_type_and_never_write_a_label():
    code = "".join(
        (STATIC_DIR / "js" / name).read_text(encoding="utf-8")
        for name in ("components/train-panel.js", "components/runs-feed.js", "pages/models.js")
    )
    for route in ("/train", "/runs", "/models", "/api/families", "/api/devices", "/api/jobs/"):
        assert route in code, route
    assert "/labels" not in code.replace("/labels/summary", "")  # a training never writes a label
    assert "weights_consent_required" in code  # the first download asks first


@needs_node
def test_a_training_is_started_with_only_the_parameters_the_person_changed():
    names = "changedParams, defaultsFor"
    expression = (
        "[changedParams({epochs: 12, rotations: true, seed: 0}, {epochs: 12, rotations: false, seed: 0}),"
        " defaultsFor({variants: [{id: 'a'}, {id: 'b'}], defaults: {cpu: {variant: 'a', params: {epochs: 12}},"  # noqa: E501 (JavaScript)
        " cuda: {variant: 'b', params: {epochs: 30}}}}, 'cuda')]"
    )
    changed, defaults = node_json(("shell", "families.js"), names, expression)
    assert changed == {"rotations": True}
    assert defaults == {"variant": "b", "params": {"epochs": 30}}


@needs_node
def test_a_family_says_why_it_cannot_be_used_and_the_test_family_is_never_offered():
    names = "unavailableReason, offered, classesWith"
    base = (
        "{id: 'x', functionality: 'classification', needs: {min_per_class: 4}, extra: 'ml',"
        " missing: ['torch'], licence: {code: 'Apache-2.0'}}"
    )
    expression = (
        f"[unavailableReason({{...{base}, status: 'needs_extra'}}, null),"
        f" unavailableReason({{...{base}, status: 'not_available'}}, null),"
        f" unavailableReason({{...{base}, status: 'licence_gate'}}, null),"
        f" unavailableReason({{...{base}, status: 'installed'}}, {{per_class: {{a: 20, b: 3}}}}),"
        f" unavailableReason({{...{base}, status: 'installed'}}, {{per_class: {{a: 20, b: 4}}}}),"
        " offered([{id: 'fake-memory', functionality: 'classification'},"
        " {id: 'cls-a', functionality: 'classification'}, {id: 'det-a', functionality: 'detection'}],"
        " 'classification').map((item) => item.id),"
        " classesWith({a: 5, b: 1, c: 5}, 5)]"
    )
    result = node_json(("shell", "families.js"), names, expression)
    assert result[0]["key"] == "needs_extra" and result[1] is None
    assert [item["key"] for item in result[2:4]] == ["licence", "few_examples"]
    assert result[0]["params"] == {"extra": "ml", "missing": "torch"}
    assert result[3]["params"] == {"per_class": 4, "ready": 1}
    assert result[4] is None
    assert result[5] == ["cls-a"] and result[6] == 2


@needs_node
def test_the_test_families_are_offered_only_in_test_mode_and_boxes_say_how_many_a_class_has():
    names = "visibleFamilies, offered, unavailableReason, licenceChips"
    catalogue = "[{id: 'fake-detect', functionality: 'detection'}, {id: 'det-a', functionality: 'detection'}]"
    detector = "{id: 'd', status: 'installed', needs: {min_per_class: 30}, licence: {code: 'MIT'}}"
    expression = (
        f"[offered(visibleFamilies({{families: {catalogue}}}), 'detection').map((item) => item.id),"
        f" offered(visibleFamilies({{families: {catalogue}, test_families: true}}), 'detection').map((item) => item.id),"  # noqa: E501 (JavaScript)
        f" unavailableReason({detector}, {{unit: 'boxes', min_classes: 1, per_class: {{a: 12, b: 3}}}}),"
        f" unavailableReason({detector}, {{unit: 'boxes', min_classes: 1, per_class: {{a: 30, b: 3}}}}),"
        " unavailableReason({status: 'installed', licence: {verified: false}}, null),"
        " licenceChips({licence: {code: 'Apache-2.0', kind: 'permissive'}}).map((chip) => chip.key),"
        " licenceChips({licence: {code: 'X', gated: true, research_only: true, verified: false}})"
        ".map((c) => c.key)"
        "]"
    )
    hidden, shown, few, enough, unverified, permissive, gated = node_json(
        ("shell", "families.js"), names, expression
    )
    assert hidden == ["det-a"] and shown == ["fake-detect", "det-a"]
    assert few == {"key": "few_boxes", "params": {"per_class": 30, "have": 12}} and enough is None
    assert unverified["key"] == "not_verified"
    assert permissive == ["permissive"] and gated == ["gated", "research_only", "not_verified"]


@needs_node
def test_the_weights_licence_is_given_only_when_it_differs_from_the_code_licence():
    # issue #1534: FROST and INSID3 showed Apache-2.0 alone, their weights are under the DINOv3 licence
    expression = (
        "[licenceParts({licence: {code: 'Apache-2.0', weights: 'dinov3-license'}}),"
        " licenceParts({licence: {code: 'MIT', weights: 'MIT'}}), licenceParts({})]"
    )
    frost, same, none = node_json(("shell", "families.js"), "licenceParts", expression)
    assert frost == {"code": "Apache-2.0", "weights": "dinov3-license"}
    assert same == {"code": "MIT", "weights": None} and none == {"code": "", "weights": None}


@needs_node
def test_a_detection_run_names_its_steps_and_where_it_stopped():
    names = "boxSteps, isBoxRun, boxRunLine"
    expression = (
        "[boxSteps({state: 'running', step: 'measuring'}).map((item) => item.state),"
        " boxSteps({state: 'done', step: 'writing'}).every((item) => item.state === 'done'),"
        " boxSteps({state: 'cancelled', step: 'finding'}).map((item) => item.state),"
        " isBoxRun({step: 'reading'}), isBoxRun({history: []}),"
        " boxRunLine({number: 1, measure: {status: 'none'}}, 'F').reserve,"
        " boxRunLine({number: 1, measure: {status: 'measured', n: {images: 3},"
        " map50: {value: 0.4, low: 0.3, high: 0.5}}}, 'F').reserve]"
    )
    running, done, cancelled, box, epochs, reserve, measured = node_json(
        ("components", "run-detail.js"), names, expression
    )
    assert running == ["done", "done", "current", "pending"] and done is True
    assert cancelled == ["done", "stopped", "pending", "pending"]
    assert (box, epochs, reserve, measured) == (True, False, True, False)


@needs_node
def test_the_measure_of_boxes_places_its_interval_and_names_the_class_under_the_floor():
    names = "barPlaces, shortClass, referenceLeft, completeWord, curveDrawing"
    classes = "[{class: 'a', instances: 12, enough: true}, {class: 'b', instances: 4, enough: false},"
    classes += " {class: 'c', instances: 7, enough: false}]"
    curve = "{recall: [0, 0.5, 1], precision: [1, 0.5, 0]}"
    box = "{width: 120, height: 120, left: 10, right: 10, top: 10, bottom: 10}"
    expression = (
        "[barPlaces({value: 0.41, low: 0.3, high: 0.52}), barPlaces({value: 1.2, low: -0.1, high: 1}, 100),"
        f" shortClass({{classes: {classes}}}), shortClass({{classes: []}}),"
        " referenceLeft({subset: {total: 1214}}, 1198), referenceLeft({subset: {total: 10}}, 10),"
        " referenceLeft({}, 3), completeWord({images: 3, of: 3}), completeWord({images: 1, of: 3}),"
        f" completeWord(undefined), curveDrawing({curve}, {{value: 0.5}}, {{value: 0.5}}, {box})]"
    )
    bar, clipped, short, none, left, same, unknown, all_, some, missing, drawing = node_json(
        ("components", "evaluate-boxes.js"), names, expression
    )
    assert bar == {"low": 28.8, "high": 49.9, "point": 39.4}
    assert clipped == {"low": 0, "high": 100, "point": 100}
    assert short == {"class": "b", "instances": 4} and none is None
    assert left == {"made": 1214, "left": 1198} and same is None and unknown is None
    assert (all_, some, missing) == ("all", "some", "none")
    assert drawing["line"] == "10,10 60,60 110,110" and drawing["point"] == {"x": 60, "y": 60}
    assert [tick["at"] for tick in drawing["ticks"]] == [0, 0.25, 0.5, 0.75, 1]


@needs_node
def test_the_learning_curve_of_boxes_reads_map50_against_boxes_per_class():
    card = (
        "{number: 2, family: 'f', support: {n: 10, per_class: {a: 30, b: 10}}, counts: {instances: 40},"
        " measure: {status: 'measured', primary: 'map50', n: {images: 50, instances: 120},"
        " map50: {value: 0.4, low: 0.3, high: 0.5}}}"
    )
    points = node_json(
        ("shell", "measure.js"),
        "curvePoints, isBoxMeasure",
        f"[curvePoints([{card}], 2), isBoxMeasure({{n: 3}})]",
    )
    (point,), plain = points
    assert point["x"] == 20 and point["value"] == 0.4 and point["current"] is True and plain is False


@needs_node
def test_the_errors_view_asks_for_what_is_filtered_and_moves_with_j_and_k():
    names = "errorsQuery, countParts, moveWithKey, KINDS"
    state = "{threshold: null, classId: '', kinds: new Set(KINDS), sort: 'worst', offset: 0}"
    some = "{threshold: 0.5, classId: 'c1', kinds: new Set(['missed', 'extra']), sort: 'missed', offset: 50}"
    expression = (
        f"[errorsQuery({state}), errorsQuery({some}), countParts({{extra: 2, missed: 1, duplicate: 0}}),"
        " moveWithKey(3, 0, 'j'), moveWithKey(3, 2, 'ArrowRight'), moveWithKey(3, 1, 'k'),"
        " moveWithKey(0, 0, 'j'), moveWithKey(3, 1, 'x')]"
    )
    plain, filtered, parts, down, last, up, empty, other = node_json(
        ("components", "box-errors.js"), names, expression
    )
    assert plain == "sort=worst&offset=0&limit=50"
    assert filtered == "threshold=0.5&class_id=c1&kind=extra&kind=missed&sort=missed&offset=50&limit=50"
    assert parts == [{"kind": "extra", "count": 2}, {"kind": "missed", "count": 1}]
    assert (down, last, up, empty, other) == (1, 2, 0, None, None)


def test_the_errors_view_never_offers_to_promote_or_save_a_threshold():
    view = read_static("js", "components", "box-errors.js")
    assert "labels/promote" not in view and 'method: "POST"' not in view and "method:" not in view


@needs_node
def test_a_gpu_only_family_stays_choosable_and_states_the_requirement_as_a_tag():
    family = "{status: 'not_available', devices: {cpu: 'no', cuda: 'good'}, licence: {}}"
    reason = node_json(("components", "model-picker.js"), "familyReason", f"familyReason({family}, null)")
    assert reason is None
    picker = read_static("js", "components", "model-picker.js")
    assert 'family.devices?.cpu === "no"' in picker and "ui.models.picker.requires_gpu" in picker


NETWORKS = (
    "const net = (id, group, approach = 'memory', extra = {}) => ({id, group, approach, variants: [{id: 's'}],"  # noqa: E501 (JavaScript)
    " ...extra});"
)


@needs_node
def test_networks_are_grouped_only_when_there_are_enough_of_them_in_enough_groups():
    names = "shouldGroup, groupNetworks"
    five = "['dino', 'dino', 'clip', 'clip', 'cnn'].map((g, i) => net(`n${i}`, g))"
    six = "['dino', 'dino', 'clip', 'clip', 'cnn', 'cnn'].map((g, i) => net(`n${i}`, g))"
    one = "['dino', 'dino', 'dino', 'dino', 'dino', 'dino'].map((g, i) => net(`n${i}`, g))"
    lone = "['dino', 'dino', 'dino', 'dino', 'clip', 'cnn'].map((g, i) => net(`n${i}`, g))"
    many = "Array.from({length: 15}, (_, i) => net(`n${i}`, ['dino', 'clip', 'cnn', 'domain'][i % 4]))"
    expression = (
        f"(() => {{ {NETWORKS} return [shouldGroup({five}), shouldGroup({six}), shouldGroup({one}),"
        f" shouldGroup({lone}), shouldGroup({many}),"
        f" groupNetworks([net('a', 'cnn'), net('b', undefined), net('c', 'dino')], (n) => (n.id === 'c' ? 'no' : null))"  # noqa: E501 (JavaScript)
        ".map((g) => [g.id, g.networks.length, g.usable])]; })()"
    )
    five_, six_, one_, lone_, many_, groups = node_json(("shell", "families.js"), names, expression)
    assert (five_, six_, one_, lone_, many_) == (False, True, False, False, True)
    assert groups == [["dino", 1, 0], ["cnn", 1, 1], ["other", 1, 1]]


@needs_node
def test_the_recommended_network_and_the_order_of_the_rows():
    names = "recommendedNetwork, orderNetworks"
    networks = (
        "[net('tune', 'dino', 'finetune'), net('mem', 'dino'), net('rec', 'clip', 'memory', {recommended_for: ['cpu']}),"  # noqa: E501 (JavaScript)
        " net('bio', 'domain'), net('off', 'dino')]"
    )
    reason = "(n) => (n.id === 'off' ? 'no' : null)"
    expression = (
        f"(() => {{ {NETWORKS} const all = {networks}; return ["
        f"recommendedNetwork(all, {reason}, 'cpu').id, recommendedNetwork(all, {reason}, 'cuda').id,"
        f" recommendedNetwork([net('bio', 'domain')], () => null, 'cpu').id,"
        f" recommendedNetwork(all, () => 'no', 'cpu'), orderNetworks(all, {reason}, 'cpu').map((n) => n.id)]; }})()"  # noqa: E501 (JavaScript)
    )
    cpu, cuda, domain, none, order = node_json(("shell", "families.js"), names, expression)
    assert (cpu, cuda, domain, none) == ("rec", "mem", "bio", None)
    assert order == ["rec", "mem", "bio", "tune", "off"]


@needs_node
def test_the_choice_of_the_picker_goes_in_the_address_without_values_it_cannot_use():
    names = "readChoice, writeChoice"
    networks = "[net('cls-memory-dinov2', 'dino'), net('cls-memory-timm', 'cnn')]"
    expression = (
        f"(() => {{ {NETWORKS} const all = {networks}; return ["
        " readChoice({family: 'dino', network: 'cls-memory-dinov2', size: 's'}, all),"
        " readChoice({family: 'nope', network: 'missing', size: 'x'}, all),"
        " readChoice({family: 'dino', network: 'cls-memory-timm', size: 'huge'}, all),"
        " writeChoice({group: 'dino', network: 'cls-memory-dinov2', size: null})]; })()"
    )
    good, bad, mixed, written = node_json(("shell", "families.js"), names, expression)
    assert good == {"group": "dino", "network": "cls-memory-dinov2", "size": "s"}
    assert bad == {"group": None, "network": None, "size": None}
    assert mixed == {"group": "cnn", "network": "cls-memory-timm", "size": None}
    assert written == {"tab": "train", "family": "dino", "network": "cls-memory-dinov2"}


@needs_node
def test_a_run_row_says_its_measure_and_examples_in_words():
    names = "runName, measureCell, examplesCell, moveSelection, runReason, mergeRuns, primaryOf"
    measured = "{state: 'done', model: 2, measure: {status: 'measured', primary: 'macro_f1', n: 240, macro_f1: {value: 0.82, low: 0.74, high: 0.89}}}"  # noqa: E501 (JavaScript)
    boxes = "{state: 'done', model: 3, measure: {status: 'measured', primary: 'map50', n: {images: 60, instances: 143}, map50: {value: 0.4, low: 0.3, high: 0.5}}}"  # noqa: E501 (JavaScript)
    expression = (
        f"[runName({{seq: 14}}), measureCell({measured}), measureCell({boxes}),"
        " measureCell({state: 'done', model: 2, measure: {status: 'not_enough_data'}}),"
        " measureCell({state: 'cancelled', model: null}), measureCell({state: 'done', model: 1, measure: null}),"  # noqa: E501 (JavaScript)
        " examplesCell({support: {images: 320}}), examplesCell({support: {images: 320, boxes: 1840}}), examplesCell({}),"  # noqa: E501 (JavaScript)
        " moveSelection(3, 0, 'ArrowDown'), moveSelection(3, 0, 'ArrowUp'), moveSelection(3, 1, 'End'),"
        " moveSelection(0, 0, 'Home'), runReason({state: 'failed', error: 'interrupted'}), runReason({state: 'done'}),"  # noqa: E501 (JavaScript)
        " mergeRuns([{job: 'j2'}, {job: 'j1'}], [{job: 'j1'}, {job: 'j0'}]).map((run) => run.job),"
        f" primaryOf({boxes}.measure).key]"
    )
    result = node_json(("components", "run-list.js"), names, expression)
    name, classes, detect, short, cancelled, unmeasured, images, both, unknown = result[:9]
    down, up, end, none, interrupted, quiet, merged, key = result[9:]
    assert name == "ui.models.runs.name" or "14" in name
    assert all(isinstance(text, str) for text in (classes, detect, short, unmeasured, images, both))
    assert cancelled == "–" and unknown == "–"
    assert (down, up, end, none) == (1, 0, 2, None) and quiet == "" and interrupted
    assert merged == ["j2", "j1", "j0"] and key == "ui.evaluate.box.map"


@needs_node
def test_a_queued_learning_is_named_without_a_number_and_keeps_the_feed_reading():
    names = "runName, runReason, measureCell, examplesCell"
    expression = (
        "[runName({state: 'queued', seq: null}), runName({state: 'running', seq: 4}),"
        " runReason({state: 'queued'}), measureCell({state: 'queued'}), examplesCell({state: 'queued'})]"
    )
    queued, running, reason, measure, examples = node_json(("components", "run-list.js"), names, expression)
    assert queued == "ui.models.runs.queued_name" and running != queued
    assert reason == "" and measure == "–" and examples == "–"
    going = node_json(
        ("components", "runs-feed.js"),
        "isGoing",
        "['queued', 'running', 'done', 'cancelled'].map((state) => isGoing({state}))",
    )
    assert going == [True, True, False, False]


@needs_node
def test_the_train_card_follows_the_next_training_after_one_is_cancelled():
    runs = (
        "[{job: 'j9', kind: 'memory', state: 'queued'}, {job: 'j8', kind: 'finetune', state: 'queued'},"
        " {job: 'j7', kind: 'finetune', state: 'queued'}, {job: 'j6', kind: 'finetune', state: 'done'}]"
    )
    expression = f"[nextTraining({runs}, 'j8'), nextTraining({runs}, 'j7'), nextTraining([], 'j1')]"
    after_eight, after_seven, none = node_json(("components", "train-panel.js"), "nextTraining", expression)
    assert after_eight == {"id": "j7"} and after_seven == {"id": "j8"} and none is None


def test_a_queued_learning_is_named_by_its_place_and_its_phone_card_says_the_size():
    runs = read_static("js", "components", "run-list.js")
    assert 't("ui.models.runs.queued_name", { place: run.place ?? 1 })' in runs
    assert 'el("span", { class: "muted", text: familyText(s.ctx, run) })' in runs  # family and size


def test_a_queued_learning_can_be_removed_from_the_runs_and_the_train_card():
    runs = read_static("js", "components", "run-list.js")
    assert '["running", "queued"].includes(run.state)' in runs and "ui.models.run.remove_queue" in runs
    assert 't("ui.models.runs.queued_note")' in runs
    train = read_static("js", "components", "train-panel.js")
    assert 'item.state !== "queued"' in train  # no run card for a training that has not started
    assert "ui.models.run.remove_queue" in train and "ui.models.train.removed" in train
    assert 'queued: "ui.models.state.queued"' in read_static("js", "components", "run-detail.js")


@needs_node
def test_a_version_names_the_suggestions_that_are_left():
    expression = (
        "[suggestedLevels({boxes: 50, likely: 0, uncertain: 46}),"
        " suggestedLevels({boxes: 30, likely: 29, uncertain: 1}),"
        " suggestedLevels({n: 30, likely: 21, uncertain: 9, dont_know: 0})]"
    )
    rest, boxes, image = node_json(("components", "version-card.js"), "suggestedLevels", expression)
    assert rest == "ui.models.card.suggested_rest" and boxes == "ui.models.card.suggested"
    # issue #1540: a type of the whole image always names Don't know, as the review chips of Label do
    assert image == "ui.models.card.suggested_rest"


@needs_node
def test_runs_versions_and_evaluate_count_the_levels_of_the_suggestions_the_same_way():
    # issue #1531: Evaluate said "every suggestion is Uncertain, Don't know: 0" while Runs said 8 Don't know
    expression = (
        "[levelCounts({n: 8, likely: 0, uncertain: 0, dont_know: 8}),"
        " levelCounts({boxes: 50, likely: 0, uncertain: 46}), levelCounts(null)]"
    )
    kept, boxes, none = node_json(("shell", "measure.js"), "levelCounts", expression)
    assert kept == {"likely": 0, "uncertain": 0, "dontKnow": 8}
    assert boxes == {"likely": 0, "uncertain": 46, "dontKnow": 4} and none["dontKnow"] == 0
    assert "levelCounts(suggested)" in read_static("js", "components", "version-card.js")
    for name in ("run-list.js", "evaluate-measure.js"):
        assert "suggestionsLine(" in read_static("js", "components", name), name


def test_the_suggestions_tile_of_a_version_card_says_what_it_counts():
    # issue #1149: Models said "Suggestions made 60" while Overview and Label said 0
    card = read_static("js", "components", "version-card.js")
    assert '"ui.models.card.suggestions_help"' in card
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.models.card.suggestions_help"]


def test_the_card_of_a_version_asks_its_family_whether_it_exports():
    card = read_static("js", "components", "version-card.js")
    assert "if (exportable(card, family)) {" in card
    assert 'family?.operations?.export?.where === "worker"' in card


EXPORTING = "{approach: 'finetune', operations: {export: {where: 'worker'}}}"
EXPORTING_HEAD = "{approach: 'memory', operations: {export: {where: 'worker'}}}"
NOT_EXPORTING = "{approach: 'finetune', operations: {}}"
MATCHING = "{approach: 'matching', operations: {}}"
REGIONS = "type: 'segmentation', output: 'region_probs'"
WEIGHTS = "artefact: {kind: 'weights', files: ['weights/model.json']}"


@needs_node
@pytest.mark.parametrize(
    ("card", "family", "offered"),
    [
        (f"{{{REGIONS}, approach: 'finetune', {WEIGHTS}}}", EXPORTING, True),
        (
            f"{{{REGIONS}, approach: 'memory', artefact: {{kind: 'head', files: ['h.npz']}}}}",
            EXPORTING_HEAD,
            True,
        ),
        (f"{{{REGIONS}, approach: 'finetune', {WEIGHTS}}}", NOT_EXPORTING, False),
        (f"{{{REGIONS}, approach: 'finetune', {WEIGHTS}}}", "null", False),
        (f"{{{REGIONS}, approach: 'finetune', artefact: {{kind: 'weights', files: []}}}}", EXPORTING, False),
        (
            f"{{{REGIONS}, approach: 'matching', artefact: {{kind: 'bank', files: ['b.npz']}}}}",
            MATCHING,
            False,
        ),
        (
            f"{{type: 'segmentation', output: 'instance_masks', approach: 'finetune', {WEIGHTS}}}",
            NOT_EXPORTING,
            False,
        ),
        (
            f"{{type: 'segmentation', output: 'instance_masks', approach: 'matching', {WEIGHTS}}}",
            MATCHING,
            False,
        ),
        ("{type: 'detection', approach: 'finetune'}", "null", True),
        ("{type: 'classification', approach: 'memory', artefact: {kind: 'head'}}", "null", True),
    ],
    ids=[
        "fine-tuned-regions",
        "dense-head",
        "fine-tuned-without-export",
        "family-gone",
        "without-weights",
        "regions-by-example",
        "fine-tuned-objects",
        "objects-by-example",
        "detector",
        "memory-classes",
    ],
)
def test_export_is_offered_where_the_server_exports(card, family, offered):
    """Issue #1106: a fine-tuned U-Net version offers Export; versions that find by example still do not."""
    assert (
        node_json(("components", "version-card.js"), "exportable", f"exportable({card}, {family})") is offered
    )


@needs_node
def test_the_label_of_a_size_comes_from_the_catalogue():
    families = "[{id: 'a', variants: [{id: 'x', label: 'SAM 2.1 Hiera-T'}]}]"
    expression = (
        f"[variantLabel({families}, 'a', 'x'), variantLabel({families}, 'a', 'y'),"
        f" variantLabel({families}, 'b', 'x')]"
    )
    assert node_json(("shell", "families.js"), "variantLabel", expression) == ["SAM 2.1 Hiera-T", "", ""]


@needs_node
def test_a_network_row_gives_the_range_of_its_sizes_their_names_and_its_licence():
    expression = (
        "[networkFacts({variants: [{label: 'ViT-S/14', params_m: 22}, {label: 'ViT-B/14', params_m: 86}],"
        " licence: {code: 'Apache-2.0'}}), networkFacts({variants: [{label: 'Mean box', params_m: 0}], licence: {}})]"  # noqa: E501 (JavaScript)
    )
    both, empty = node_json(("components", "model-picker.js"), "networkFacts", expression)
    assert both.endswith("ViT-S/14, ViT-B/14 · Apache-2.0") and (
        "22" in both and "86" in both or "range" in both
    )
    assert empty == "Mean box"


@needs_node
def test_the_ways_filter_keeps_the_networks_of_one_way_and_the_radio_keys_go_round():
    names = "networksOfWay, radioMove"
    nets = "[{id: 'a', approach: 'memory'}, {id: 'b', approach: 'finetune'}, {id: 'c', approach: 'memory'}]"
    expression = (
        f"[networksOfWay({nets}, 'all').length,"
        f" networksOfWay({nets}, 'memory').map((n) => n.id), networksOfWay({nets}, 'finetune').map((n) => n.id),"  # noqa: E501 (JavaScript)
        " radioMove(5, 4, 'ArrowRight'), radioMove(5, 0, 'ArrowLeft'), radioMove(5, 2, 'End'), radioMove(5, 2, 'x')]"  # noqa: E501 (JavaScript)
    )
    every, memory, tune, wrap, back, end, other = node_json(
        ("components", "model-picker.js"), names, expression
    )
    assert (every, memory, tune) == (3, ["a", "c"], ["b"])
    assert (wrap, back, end, other) == (0, 4, 4, None)


@needs_node
def test_parameters_are_checked_against_their_schema_before_a_request_is_sent():
    spec = "{type: 'integer', minimum: 1, maximum: 200}"
    expression = (
        f"[paramProblem({spec}, '12'), paramProblem({spec}, '0'), paramProblem({spec}, '201'),"
        f" paramProblem({spec}, '1.5'), paramProblem({spec}, ''),"
        " paramProblem({type: 'integer', enum: [224, 448]}, '448'),"
        " paramProblem({type: 'integer', enum: [224, 448]}, '300'), paramProblem({type: 'boolean'}, false),"
        f" typedValue({spec}, '12'), typedValue({{type: 'boolean'}}, 1), typedValue({{type: 'string'}}, 'light')]"  # noqa: E501 (JavaScript)
    )
    result = node_json(("shell", "families.js"), "paramProblem, typedValue", expression)
    codes = [item["code"] if item else None for item in result[:8]]
    assert codes == [None, "min", "max", "whole", "required", None, "choice", None]
    assert result[8:] == [12, True, "light"]


@needs_node
def test_the_time_left_comes_from_the_epochs_done_and_never_before_the_first():
    names = "secondsLeft, bestEpoch"
    started = "2026-01-01T10:00:00+00:00"
    now = "Date.parse('2026-01-01T10:01:00+00:00')"
    expression = (
        f"[secondsLeft({{started: '{started}', history: [], params: {{epochs: 10}}}}, {now}),"
        f" secondsLeft({{started: '{started}', history: [{{epoch: 1}}, {{epoch: 2}}], params: {{epochs: 10}}}}, {now}),"  # noqa: E501 (JavaScript)
        f" secondsLeft({{started: '{started}', history: [{{epoch: 1}}], epochs: 1}}, {now}),"
        " bestEpoch([{epoch: 1, val_macro_f1: 0.5}, {epoch: 2, val_macro_f1: 0.8},"
        " {epoch: 3, val_macro_f1: 0.7}]), bestEpoch([])]"
    )
    first, second, last, best, none = node_json(("shell", "families.js"), names, expression)
    assert first is None and last is None  # no epoch yet, or no epoch left
    assert second == 240  # 30 s per epoch, 8 epochs left
    assert best == 2 and none is None


@needs_node
def test_the_chart_puts_the_first_epoch_on_the_left_the_last_on_the_right_and_high_values_up():
    box = "{width: 400, height: 150, left: 40, right: 10, top: 10, bottom: 20}"
    expression = (
        f"(() => {{ const layout = chartLayout([{{epoch: 1, value: 0}}, {{epoch: 5, value: 1}}], 5, [0, 1], {box});"  # noqa: E501 (JavaScript)
        " return [layout.points, layout.xTicks.map((tick) => tick.epoch), layout.yTicks.length,"
        " niceMax([0.34, 1.7]), niceMax([])]; })()"
    )
    points, ticks, y_ticks, top, floor = node_json(
        ("components", "run-chart.js"), "chartLayout, niceMax", expression
    )
    assert points[0]["x"] == 40 and points[1]["x"] == 390  # the plot spans the width minus the margins
    assert points[0]["y"] > points[1]["y"]  # y grows downwards: the higher value is higher on screen
    assert ticks[0] == 1 and ticks[-1] == 5 and y_ticks == 3
    assert top == 2 and floor == 0.1


@needs_node
def test_the_map50_of_a_segmentation_run_is_named_mask_ap50():
    rows = "[{epoch: 1, val_map50: 0.2}]"
    expression = (
        f"[metricOf({rows}, 'segmentation').title, metricOf({rows}, 'detection').title, metricOf({rows}).key]"
    )
    titles = node_json(("components", "run-chart.js"), "metricOf", expression)
    assert titles == ["ui.models.chart.mask_ap", "ui.models.chart.box_map", "val_map50"]


@needs_node
def test_the_chart_follows_the_measure_of_the_run_and_the_best_epoch_is_of_that_measure():
    names = "metricOf"
    expression = (
        "[metricOf([{epoch: 1, val_miou: 0.2}, {epoch: 2, val_miou: 0.4}]).key,"
        " metricOf([{epoch: 1, val_ap50: 0.2}]).key, metricOf([{epoch: 1, val_map50: 0.2}]).key,"
        " metricOf([{epoch: 1, val_macro_f1: 0.2, val_accuracy: 0.5}]).key, metricOf([]).key,"
        " metricOf(undefined).key,"
        " metricOf([{epoch: 1, val_miou: 0.2}]).title, metricOf([{epoch: 1, val_ap50: 0.2}]).best]"
    )
    keys = node_json(("components", "run-chart.js"), names, expression)
    assert keys[:6] == ["val_miou", "val_ap50", "val_map50", "val_macro_f1", "val_macro_f1", "val_macro_f1"]
    assert keys[6:] == ["ui.models.chart.miou", "ui.models.run.best_mask_ap"]
    history = "[{epoch: 1, val_miou: 0.3}, {epoch: 2, val_miou: 0.5}, {epoch: 3, val_miou: 0.4}]"
    best = node_json(
        ("shell", "families.js"),
        "bestEpoch",
        f"[bestEpoch({history}, 'val_miou'), bestEpoch({history}), bestEpoch([], 'val_miou')]",
    )
    assert best == [2, 1, None]  # without the key no row beats the first: the default is the macro-F1
    chart = read_static("js", "components", "run-chart.js")
    assert "row[metric.key]" in chart and "text: t(metric.title)" in chart
    assert "bestEpoch(history, metric.key)" in read_static("js", "components", "run-detail.js")
    assert "metricOf(run.history, run.type).key" in read_static("js", "components", "run-list.js")
    for language in ("en", "pt"):
        words = texts(language)
        for key in ("miou", "mask_ap", "box_map"):
            assert words[f"ui.models.chart.{key}"] and words[f"ui.models.run.best_{key}"]


@needs_node
def test_the_steps_are_family_size_and_parameters_for_every_type_and_a_size_is_titled_by_what_changes():
    names = "stepNumbers, splitSize"
    expression = (
        "[stepNumbers(), splitSize('SAM 2.1 Hiera-B+ + DINOv2 ViT-B/14'),"
        " splitSize('SAM 2.1 Hiera-T + DINOv2 ViT-S/14'), splitSize('ViT-S/14')]"
    )
    steps, plus, tiny, single = node_json(("components", "model-picker.js"), names, expression)
    assert steps == {"family": 1, "size": 2, "params": 3}
    assert plus == {"title": "Hiera-B+", "partner": "DINOv2 ViT-B/14"}
    assert tiny == {"title": "Hiera-T", "partner": "DINOv2 ViT-S/14"}
    assert single == {"title": "ViT-S/14", "partner": ""}
    picker = read_static("js", "components", "model-picker.js")
    assert "typeAfterKey" not in picker and "ui.models.step.type" not in picker and "onType" not in picker
    for language in ("en", "pt"):
        assert "ui.models.step.network" not in texts(language)
        assert "ui.models.train.run_empty_others.other" in texts(language)


@needs_node
def test_families_are_listed_with_the_ones_that_answer_at_once_first():
    families = (
        "[{id: 'b', approach: 'finetune'}, {id: 'a', approach: 'memory'}, {id: 'c', approach: 'memory'}]"
    )
    result = node_json(
        ("components", "model-picker.js"), "sortFamilies", f"sortFamilies({families}).map((item) => item.id)"
    )
    assert result == ["a", "c", "b"]


# ---------- Models: Versions and Compare, and Evaluate ----------


def test_the_evaluate_area_is_drawn_from_its_own_template_and_script(client):
    page = client.get("/").text
    assert '<template id="view-evaluate">' in page and 'id="evaluate-body"' in page
    router = (STATIC_DIR / "js" / "main.js").read_text(encoding="utf-8")
    assert 'evaluate: "view-evaluate"' in router and "showEvaluate(" in router


def test_a_version_becomes_current_only_after_the_person_confirmed_and_nothing_else_does_it():
    js = STATIC_DIR / "js"
    writers = [
        path.relative_to(js).as_posix()
        for path, text in scripts()
        if re.search(r"/models/\$\{[^}]+\}/current[`\"']\s*,\s*\{\s*method: \"POST\"", text)
    ]
    assert writers == ["components/version-actions.js"]  # the one place that makes a version current
    lists = (js / "components" / "version-list.js").read_text(encoding="utf-8")
    assert "confirmMakeCurrent(" in lists and lists.index("confirmMakeCurrent(") < lists.index(
        "makeCurrent(s.ctx"
    )
    for name in ("compare-panel.js", "learning-curve.js", "evaluate-measure.js", "train-panel.js"):
        assert "makeCurrent" not in (js / "components" / name).read_text(encoding="utf-8"), name
    assert "makeCurrent" not in (js / "pages" / "evaluate.js").read_text(encoding="utf-8")


def test_the_charts_and_the_matrix_have_a_table_for_the_same_numbers():
    js = STATIC_DIR / "js" / "components"
    assert "ui.models.chart.table" in (js / "learning-curve.js").read_text(encoding="utf-8")
    matrix = (js / "evaluate-measure.js").read_text(encoding="utf-8")
    assert 'el("table", { class: "table matrix" }' in matrix and 'scope: "row"' in matrix
    assert "ui.evaluate.matrix.missing" in matrix  # an old version that kept no matrix says so


def test_an_anomaly_measure_with_not_enough_data_has_no_class_list_and_says_both_counts():
    code = (STATIC_DIR / "js" / "components" / "evaluate-measure.js").read_text(encoding="utf-8")
    anomaly = code.index("Array.isArray(measure.classes)")
    assert anomaly < code.index(
        "measure.classes.filter"
    )  # the anomaly measure is answered before the class list
    assert "ui.models.versions.not_enough_anomaly" in code[anomaly : code.index("measure.classes.filter")]


def test_an_anomaly_measure_shows_the_auroc_before_any_score_of_a_classification_is_read():
    code = (STATIC_DIR / "js" / "components" / "evaluate-measure.js").read_text(encoding="utf-8")
    auroc = code.index("if (measure.auroc)")
    assert auroc < code.index(
        'tile(t("ui.evaluate.macro"), "macro_f1")'
    )  # macro-F1 is not in an anomaly measure
    assert "measureTiles(card)" in code[auroc : auroc + 400]


def test_a_model_export_without_the_onnx_package_shows_the_server_message_under_the_field():
    code = (STATIC_DIR / "js" / "components" / "version-actions.js").read_text(encoding="utf-8")
    assert "/export" in code and "errorText(failure)" in code and "quiet: true" in code
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        text = texts["error.export_not_installed"]
        assert "README" in text and "pip" not in text  # the guide, never a command to run
        assert "{python}" not in text and "{missing}" in text


def test_a_model_export_says_where_the_files_went_and_shows_that_it_is_working():
    """Issue #1189: the dialog shows a status while the job runs, and the message names the folder."""
    code = (STATIC_DIR / "js" / "components" / "version-actions.js").read_text(encoding="utf-8")
    assert (
        'role: "status"' in code
        and "ui.models.export.checking" in code
        and "ui.models.export.working" in code
    )
    assert "ended.result?.folder" in code and "ui.models.export.checked" in code
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert "{folder}" in texts["ui.models.export.done"] and "model.onnx" in texts["ui.models.export.done"]
        assert "{model}" in texts["ui.models.export.working"]


@needs_node
def test_a_number_is_written_with_its_interval_and_a_missing_one_with_a_dash():
    expression = (
        "[rangeText({value: 0.9123, low: 0.8601, high: 0.9402}), rangeText(null), signedRange({value: 0.04, low: -0.01, high: 0.07}),"  # noqa: E501 (JavaScript)
        " measureStatus({status: 'measured'}), measureStatus(undefined), classesBelowFloor([{class: 'a', n: 4}, {class: 'b', n: 12}], 10)]"  # noqa: E501 (JavaScript)
    )
    names = "rangeText, signedRange, measureStatus, classesBelowFloor"
    ranged, dash, signed, status, none, below = node_json(("shell", "measure.js"), names, expression)
    assert ranged == "0.91 (0.86–0.94)" and dash == "–"
    assert signed == "+0.04 (−0.01 / +0.07)"
    assert status == "measured" and none == "none" and below == ["a"]


@needs_node
def test_images_kept_but_none_scored_is_told_apart_from_no_images_kept():
    expression = (
        "[isUnscored({status: 'none', n: {images: 2, pixels: 0}}), isUnscored({status: 'none'}),"
        " isUnscored({status: 'none', n: {images: 0}}), isUnscored({status: 'measured', n: {images: 2}})]"
    )
    assert node_json(("shell", "measure.js"), "isUnscored", expression) == [True, False, False, False]


def test_evaluate_of_regions_does_not_ask_to_keep_images_when_some_are_kept_but_not_scored():
    masks = read_static("js", "components", "evaluate-masks.js")
    assert "isUnscored(measure)" in masks and "ui.evaluate.mask.unscored" in masks
    assert "ui.models.maskrun.unscored" in read_static("js", "components", "run-detail.js")
    assert "ui.evaluate.mask.model_unscored" in read_static("js", "pages", "evaluate.js")


def test_the_measure_of_a_segmentation_version_offers_to_measure_again_when_the_reference_changed():
    masks = read_static("js", "components", "evaluate-masks.js")
    assert "referenceLeft(measure, reference)" in masks and "ui.evaluate.box.measure_again" in masks
    page = read_static("js", "pages", "evaluate.js")
    assert page.count("measureAgain({ base: data.base") == 2 and "reference: data.reference?.total" in page


@needs_node
def test_the_table_per_class_of_a_segmentation_version_has_no_words_of_boxes():
    regions, masks = node_json(
        ("components", "evaluate-masks.js"), "classWords", "[classWords(true), classWords(false)]"
    )
    assert regions == {
        "caption": "ui.evaluate.mask.classes_caption_regions",
        "short": "ui.evaluate.mask.row_short_regions",
    }
    assert masks["caption"] == "ui.evaluate.mask.classes_caption_masks"
    texts = {
        language: json.loads(
            (STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for language in ("en", "pt")
    }
    assert "boxes" not in texts["en"]["ui.evaluate.mask.row_short_masks"]
    assert "AP50" not in texts["en"]["ui.evaluate.mask.classes_caption_regions"]
    assert "boxes" not in texts["en"]["ui.evaluate.mask.classes_caption_masks"]
    assert "ui.evaluate.box.classes_caption" not in read_static("js", "components", "evaluate-masks.js")
    assert "ui.evaluate.box.row_short" not in read_static("js", "components", "evaluate-masks.js")


def test_the_curve_name_and_the_counted_sentences_have_a_singular_form():
    """One version is "1 version", not "1 versions" (#1213)."""
    for lang in ("en", "pt"):
        texts_lang = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for key in ("ui.evaluate.curve.summary", "ui.projects.tile_meta", "ui.label.progress.text"):
            assert key not in texts_lang and f"{key}.one" in texts_lang and f"{key}.other" in texts_lang, key
        assert "versions" not in texts_lang["ui.evaluate.curve.summary.one"].replace("{count}", "")
        assert "ões" not in texts_lang["ui.evaluate.curve.summary.one"]


@needs_node
def test_the_learning_curve_uses_only_measured_versions_ordered_by_examples_per_class():
    cards = (
        "[{number: 1, support: {n: 120, per_class: {a: 60, b: 60}}, measure: {status: 'measured', macro_f1: {value: 0.6, low: 0.5, high: 0.7}}},"  # noqa: E501 (JavaScript)
        " {number: 2, support: {n: 40, per_class: {a: 20, b: 20}}, measure: {status: 'measured', macro_f1: {value: 0.4, low: 0.3, high: 0.5}}},"  # noqa: E501 (JavaScript)
        " {number: 3, support: {n: 40, per_class: {a: 20, b: 20}}, measure: {status: 'not_enough_data'}},"
        " {number: 4, support: {n: 10, per_class: {a: 5, b: 5}}}]"
    )
    expression = f"[curvePoints({cards}, 1).map((point) => [point.number, point.x, point.current]), examplesPerClass({{support: {{n: 0, per_class: {{}}}}}})]"  # noqa: E501 (JavaScript)
    points, empty = node_json(("shell", "measure.js"), "curvePoints, examplesPerClass", expression)  # noqa: E501
    assert points == [[2, 20, False], [1, 60, True]]
    assert empty == 0


@needs_node
def test_the_learning_curve_of_an_anomaly_version_is_its_image_auroc():
    auroc = "{value: 0.9, low: 0.8, high: 1}"
    support = "{n: 10, per_class: {a: 8, b: 2}}"
    cards = f"[{{number: 1, support: {support}, measure: {{status: 'measured', primary: 'auroc', auroc: {auroc}}}}}]"  # noqa: E501 (JavaScript)
    expression = f"curvePoints({cards}, 1).map((point) => [point.number, point.value, point.low, point.high])"
    points = node_json(("shell", "measure.js"), "curvePoints", expression)
    assert points == [[1, 0.9, 0.8, 1]]  # not NaN: the measure of the type has no macro_f1
    curve = read_static("js", "components", "learning-curve.js")
    assert 'metric: "ui.models.compare.auroc"' in curve and "ui.evaluate.curve.anomaly_title" in curve
    assert "project.type === ANOMALY ? ANOMALY_CURVE" in read_static("js", "pages", "evaluate.js")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "AUROC" in texts["ui.evaluate.curve.anomaly_title"]


@needs_node
def test_the_confusion_matrix_rows_add_up_and_empty_rows_have_no_share():
    confusion = "{classes: ['a', 'b', 'c'], counts: [[18, 2, 0], [1, 14, 0], [0, 0, 0]]}"
    expression = f"confusionRows({confusion}).map((row) => [row.truth, row.total, row.cells.map((cell) => [cell.count, cell.share, cell.right])])"  # noqa: E501 (JavaScript)
    rows = node_json(("shell", "measure.js"), "confusionRows", expression)  # noqa: E501
    assert [row[1] for row in rows] == [20, 15, 0]
    assert rows[0][2][0] == [18, 0.9, True] and rows[0][2][1] == [2, 0.1, False]
    assert rows[2][2] == [[0, 0, False], [0, 0, False], [0, 0, True]]


@needs_node
def test_the_curve_layout_puts_more_examples_to_the_right_and_a_single_point_in_the_middle():
    points = "[{x: 20, value: 0.4, low: 0.3, high: 0.5}, {x: 60, value: 0.6, low: 0.5, high: 0.7}]"
    box = "{width: 560, height: 220, left: 40, right: 16, top: 12, bottom: 30}"
    expression = (
        f"[curveLayout({points}, {box}), curveLayout([{{x: 5, value: 0.5, low: 0.4, high: 0.6}}], {box})]"  # noqa: E501
    )
    two, one = node_json(("components", "learning-curve.js"), "curveLayout", expression)
    # the axis runs from 19 to 61 examples (half a step of room each side): the points sit inside the plot
    assert two["points"][0]["px"] == 52 and two["points"][1]["px"] == 532
    assert two["points"][0]["py"] > two["points"][1]["py"]  # a higher macro-F1 is higher on screen
    assert two["series"][0]["band"] != "" and one["series"][0]["band"] == ""  # a band needs two points
    assert one["points"][0]["px"] == 40 + (560 - 40 - 16) / 2


@needs_node
def test_the_curve_of_one_version_runs_from_zero_with_round_ticks():
    # issue #1154: one version at 120 examples per class had the ticks 119, 120 and 121
    box = "{width: 560, height: 220, left: 40, right: 16, top: 12, bottom: 30}"
    expression = (
        f"[curveLayout([{{number: 1, x: 120, value: 1, low: 0.92, high: 1}}], {box}),"
        " [0.3, 1, 1.83, 7, 20, 40, 41].map(roundStep)]"
    )
    layout, steps = node_json(("components", "learning-curve.js"), "curveLayout, roundStep", expression)
    assert [tick["value"] for tick in layout["xTicks"]] == [0, 50, 100, 150, 200]
    assert layout["points"][0]["px"] == 40 + (560 - 40 - 16) / 2  # 120 sits in the middle of 0 to 240
    assert steps == [1, 1, 2, 10, 20, 50, 50]


@needs_node
def test_evaluate_says_how_many_likely_answers_are_right_and_suggests_one_next_step():
    # issue #1154: "1,00 delas estão certas" read a share as a count, and the page ended with no next step
    expression = (
        "[likelyParams({n: 58, share: 0.97, accuracy: 1}, 2),"
        " likelyParams({n: 200, share: 0.5, accuracy: 0.995}, 0),"
        " [['not_enough_data', 1, 1, 0], ['none', 1, 1, 0], ['measured', 2, 1, 2], ['measured', 1, null, 1],"
        " ['unscored', 1, 1, 1], ['measured', 1, 1, 1], ['measured', 2, 2, 2]]"
        ".map(([status, shown, current, measured]) => evaluateNext({status, shown, current, measured}))]"
    )
    perfect, almost, steps = node_json(
        ("components", "evaluate-measure.js"), "evaluateNext, likelyParams", expression
    )
    assert perfect == {"n": "58", "share": "97%", "right": "58", "accuracy": "100%", "dont": "2"}
    assert (almost["right"], almost["accuracy"]) == ("199", "99%")  # rounded down: never 100% with a mistake
    assert steps == ["reserve", "reserve", "current", "current", "label", "label", "compare"]
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        likely = texts["ui.evaluate.measure.likely"]
        assert "{right}" in likely and "{accuracy}" in likely
        assert not texts["ui.evaluate.curve.axis"].startswith("x:")
    evaluate = read_static("js", "pages", "evaluate.js")
    assert "nextHost" in evaluate and "drawNext(project, card, data.current, cards)" in evaluate


@needs_node
def test_the_curve_of_two_close_versions_has_whole_examples_and_points_inside_the_plot():
    points = (
        "[{number: 1, family: 'dino', familyName: 'DINOv2', x: 10.8, value: 0.7, low: 0.6, high: 0.8},"  # noqa: E501 (JavaScript)
        " {number: 2, family: 'ft', familyName: 'Fine-tune', x: 11.2, value: 0.75, low: 0.65, high: 0.85}]"  # noqa: E501 (JavaScript)
    )
    box = "{width: 560, height: 240, left: 40, right: 16, top: 16, bottom: 28}"
    layout = node_json(("components", "learning-curve.js"), "curveLayout", f"curveLayout({points}, {box})")
    assert [tick["value"] for tick in layout["xTicks"]] == [10, 11, 12]  # no 10.8 or 11.2 on the axis
    assert all(40 < point["px"] < 544 for point in layout["points"])  # neither point sits on the edge


# ---------- Class colour: the continuous picker ----------

COMPONENTS = STATIC_DIR / "js" / "components"


def color_math(expression):
    """Evaluate an expression with the functions of ``color-math.js`` in Node.

    Args:
        expression: the JavaScript expression whose value (as JSON) is returned.

    Returns:
        The value of the expression.
    """
    return node_json(
        ("components", "color-math.js"), "clamp, isHex, hexToHsv, hsvToHex, areaKey, hueKey", expression
    )


@needs_node
def test_hex_and_hsv_convert_both_ways_for_the_corners_of_the_space():
    assert color_math("[hsvToHex(0, 100, 100), hsvToHex(120, 100, 100), hsvToHex(240, 100, 100)]") == [
        "#ff0000",
        "#00ff00",
        "#0000ff",
    ]
    assert color_math(
        "[hsvToHex(0, 0, 100), hsvToHex(200, 50, 0), hsvToHex(360, 100, 100), hsvToHex(-120, 100, 100)]"
    ) == [
        "#ffffff",
        "#000000",
        "#ff0000",
        "#0000ff",
    ]
    assert color_math('hexToHsv("#ff8000")') == {"h": pytest.approx(30.1, abs=0.1), "s": 100, "v": 100}
    assert color_math('hexToHsv("#000000")') == {"h": 0, "s": 0, "v": 0}


@needs_node
def test_every_colour_survives_a_round_trip_through_hsv():
    expression = (
        "(() => { const bad = []; for (let r = 0; r < 256; r += 5) for (let g = 0; g < 256; g += 5)"
        " for (let b = 0; b < 256; b += 5) {"
        " const hex = '#' + [r, g, b].map((n) => n.toString(16).padStart(2, '0')).join('');"
        " const { h, s, v } = hexToHsv(hex); if (hsvToHex(h, s, v) !== hex) bad.push(hex); } return bad; })()"
    )
    assert color_math(expression) == []


@needs_node
def test_the_keys_move_the_handles_and_stop_at_the_ends():
    expression = (
        '[areaKey("ArrowRight", false, {s: 50, v: 50}), areaKey("ArrowUp", true, {s: 50, v: 95}),'
        ' areaKey("ArrowLeft", false, {s: 0, v: 5}), areaKey("End", false, {s: 3, v: 3}),'
        ' areaKey("a", false, {s: 1, v: 1}),'
        ' hueKey("ArrowRight", false, 359.6), hueKey("ArrowLeft", true, 4), hueKey("Home", false, 90),'
        ' hueKey("PageUp", false, 100), hueKey("x", false, 1), isHex("#a1B2c3"), isHex("#a1b2c"),'
        ' isHex("#a1b2c3" + String.fromCharCode(10)),'
        " clamp(5, 0, 3)]"
    )
    assert color_math(expression) == [
        {"s": 51, "v": 50},
        {"s": 50, "v": 100},
        {"s": 0, "v": 5},
        {"s": 100, "v": 3},
        None,
        360,
        0,
        0,
        110,
        None,
        True,
        False,
        False,
        3,
    ]


def test_the_dialog_offers_the_palette_first_and_the_picker_behind_more_colours():
    script = (COMPONENTS / "color-dialog.js").read_text(encoding="utf-8")
    assert "createColorPicker" in script and "paletteColors()" in script
    assert '"aria-expanded"' in script and '"aria-controls": "color-picker"' in script
    assert script.index("group,") < script.index("picker.element,") < script.index('for: "color-hex"')
    assert "picker.set(" in script  # the palette and the hex field move the handles


def test_every_palette_swatch_has_a_colour_name_in_both_languages_and_the_dialog_layout_is_fixed():
    """Name first, hex as detail (#1208); the label sits on its own line (#1205); Esc keeps focus (#1207)."""
    script = (COMPONENTS / "color-dialog.js").read_text(encoding="utf-8")
    assert "ui.color.name.${index + 1}" in script
    for lang in ("en", "pt"):
        texts_lang = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        names = [texts_lang[f"ui.color.name.{n}"] for n in range(1, 13)]
        assert len(set(names)) == 12 and "" not in names
    css = (STATIC_DIR / "css" / "projects.css").read_text(encoding="utf-8")
    assert ".color-dialog .field-label { display: block; }" in css
    panel = (COMPONENTS / "class-panel.js").read_text(encoding="utf-8")
    pick = panel[panel.index("async function pickNewColor") :]
    pick = pick[: pick.index("\n}\n")]
    assert pick.index('value.trim() === ""') > pick.index(
        "color !== null"
    )  # only after a colour, and only if empty


def test_both_places_that_choose_a_class_colour_use_the_one_dialog():
    panel = (COMPONENTS / "class-panel.js").read_text(encoding="utf-8")
    assert panel.count("chooseColor(") == 2  # the new-class form and Settings > classes


def test_the_handles_are_labelled_sliders_with_a_spoken_value_and_keys():
    script = (COMPONENTS / "color-picker.js").read_text(encoding="utf-8")
    assert script.count('role: "slider"') == 2 and script.count("tabindex") == 2
    for key in ("ui.color.area", "ui.color.hue", "ui.color.area_value", "ui.color.hue_value"):
        assert f't("{key}"' in script
    assert "pointerdown" in script and "setPointerCapture" in script and "touch-action" not in script


def test_the_picker_styles_keep_a_ring_that_shows_on_any_colour_and_a_touch_size():
    css = (STATIC_DIR / "css" / "projects.css").read_text(encoding="utf-8")
    handle = re.search(r"\.picker-handle \{([^}]*)\}", css)
    assert handle is not None
    # the swatch ring of the colour system: a surface halo and the text colour (see test_contrast)
    assert "var(--surface)" in handle.group(1) and "var(--text)" in handle.group(1)
    assert "touch-action: none" in css and "var(--hit-min)" in css
    assert ".picker-area:focus-visible" in css


def test_script_focused_headings_draw_no_ring_and_the_keyboard_ring_is_focus_visible_only():
    sheets = {path.name: path.read_text(encoding="utf-8") for path in (STATIC_DIR / "css").glob("*.css")}
    app = sheets["app.css"]
    assert 'h1[tabindex="-1"]:focus, h2[tabindex="-1"]:focus, .page:focus' in app
    assert ".page:focus { outline: none; box-shadow: none; }" in app
    assert ":focus:not(:focus-visible) { outline: none; }" in app
    assert ":focus-visible { outline: 2px solid var(--focus-outer)" in app
    assert "h1:focus-visible" not in app
    # no plain :focus rule may draw a ring (a mouse click or a script focus would then show a box)
    for name, css in sheets.items():
        for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
            if re.search(r":focus(?![-\w(])", selector) and ":focus-visible" not in selector:
                assert not re.search(r"\b(outline|box-shadow)\s*:(?!\s*none)", body), (name, selector)


@needs_node
def test_the_learning_curve_draws_one_line_per_family_with_points_of_the_same_examples_side_by_side():
    points = (
        "[{number: 1, family: 'ft', familyName: 'Fine-tuning', x: 10.7, value: 0.22, low: 0.1, high: 0.3},"  # noqa: E501 (JavaScript)
        " {number: 2, family: 'mem', familyName: 'Memory', x: 10.3, value: 0.55, low: 0.5, high: 0.6},"  # noqa: E501 (JavaScript)
        " {number: 3, family: 'mem', familyName: 'Memory', x: 20, value: 0.6, low: 0.5, high: 0.7},"  # noqa: E501 (JavaScript)
        " {number: 4, family: 'ft', familyName: 'Fine-tuning', x: 20, value: 0.7, low: 0.6, high: 0.8}]"  # noqa: E501 (JavaScript)
    )
    box = "{width: 1000, height: 240, left: 40, right: 16, top: 16, bottom: 28}"
    expression = (
        f"(() => {{ const layout = curveLayout({points}, {box}); return ["  # noqa: E501 (JavaScript)
        f"curveSeries({points}).map((item) => [item.family, item.name, item.tone, item.shape]), "
        "layout.series.map((item) => [item.family, item.points.map((point) => point.number), item.band !== '']), "  # noqa: E501 (JavaScript)
        "layout.points.map((point) => [point.number, Math.round(point.px * 10) / 10]), "
        "layout.xTicks.map((tick) => [tick.value, Math.round(tick.x * 10) / 10]) ]; })()"
    )
    families, lines, placed, ticks = node_json(
        ("components", "learning-curve.js"), "curveLayout, curveSeries", expression
    )
    # one colour per family, in the order of the first version of each
    assert families == [["ft", "Fine-tuning", 0, "circle"], ["mem", "Memory", 1, "circle"]]
    # each family joins its own versions only
    assert lines == [["ft", [1, 4], True], ["mem", [2, 3], True]]
    by_number = dict((number, px) for number, px in placed)
    # the same examples: fine-tuning on the left, memory on the right
    assert by_number[4] == 899.3 and by_number[3] == 911.3
    assert by_number[2] == 142.3 and by_number[1] == 173.7
    # whole numbers of examples on the axis (every 2), none past the right edge of the range
    assert ticks == [[10, 118.7], [12, 276], [14, 433.3], [16, 590.7], [18, 748], [20, 905.3]]


def test_deleting_a_project_shows_what_goes_and_asks_for_the_name():
    dialog = read_static("js", "components", "project-dialogs.js")
    assert "/impact`" in dialog and "impactList(impact)" in dialog
    assert "ui.project.delete_type" in dialog and "!matches()" in dialog


@needs_node
def test_the_name_and_description_rules_are_the_servers_rules():
    names = "nameProblem, descriptionProblem, isBlankPath"
    expression = (
        '[nameProblem(" \t "), nameProblem("a".repeat(80)), nameProblem("ç".repeat(81)),'
        ' descriptionProblem("x".repeat(500)), descriptionProblem("x".repeat(501)),'
        ' isBlankPath("  "), isBlankPath(" /tmp ")]'
    )
    empty, longest, too_long, description_ok, description_long, blank, typed = node_json(
        ("shell", "field-rules.js"), names, expression
    )
    assert empty == {"code": "name_empty", "params": {}}
    assert longest is None
    assert too_long == {"code": "name_too_long", "params": {"length": 81, "max": 80}}
    assert description_ok is None
    assert description_long == {"code": "name_too_long", "params": {"length": 501, "max": 500}}
    assert blank is True and typed is False


def test_the_forms_disable_the_button_while_a_field_is_wrong_and_check_consent_before_training():
    dialogs = read_static("js", "components", "project-dialogs.js")
    assert "watchFields" in dialogs and "nameProblem" in dialogs and "descriptionProblem" in dialogs
    export = read_static("js", "components", "export-dialog.js")
    assert (
        "isBlankPath(s.folder.value)" in export and "disabled = blank" not in export
    )  # the Start button stays enabled
    train = read_static("js", "components", "train-panel.js")
    assert "!agreed && weights && !weights.cached" in train
    assert 'askConsent(weights, "ui.models.train.consent_accept", variantLabel(' in train


def test_a_delete_is_refused_up_front_with_the_reason_in_words_while_a_job_uses_the_project():
    impact = read_static("js", "components", "delete-impact.js")
    assert "export function busyText(impact)" in impact and "reasonText(impact.busy)" in impact
    tasks = read_static("js", "components", "task-dialogs.js")
    assert "text: busyText(impact)" in tasks and 'querySelector(".btn-danger").disabled = true' in tasks
    project = read_static("js", "components", "project-dialogs.js")
    assert "Boolean(impact.busy) || !matches()" in project


def test_a_version_without_the_list_of_its_training_images_says_so_on_its_card():
    card = read_static("js", "components", "version-card.js")
    assert "card.support_missing === null" in card and "ui.models.card.examples_unknown" in card


def test_the_learn_result_line_describes_the_current_version_not_the_newest():
    panel = read_static("js", "components", "learn-panel.js")
    assert "card.number === s.info?.current" in panel and "resultLine(shown)" in panel
    assert "resultLine(newest)" not in panel


def test_once_a_model_exists_the_learn_button_says_it_learns_again_and_which_version_it_makes():
    panel = read_static("js", "components", "learn-panel.js")
    assert 't("ui.learn.button_again", { model: newest.number + 1 })' in panel
    assert (
        "LEARN_AGAIN_FROM" not in panel
    )  # the line shows after the first version, not only after five examples
    texts_en = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert texts_en["ui.learn.button_again"] == "Learn again (m{model})"
    assert "replaces the suggestions of the images nobody labeled" in texts_en["ui.learn.again.replaces"]
    assert "labels are never changed" in texts_en["ui.learn.again.replaces"].lower()
    assert "make m{next} current" in texts_en["ui.learn.again.keeps"]


def test_a_finished_learning_links_to_its_version_and_models_opens_it_in_versions():
    panel = read_static("js", "components", "learn-panel.js")
    assert 'actionLabel: t("ui.learn.see_version"' in panel and "s.onOpenVersion(number)" in panel
    assert 'writeSetting(`models_tab_${s.projectId}`, "versions")' in panel
    assert "onOpenVersion: (number) => ctx.openVersion(number)" in read_static(
        "js", "components", "train-panel.js"
    )


def test_a_version_is_deleted_from_its_card_and_its_row_menu_after_reading_what_goes():
    actions = read_static("js", "components", "version-actions.js")
    assert "/models/${number}/impact" in actions and 'method: "DELETE"' in actions
    assert "impact.current" in actions and "busyText(impact)" in actions  # refused up front, in words
    assert '.btn-danger").disabled = true' in actions
    assert "actions.remove(card.number)" in read_static("js", "components", "version-card.js")
    listing = read_static("js", "components", "version-list.js")
    assert "createMenu" in listing and "remove: (number) => deleteVersionDialog(ctx, number)" in listing


def test_a_run_log_names_a_deleted_version_instead_of_linking_it():
    detail = read_static("js", "components", "run-detail.js")
    assert "onOpenModel && hasModel(run.model)" in detail and "ui.models.run.version_deleted" in detail
    assert "hasVersion: (number) => info.models.some" in read_static("js", "pages", "models.js")


def test_models_and_evaluate_of_a_type_without_models_show_a_calm_notice_with_links_not_an_error():
    notice = read_static("js", "components", "type-soon.js")
    assert 'TYPE_NOT_AVAILABLE = "type_not_available"' in notice
    assert 'projectHref(projectId, "label")' in notice and 'projectHref(projectId, "data")' in notice
    assert "notice-danger" not in notice and "go_projects" not in notice
    assert 'class: "empty type-soon-state"' in notice and 'class: "btn btn-primary"' in notice
    assert "t(TITLE[page])" in notice
    for page in ("models.js", "evaluate.js"):
        source = read_static("js", "pages", page)
        assert "if (isTypeSoon(error))" in source and 'drawTypeSoon(shown.id, "' in source
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert {"ui.type_soon.text", "ui.next.open_label", "ui.type_soon.data"} <= set(texts)
        assert {"ui.type_soon.title.models", "ui.type_soon.title.evaluate"} <= set(texts)
        said = " ".join(value for key, value in texts.items() if key.startswith("ui.type_soon.")).lower()
        assert not {"future", "release", "versão", "futura", "yet", "ainda", "boxes", "caixas"} & set(
            said.replace(".", " ").split()
        )


def test_models_and_evaluate_check_the_families_before_they_call_the_models_route_of_a_type():
    for page in ("models.js", "evaluate.js"):
        source = read_static("js", "pages", page)
        check = source.index("learnsKind(families, project.type)")
        load = source.index("(project, families);")
        assert check < load, "the models route is read only after the family check"
        assert 'api("/api/families"' in source and 'drawTypeSoon(shown.id, "' in source


def test_compare_does_not_send_the_same_pair_twice_in_a_row():
    panel = read_static("js", "components", "compare-panel.js")
    assert "if (key === s.asked)" in panel
    assert panel.index("s.asked = key;") < panel.index("/models/compare?a=")


def test_compare_draws_segmentation_versions_by_mask_map50_and_miou_in_both_languages():
    assert "SHAPE_TYPES.has(ctx.project.type) ? [] : [compare.element]" not in read_static(
        "js", "components", "version-list.js"
    )
    assert "if (!shapes) {  // two versions" not in read_static("js", "components", "version-card.js")
    panel = read_static("js", "components", "compare-panel.js")
    assert "mask_map50:" in panel and "miou:" in panel and "result.primary in MEASURES" in panel
    keys = {
        f"ui.models.compare.{name}"
        for name in ("intro_segmentation", "metric_mask_ap", "metric_miou", "blocked_masks", "few_masks")
    } | {"ui.reason.different_output", "ui.models.compare.sentence_miou", "ui.models.compare.short_regions"}
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert keys <= set(texts)
        for name in ("difference_masks", "difference_miou", "n_masks_note", "n_pixels_note"):
            assert f"ui.models.compare.{name}" in texts
    assert "{boxes}" not in texts["ui.models.compare.n_boxes_note"]


def test_the_reasons_a_comparison_is_refused_have_a_sentence_in_both_languages():
    reasons = {"ui.reason.no_common_reference", "ui.reason.answers_not_kept"}
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert reasons <= set(texts)
        assert "_" not in texts["ui.reason.no_common_reference"]


def test_compare_with_is_disabled_with_its_reason_until_there_are_two_versions():
    card = read_static("js", "components", "version-card.js")
    assert "disabled: !canCompare" in card and "ui.models.compare.needs_two" in card
    assert '"aria-describedby": canCompare ? null : reasonId' in card
    assert "canCompare: cards.length >= 2" in read_static("js", "components", "version-list.js")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "ui.models.compare.needs_two" in texts


def test_learn_again_in_train_is_primary_and_disabled_with_its_reason_when_no_family_can_be_used():
    train = read_static("js", "components", "train-panel.js")
    panel = read_static("js", "components", "learn-panel.js")
    assert 's.picker.family() === null ? t("ui.models.picker.none_usable") : ""' in train
    assert "primary: true" in train and "compact: true" in train
    assert train.index("s.memoryHost, s.boxAuto.element, el(") < train.index("s.start, s.learn.button")
    assert 'primary ? "btn-primary" : "btn-secondary"' in panel and 'choice !== ""' in panel
    assert "ui.retry" in panel and "ui.learn.failure.details" in panel
    assert "notice notice-danger" in panel


def test_versions_have_one_make_current_per_card_and_delete_in_a_menu_next_to_the_title():
    rows = read_static("js", "components", "version-list.js")
    card = read_static("js", "components", "version-card.js")
    assert 'class: "btn btn-secondary btn-sm", text: t("ui.models.versions.make_current")' not in rows
    assert 'label: t("ui.models.versions.make_current")' in rows and 'class: "versions-line"' in rows
    assert "createMenu(" in card and 'class: "btn btn-secondary", onclick: () => actions.remove' not in card


def test_data_shows_no_lagging_counts_while_an_import_runs():
    library = read_data_page()
    assert "const importing = s.session !== null;" in library
    assert (
        't("ui.data.context.importing")' in library
        and 'importing ? "" : formatNumber(s.tasks.length)' in library
    )


def test_a_type_of_boxes_opens_the_box_editor_with_its_three_tabs():
    page = read_static("js", "pages", "label.js")
    assert 'export const BOX_TYPES = new Set(["detection"]);' in read_static("js", "shell", "types.js")
    assert "mountBoxes(root, project, signal, scope, restart)" in page
    screen = read_box_screen()
    ids = re.findall(
        r'\{ id: "([a-z]+)", label: "ui\.(?:label\.classes|boxes\.shapes\.tab|label\.tab\.info)"', screen
    )
    assert ids == ["classes", "shapes", "info"]
    assert 'canvas.layer("labels")' in screen  # boxes live in the labels layer, so zoom and pan move them


def test_the_box_screen_registers_every_shortcut_of_the_design():
    screen = read_box_screen()
    described = set(re.findall(r'(?:t|say)\("ui\.boxes\.keys\.([a-z_]+)"\)', screen))
    assert described == {
        "select",
        "box",
        "hide_all",
        "class",
        "add",
        "nudge",
        "resize",
        "walk",
        "delete",
        "redo",
        "escape",
        "fill",
        "type",
        "not_here",
        "complete",
        "review_accept",
        "review_correct",
        "review_reject",
        "review_accept_all",
        "threshold",
        "threshold_more",
        "confirm",
    }
    catalog = read_static("js", "shell", "key-catalog.js")
    for code in ("KeyV", "KeyB", "KeyO", "KeyT", "KeyN", "Delete", "KeyZ"):
        assert f'"{code}"' in catalog, code
    assert '"Escape"' in screen
    # held keys: Space pans and H hides the boxes while they are down
    assert 'event.code === "Space"' in screen and 'keyIs("box.hide", event)' in screen
    assert "registerScopedHotkeys(" in screen


def test_the_segmentation_screen_reviews_masks_with_a_bar_that_needs_real_scores():
    screen = read_box_screen()
    assert "shaped ? createMaskReview : createBoxReview" in screen
    assert "shaped ? createMaskThreshold : createBoxThreshold" in screen
    review = read_shapes_group("review")
    assert "provides_scores === true" in review and "/suggestions/${id}/review" in review
    assert '"correct"' in review and "accepted_all" in review and "batch: true" in review
    bar = read_static("js", "components", "shapes", "mask-threshold.js")
    assert "s.line.hidden = !s.scored" in bar and "ui.maskreview.no_scores" in bar and 'type: "range"' in bar


@needs_node
def test_the_pixels_of_a_suggestion_are_corrected_on_the_grid_and_sent_at_the_size_of_the_image():
    """Issue #808: the brush works on the grid of the suggestion; the answer has the size of the image."""
    expression = (
        "(() => {"
        " const grid = {width: 4, height: 2};"
        " const set = Uint8Array.from([1, 1, 0, 0, 1, 1, 0, 0]);"
        " const same = rescaleSet(set, grid, grid);"
        " const twice = rescaleSet(set, grid, {width: 8, height: 4});"
        " const painted = Uint8Array.from(set); painted[3] = 1;"
        " const history = [];"
        " for (let step = 0; step < STROKES_MAX + 5; step += 1) { remember(history, set); }"
        " return {same: Array.from(same), same_is_a_copy: same !== set, twice: Array.from(twice),"
        " any: [anySet(set), anySet(new Uint8Array(4))],"
        " differs: [differs(set, painted), differs(set, same), differs(set, new Uint8Array(2))],"
        " rgba: Array.from(rgbaOfSet(Uint8Array.from([1, 0]))), kept: history.length}; })()"
    )
    names = "rescaleSet, anySet, differs, rgbaOfSet, remember, STROKES_MAX"
    fixed = node_json(("components", "shapes", "mask-fix-pixels.js"), names, expression)
    assert fixed["same"] == [1, 1, 0, 0, 1, 1, 0, 0] and fixed["same_is_a_copy"] is True
    # a larger copy keeps the shape: the left half stays set, the right half stays unset
    assert len(fixed["twice"]) == 32
    assert fixed["twice"][:4] == [1, 1, 1, 1] and fixed["twice"][4:8] == [0, 0, 0, 0]
    assert fixed["any"] == [True, False] and fixed["differs"] == [True, False, True]
    assert fixed["rgba"] == [255, 255, 255, 255, 0, 0, 0, 255]  # white where set, black elsewhere, opaque
    assert fixed["kept"] == 30  # Ctrl+Z reaches back this many strokes
    # the brush paints with 1 and the eraser with 0 through the same function
    stamp = "stampSegment(%s, {width: 4, height: 2}, %s, %s, %s)"
    grid = node_json(
        ("components", "shapes", "mask-pixels.js"),
        "stampSegment",
        "(() => { const set = Uint8Array.from([1, 1, 0, 0, 1, 1, 0, 0]);"
        " const painted = Uint8Array.from(set); "
        + stamp
        % ("painted", "[3.5, 0.5]", "[3.5, 0.5]", "0.5")
        + ";"
        " const erased = Uint8Array.from(set); "
        + stamp
        % ("erased", "[0.5, 0.5]", "[1.5, 1.5]", "1, 0")
        + ";"
        " return [Array.from(painted), Array.from(erased)]; })()",
    )
    assert grid == [[1, 1, 0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]]


@needs_node
def test_a_crumb_of_a_suggestion_is_not_an_object_but_pixels_the_person_painted_are():
    """Issue #944: the guard of the browser says what the server says (``specks_of``)."""
    expression = (
        "(() => { const given = new Uint8Array(2000).fill(0); given.fill(1, 0, 1500);"
        " const crumb = new Uint8Array(2000); crumb.fill(1, 0, 1);"
        " const piece = new Uint8Array(2000); piece.fill(1, 0, 5);"
        " const painted = new Uint8Array(2000); painted[1999] = 1;"
        " return [onlyCrumb(crumb, given), onlyCrumb(piece, given), onlyCrumb(painted, given),"
        " onlyCrumb(new Uint8Array(2000), given), onlyCrumb(given, given)]; })()"
    )
    crumb, piece, painted, empty, whole = node_json(
        ("components", "shapes", "mask-fix-pixels.js"), "onlyCrumb", expression
    )
    assert (crumb, piece) == (True, False)  # 1 pixel of 2 000 is under a thousandth, 5 are over it
    assert (painted, empty, whole) == (
        False,
        False,
        False,
    )  # painted, nothing (its own message) and nothing erased
    review = read_shapes_group("review")
    assert "onlyCrumb(item.set, item.original)" in review and "ui.maskreview.fix.crumb" in review


def test_correct_on_a_suggested_mask_paints_and_erases_and_sends_the_pixels_with_the_answer():
    review = read_shapes_group("review")
    assert "createMaskFix({" in review and "fix.element" in review
    assert 'action: "correct", png: pngOf(s, item)' in review and "fix.touched(item)" in review
    # nothing left of the suggestion is not an answer; Esc gives the pixels back as the model made them
    assert "ui.maskreview.fix.empty" in review and "fix.restore(item)" in review
    pad = read_static("js", "components", "shapes", "mask-fix.js")
    assert 'event.button === 2 || s.tool === "eraser"' in pad and "setPointerCapture" in pad
    assert "stroke.erase ? 0 : 1" in pad and "remember(item.history, item.set)" in pad
    screen = read_box_screen()
    assert "s.shaped && editing ? [fixTools(s)] : []" in screen and "function fixKeys(s)" in screen
    assert '"box.undo_stroke"' in screen and "ui.maskreview.keys.fix_undo" in screen
    css = read_static("css", "overlays.css")
    assert ".sg-paint { position: absolute; inset: 0;" in css and "touch-action: none" in css


def test_the_box_screen_has_the_review_queue_and_the_threshold_of_the_design():
    screen = read_box_screen()
    assert 'kind: "unlabeled"' not in screen and "createBoxThreshold" in screen
    assert '(counts.to_review > 0 ? "review" : "labeled") : "to_label"' in screen
    bar = read_static("js", "components", "box-threshold.js")
    assert 'type: "range"' in bar and "aria-valuetext" in bar and "ui.boxreview.accept_all.ask" in bar
    review = read_component("box-review.js")
    assert "...(batch ? { batch: true } : {})" in review and "function setThreshold(s, value)" in review
    css = read_label_css()
    assert ".label-stage > .box-threshold { grid-row: 7;" in css


@needs_node
def test_a_box_inside_another_can_be_selected_and_a_repeated_click_walks_the_boxes_under_the_pointer():
    # issue #627: the outer suggestion took every click, so the box inside it could not be selected
    items = (
        '[{id: "outer", bbox: [0, 0, 0.8, 0.9]}, {id: "inner", bbox: [0.1, 0.4, 0.3, 0.4]},'
        ' {id: "far", bbox: [0.85, 0, 0.1, 0.1]}]'
    )
    under = f"boxesUnder({items}, {{x: 0.2, y: 0.5}})"
    expression = (
        f'[{under}, pressTarget({under}, null), pressTarget({under}, "outer"), clickTarget({under}, "outer"),'
        f' clickTarget({under}, "inner"), clickTarget({under}, "far"),'
        f" boxesUnder({items}, {{x: 0.5, y: 0.95}}), pressTarget([], null), clickTarget([], null),"
        f" drawOrder({items}).map((item) => item.id)]"
    )
    shown = node_json(
        ("components", "box-pick.js"), "boxesUnder, pressTarget, clickTarget, drawOrder", expression
    )
    assert shown == [
        ["inner", "outer"],  # the smallest first
        "inner",  # nothing selected: the smallest box under the pointer
        "outer",  # the selected box keeps the press, so it can be dragged from inside the other one
        "inner",  # a click on it goes on to the next box under the pointer
        "outer",  # and round again
        "inner",  # a box that is not under the pointer gives way to the smallest one
        [],
        None,
        None,
        ["outer", "inner", "far"],  # drawn largest first: a box inside another lies on top
    ]


@needs_node
def test_with_the_box_tool_a_click_on_a_suggestion_or_a_box_selects_it_and_a_drag_draws():
    """Issue #646: with the Box tool a click on a suggestion began a two-click box instead of selecting it."""
    expression = (
        "[boxToolClick({corner: false, suggestion: true, box: false}),"
        " boxToolClick({corner: false, suggestion: true, box: true}),"
        " boxToolClick({corner: false, suggestion: false, box: true}),"
        " boxToolClick({corner: false, suggestion: false, box: false}),"
        " boxToolClick({corner: true, suggestion: true, box: true})]"
    )
    shown = node_json(("components", "box-pick.js"), "boxToolClick", expression)
    # suggestions first (on top), then the boxes of the person, else the first corner; a placed corner closes
    assert shown == ["suggestion", "suggestion", "box", "corner", "close"]
    editor = read_component("box-editor.js")
    finish = editor[editor.index("function onFinish(s, event) {") :]
    finish = finish[: finish.index("\n}\n")]
    # only a click (no move) is asked: a drag always draws, also from inside a box
    assert 'if (done.kind === "draw" && event.type !== "pointercancel" && !moved) {' in finish
    assert "suggestionAt(done.down)" in finish and "pickSuggestion(done.down)" in finish
    assert "select(s, clickTarget(done.under, done.before))" in finish
    screen = read_box_screen()
    assert "suggestionAt: (point) => s.review.hasAt(point)" in screen
    assert "pickSuggestion: (point) => s.review.pickAt(point)" in screen
    review = read_component("box-review.js")
    pick = review[review.index("function pickAt(s, point) {") :]
    pick = pick[: pick.index("\n}\n")]
    assert "clickTarget(boxesUnder(onScreen(s), point), s.selectedId)" in pick and "s.onPick(next)" in pick


def test_a_box_drawn_while_suggestions_wait_never_moves_the_labeled_count():
    """Issue #646: the header went from 5 to 6 of 12 labeled although the suggestion was still pending."""
    screen = read_box_screen()
    recount = screen[screen.index("export function recount(s, before, after) {") :]
    recount = recount[: recount.index("\n}\n")]
    assert "const waiting = s.review.tally().total > 0;" in recount
    assert "const delta = waiting ? 0 :" in recount


def test_a_moved_suggestion_keeps_its_place_and_delete_rejects_a_suggestion():
    # issue #627: selecting another suggestion put a moved one back, and Delete did nothing on a suggestion
    review = read_component("box-review.js")
    select = review[review.index("export function select(s, id, say = false) {") :]
    select = select[: select.index("\n}\n")]
    assert "edits.delete" not in select and "s.editing = id !== null && s.edits.has(id);" in select
    assert "pressTarget(under, s.selectedId)" in review and "clickTarget(was.under, was.before)" in review
    screen = read_box_screen()
    assert (
        "handler: () => deleteSelection(s) }" in screen
        and 'addEventListener("click", () => deleteSelection(s))' in screen
    )
    remove = screen[screen.index("export function deleteSelection(s) {") :]
    remove = remove[: remove.index("\n}\n")]
    assert "s.editor.deleteSelected()" in remove and "answerSuggestion(s, true)" in remove
    assert 's.q("#label-clear").disabled = box === null && !s.review.active();' in screen
    editor = read_component("box-editor.js")
    assert "pressTarget(under, s.selectedId)" in editor and "clickTarget(done.under, done.before)" in editor


def test_the_shapes_tab_lists_the_suggestions_with_select_hide_and_reject():
    # issue #627: the Shapes tab listed only the boxes of the person, not the suggestions on the image
    screen = read_box_screen()
    assert "s.review.list(), s.review.selected()?.id ?? null)" in screen
    assert "s.review?.setHidden(guesses, isolated)" in screen and "rejectSuggestion(s, id)" in screen
    shapes = read_static("js", "components", "shape-list.js")
    assert "onDelete(box.id, true)" in shapes and "toggleEye(s, box, event.shiftKey, guess)" in shapes
    assert "onSelect(box.id, guess)" in shapes and "const split = splitKeys(s.hidden);" in shapes
    review = read_component("box-review.js")
    assert "return shown(s, item) && !s.hiddenIds.has(item.id);" in review
    css = read_label_css()
    assert ".shape-row.is-suggestion .class-swatch" in css


def test_the_box_editor_follows_the_measures_of_the_design():
    editor = read_component("box-editor.js")
    assert "export const OPACITY_STEPS = [0, 20, 35, 70, 100];" in editor
    assert 'export const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];' in editor
    assert "const MIN_IMAGE_PX = 6;" in editor
    assert "export const CLICK_PX = 4;" in read_static("js", "components", "label", "label-config.js")
    assert "const CHIP_MIN_WIDTH = 48;" in editor and "const CHIP_MIN_HEIGHT = 24;" in editor
    css = read_static("css", "overlays.css")
    # widths are screen pixels at any zoom: one screen pixel is --k
    assert "--k: calc(1px / var(--zoom, 1));" in css
    assert "var(--selected-on-canvas)" in css and "var(--handle-ring)" in css and "var(--handle-fill)" in css
    assert "@media (pointer: coarse), (max-width: 767px) { .box-surface { --handle-hit-px: 44; } }" in css
    tokens = read_static("css", "tokens.css")
    for token in (
        "--selected-on-canvas:  #7aa2ff;",
        "--suggest-on-canvas:   #f592cc;",
        "--reference-on-canvas: #5fd0bf;",
    ):
        assert token in tokens, token


def test_the_box_editor_keeps_a_finger_apart_from_a_pinch_and_sizes_touch_targets():
    editor = read_component("box-editor.js")
    # a second finger drops the stroke and is left to the canvas, which sees every finger in the capture phase
    assert "s.fingers.size > 1" in editor and "dropStroke(s);" in editor
    canvas = read_static("js", "components", "label-canvas.js")
    assert "onFingerDown(s, event), true);" in canvas and 's.gesture = { kind: "pinch"' in canvas
    # a touch is a tap under 8 px (gesture detection, not a box size); no minimum box size
    assert "export const TAP_TOUCH_PX = 8;" in editor and "MIN_TOUCH_BOX_PX" not in editor
    assert "export const TOUCH_HIT_PX = 44;" in editor and "export function pickHandle(" in editor
    assert "onReject" not in editor
    screen = read_box_screen()
    assert "onReject" not in screen and "too_small" not in screen


def test_draw_mode_is_a_full_screen_state_for_a_finger_with_its_own_bars_and_way_out():
    mode = read_static("js", "components", "draw-mode.js")
    # offered under 768 px and on a coarse pointer up to 1099 px; one history entry the back gesture takes
    assert 'DRAW_QUERY = "(max-width: 767px), (pointer: coarse) and (max-width: 1099px)"' in mode
    assert "window.history.pushState({ draw: true }" in mode and 'addEventListener("popstate"' in mode
    for slot in ("draw-tool", "draw-class", "draw-undo", "draw-complete", "draw-done"):
        assert slot in mode, slot
    css = read_static("css", "draw.css")
    assert "@media (max-width: 767px), (pointer: coarse) and (max-width: 1099px)" in css
    assert "block-size: 100dvh;" in css and "env(safe-area-inset-bottom" in css
    assert "overscroll-behavior: none" in css
    assert "min-block-size: 44px" in css
    screen = read_box_screen()
    assert "onDoubleTap: () => !s.draw.isOpen() && s.draw.open()" in screen
    assert "if (!s.draw.isOpen()) {\n    s.queue.move(step);\n  }" in screen  # no swipe while drawing
    assert "s.draw.close()" in screen  # Esc leaves when nothing else is to be cancelled
    base = (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    assert "/static/css/draw.css" in base


def test_the_class_sheet_of_draw_mode_has_three_detents_and_reuses_the_picker():
    sheet = read_static("js", "components", "draw-sheet.js")
    assert "export const DETENTS = [0.25, 0.6, 0.9];" in sheet and "export function nearestDetent(" in sheet
    assert (
        'role: "dialog"' in sheet and 'event.key === "Escape"' in sheet
    )  # Esc closes the sheet, not Draw mode
    mode = read_static("js", "components", "draw-mode.js")
    assert "s.sheet.open(s.picker.element, s.picker.home)" in mode  # the picker of the Classes tab, moved in
    for action in ("draw-action-class", "draw-action-duplicate", "draw-action-delete"):
        assert action in mode, action
    screen = read_box_screen()
    assert "s.draw.setPicker(s.picker.element" in screen and "s.draw.closeSheet();" in screen
    assert "selected: box !== null" in screen  # the action bar follows the selection


def test_the_box_session_saves_the_whole_image_with_its_revision():
    session = read_static("js", "components", "box-session.js")
    assert '`${s.base}/labels/${imageId}/${s.shapes ? "shapes" : "boxes"}`' in session
    assert 'method: "PUT"' in session
    assert "rev: saved.rev" in session and 'error.code === "label_conflict"' in session
    assert "const DIGITS = 1e6;" in session  # the server rounds to 1e-6: the screen keeps the same values


def test_boxes_have_explicit_negatives_complete_and_not_here():
    screen = read_box_screen()
    # Ctrl+Enter marks complete, N marks the current class not here, "Nothing to find here" is one click
    # that can be undone
    assert 'event.code === "Enter" || event.code === "NumpadEnter", mod: true' in screen
    assert "toggleAbsent(s, s.currentId)" in screen and "toggleComplete(s, true)" in screen
    assert "onAction: () => undoOn(s, imageId)" in screen  # Undo, also after the next image opened
    # the shortcut and the button share one path: both give the notice and Undo
    assert (
        "handler: () => toggleComplete(s, true) }" in screen
        and "onComplete: () => toggleComplete(s, true)" in screen
    )
    assert "if (empty || wasHeld) {" in screen
    assert "helpKey: `box_help_${project.id}`" in screen  # the line of help shows once per project
    # a box drawn for a class removes its "not here" mark, so the save is never refused
    assert "state.absent.filter((classId) => !boxes.some((box) => box.class_id === classId))" in screen
    shapes = read_static("js", "components", "shape-list.js")
    assert "ui.boxes.footer.complete" in shapes and "ui.boxes.absent.chip" in shapes
    queue = read_static("js", "components", "label-queue.js")
    assert "stateIcon(marked)" in queue  # the thumbnail of a labelled image has the icon of its state


def test_the_filters_of_a_type_of_boxes_are_the_four_states():
    bar = read_static("js", "components", "filter-bar.js")
    assert 'STATES = ["in_progress", "complete", "no_object"]' in bar and "MARKS" not in bar
    review = read_static("js", "components", "review-filter.js")
    assert 'STATUS_CHIPS = ["in_progress", "complete", "no_object"]' in review
    assert "boxes: BOX_TYPES.has(project.type)" in read_data_page()
    screen = read_box_screen()
    assert "createReviewFilter({" in screen and "boxes: true," in screen
    summary = read_static("js", "components", "project-summary.js")
    assert 't("ui.next.stat.complete")' in summary


def test_a_segmentation_project_has_its_own_words_in_overview_settings_and_the_info_tab():
    """No classification or detection wording on the segmentation screens (#854)."""
    summary = read_static("js", "components", "project-summary.js")
    assert 'SHAPE_TYPES.has(project.type) ? "shapes"' in summary
    assert 't("ui.next.stat.tasks")' not in summary
    panel = read_static("js", "components", "class-panel.js")
    assert '"ui.project.classes.intro_shapes"' in panel and 't("ui.project.classes.counted"' in panel
    assert 'term: s.shaped ? "ui.shapes.info.boxes" : "ui.boxes.info.boxes"' in read_box_screen()
    for lang in ("en", "pt"):
        words = texts(lang)
        for step in ("classes", "label", "ready", "done"):
            assert words[f"ui.next.{step}.text_shapes"] != words[f"ui.next.{step}.text"]
        assert "normal" not in words["ui.project.classes.intro_shapes"].lower()
        assert (
            "{reference}" in words["ui.project.classes.counted"]
            and "{total}" in words["ui.project.classes.counted"]
        )


def test_the_mask_and_click_strings_of_the_segmentation_label_are_in_one_language():
    """pt has no English mask or prompt, the key hint names its keys, the undo text is one status (#852)."""
    pt, en = texts("pt"), texts("en")
    for key, text in pt.items():
        if key.startswith(("ui.sam.", "ui.shapes.describe.")):
            assert not re.search(r"\b(mask|masks|prompt|prompts)\b", text, re.IGNORECASE), key
    assert pt["ui.sam.candidates_hint"].startswith("Teclas") and en["ui.sam.candidates_hint"].startswith(
        "Keys"
    )
    assert not en["ui.label.undo.done"].startswith("Undone")


def test_the_image_navigation_is_one_cluster_with_first_last_and_a_position_field(client):
    """|< < [3 / 15] > >| in one cluster, Home and End as shortcuts, nothing in the More menu (#1298)."""
    page = client.get("/").text
    cluster = page[page.index('<div class="label-goto-cluster"') : page.index('id="label-zoom-out"')]
    order = [
        'id="label-first"',
        'id="label-prev"',
        'id="label-goto"',
        'id="label-goto-total"',
        'id="label-next"',
    ]
    positions = [cluster.index(name) for name in [*order, 'id="label-last"']]
    assert positions == sorted(positions)
    for key in ("ui.label.first", "ui.label.last", "ui.label.goto"):
        assert f'data-i18n-aria-label="{key}"' in cluster and f'data-i18n-title="{key}"' in cluster
    assert 'inputmode="numeric"' in cluster
    for screen in (read_label_screen(), read_box_screen()):
        assert 'pageKey("label.first")' in screen and "s.queue.goTo(0)" in screen
        assert 'pageKey("label.last")' in screen and "s.queue.goTo(Infinity)" in screen
        assert "wireGoto(" in screen and "paintGoto(" in screen
    queue = read_static("js", "components", "label-queue.js")
    assert "goTo: (index) => goTo(s, index)," in queue
    assert "const target = Math.max(0, Math.min(index, s.total - 1));" in queue
    assert "if (s.loading && s.reading) {" in queue  # First and Last wait for the page being read
    css = read_label_css()
    assert (
        ".label-toolbar > .label-goto-cluster { order: 0; flex: 1 0 100%; justify-content: space-between; }"
        in css
    )
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert texts["ui.label.first"].endswith("(Home)") and texts["ui.label.last"].endswith("(End)")
        assert "Enter" in texts["ui.label.goto"]


@needs_node
def test_the_position_field_opens_a_typed_image_and_puts_the_position_back():
    url = STATIC_DIR.joinpath("js", "components", "label-goto.js").as_uri()
    script = f"""
globalThis.window = globalThis;
globalThis.document = {{ activeElement: null, documentElement: {{ lang: "en" }}, addEventListener() {{}}, querySelector: () => null }};
globalThis.localStorage = {{ getItem: () => null, setItem() {{}} }};
const {{ typedIndex, paintGoto, wireGoto }} = await import("{url}");
const made = {{}};
const element = (id) => (made[id] ??= {{ id, value: "", disabled: false, textContent: "", dataset: {{}}, style: {{ setProperty(k, v) {{ this[k] = v; }} }}, handlers: {{}}, addEventListener(name, fn) {{ this.handlers[name] = fn; }}, select() {{}}, blur() {{}} }});
const find = (selector) => element(selector.slice(1));
let current = 2;
const jumps = [];
const queue = {{ index: () => current, goTo: async (index) => {{ jumps.push(index === Infinity ? "end" : index); current = Math.min(index, 14); return true; }} }};
wireGoto(find, queue);
paintGoto(find, 2, 15);
const shown = {{ value: made["label-goto"].value, total: made["label-goto-total"].textContent, first: made["label-first"].disabled, last: made["label-last"].disabled }};
const field = made["label-goto"];
const key = (name) => field.handlers.keydown({{ key: name, preventDefault() {{}}, stopPropagation() {{}} }});
field.value = "9"; field.handlers.input();
paintGoto(find, 2, 15);
const kept = field.value;
key("Enter");
await Promise.resolve(); await Promise.resolve();
const opened = field.value;
field.value = "x7"; field.handlers.input(); key("Enter");
field.value = "40"; field.handlers.input(); key("Escape");
const escaped = field.value;
made["label-first"].handlers.click(); made["label-last"].handlers.click();
paintGoto(find, 14, 15);
console.log(JSON.stringify({{ shown, kept, opened, escaped, jumps, lastOff: made["label-last"].disabled, parsed: [typedIndex(" 3 "), typedIndex("0"), typedIndex("2.5"), typedIndex("")] }}));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    result = json.loads(done.stdout)
    assert result["shown"] == {"value": "3", "total": "15", "first": False, "last": False}
    assert result["kept"] == "9"  # a number being typed is never painted over
    assert result["opened"] == "9" and result["escaped"] == "9"
    assert result["jumps"] == [8, 0, "end"]  # letters open nothing; First and Last
    assert result["lastOff"] is True
    assert result["parsed"] == [2, None, None, None]


def test_the_more_actions_button_off_with_no_shape_says_why_in_its_tooltip():
    """The More actions button of the bottom bar is off with no box or shape: its tooltip says why (#1288)."""
    box = read_box_screen()
    assert "moreButton.disabled = count === 0;" in box
    assert 'moreButton.title = s.say(count === 0 ? "ui.boxes.more_empty" : "ui.boxes.more");' in box
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert texts["ui.boxes.more_empty"].startswith(texts["ui.boxes.more"])
        assert texts["ui.shapes.more_empty"].startswith(texts["ui.boxes.more"])
    assert (
        "box"
        in json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))[
            "ui.boxes.more_empty"
        ]
    )


def test_undo_goes_back_to_the_image_marked_complete_when_the_next_one_has_nothing_to_undo():
    """After Ctrl+Enter the next image has an empty history: Ctrl+Z and Undo used to do nothing (#886)."""
    screen = read_box_screen()
    assert "s.markedId = s.queue.current().id;" in screen and "function undoTarget(s)" in screen
    assert 's.q("#label-undo").disabled = !image || undoTarget(s) === null;' in screen
    travel = screen[screen.index("export function travel(s, back)") :]
    assert "undoOn(s, target);" in travel[: travel.index("\n}\n")]


def test_the_bottom_bar_of_boxes_fits_one_row_at_1280_px_and_keeps_the_text_of_mark_complete(client):
    css = read_label_css()
    # a bar under 1000 px (narrow window, wide side column): icon-only buttons, Mark complete keeps its text
    assert "@container (max-width: 999px) {" in css
    hidden_span = ".label-toolbar .btn:not(.btn-icon):not(.label-complete):not(.label-fill) span"
    assert hidden_span in css
    # under 768 px the phone rule still hides the text of the secondary buttons (three widths covered)
    assert "@media (max-width: 767px) {" in css
    assert css.count(hidden_span) == 2
    # one row while it fits, a wrap instead of a cut button, the short word on Mark complete in a narrow bar
    assert ".label-toolbar { flex-wrap: nowrap; }" not in css
    assert ".label-toolbar > .label-complete { margin-inline-start: auto; }" in css
    assert "@container (max-width: 760px)" in css and ".label-short" in css
    page = client.get("/").text
    # the icon-only buttons keep a title
    assert 'data-i18n-title="ui.label.undo"' in page and 'data-i18n-title="ui.label.clear"' in page
    box = read_box_screen()
    assert 's.redo.title = s.say("ui.boxes.redo");' in box
    assert 'class: "btn btn-secondary label-complete"' in box
    # the fill step stays visible next to the Layers icon
    assert "`${formatNumber(s.fill)}%`" in box
    # the toasts of the screen stay above the bar, and they are one sentence with no "Done" word in front
    assert 'anchorToasts(s.q(".label-toolbar"), s.signal)' in box and "plain: true" in box
    assert "inset-block-end: var(--toast-bottom" in read_static("css", "app.css")
    # "Remove all boxes (N)" lives in the "more" menu, written out, and a toast undoes it
    assert 'ui.boxes.delete_all", { count: 0 }' in box and "s.editor.deleteAll()" in box


def test_the_strip_over_the_image_keeps_one_height_and_one_line():
    css = read_label_css()
    assert "block-size: 36px; min-block-size: 36px; flex-wrap: nowrap; container-type: inline-size;" in css
    assert (
        "@container (max-width: 900px) { .current-how { display: none; }" in css
        and ".current-how.current-first, .current-how.current-editing { display: inline; }" in css
    )
    assert ".label-nothing { flex: none; white-space: nowrap;" in css
    box = read_box_screen()
    # the how-to stops once the first box of the project is drawn; "Nothing to find here" shows its key
    assert "hintKey: `box_hint_${project.id}`" in box and "writeSetting(s.hintKey" in box
    assert 'el("kbd", { text: "Ctrl+Enter" })' in box


def test_the_right_panel_of_boxes_starts_at_the_top_and_keeps_its_row_actions_quiet():
    css = read_label_css()
    # the Classes list sits under the search field (models.css makes a .picker a grid that stretches row one)
    assert ".label-classes .picker { display: flex; align-content: start; }" in css
    # the eye and the "more" button show on hover, focus and the selected row; always on a touch screen
    assert ".shape-eye, .shape-more { opacity: 0; }" in css
    assert ".shape-row:focus-within .shape-eye" in css and "@media (pointer: coarse)" in css
    assert "grid-template-columns: 24px auto minmax(0, 1fr) 14px 24px;" in css
    shapes = read_static("js", "components", "shape-list.js")
    assert 'class: "btn btn-ghost btn-icon shape-eye"' in shapes and "createMenu" in shapes
    assert "toggleEye(s, box, event.shiftKey, guess)" in shapes and "onVisibility" in shapes
    assert "shape-delete" not in shapes  # no permanent delete icon on every row
    screen = read_box_screen()
    assert "count: () => s.shapes.total()" in screen  # "Shapes 45" in the tab: boxes and suggestions
    assert "s.shapes.resetView()" in screen  # the next image shows every box
    tabs = read_static("js", "components", "label-tabs.js")
    assert 'class: "tab-count"' in tabs
    editor = read_component("box-editor.js")
    assert "hiddenIds.has(box.id)" in editor and "isolatedClass" in editor


@needs_node
def test_a_kind_with_no_learning_family_yet_is_not_learnable_so_the_route_is_not_called():
    families = "[{id: 'knn', functionality: 'classification'}, {id: 'fake-x', functionality: 'detection'}]"
    expression = (
        f"[learnsKind({families}, 'classification'), learnsKind({families}, 'detection'),"
        f" learnsKind({families}, 'anomaly')]"
    )
    assert node_json(("shell", "families.js"), "learnsKind", expression) == [True, False, False]


def test_the_learn_panel_checks_the_kind_before_it_calls_the_models_route():
    panel = read_static("js", "components", "learn-panel.js")
    check = panel.index("learnsKind(answer.families, type)")
    assert check < panel.index("${base}/models"), "the models route must come after the family check"
    assert "learnable === false" in panel and "ui.learn.reason.later" in panel
    assert "button.disabled = later || s.running !== null" in panel


@needs_node
def test_the_families_answer_is_read_through_its_families_list_so_the_header_gets_the_reason():
    answer = "{families: [{id: 'knn', functionality: 'classification'}], damaged: []}"
    expression = (
        f"[learnsKind({answer}.families, 'classification'), learnsKind({answer}.families, 'detection')]"
    )
    assert node_json(("shell", "families.js"), "learnsKind", expression) == [True, False]


def test_the_header_learn_button_gives_the_reason_as_title_and_description():
    panel = read_static("js", "components", "learn-panel.js")
    assert 's.button.setAttribute("aria-describedby", s.reason.id);' in panel
    assert "button.title = [why || (newest" in panel and "ui.learn.help" in panel
    assert 'const why = later ? t("ui.learn.reason.later")' in panel


def test_a_batch_label_clears_the_selection_so_the_next_batch_holds_only_what_is_selected_next():
    script = read_static("js", "components", "batch-label.js")
    labelled = script[script.index("if (updated.length > 0) {") :]
    labelled = labelled[: labelled.index("showToast(")]
    # an image labelled in one batch must never ride along, unseen, into the next one
    assert "grid.setLabels(updated" in labelled and "grid.clearSelection();" in labelled


@needs_node
def test_the_accept_key_never_starts_a_class_search_even_before_the_suggestion_is_there():
    expression = (
        '[isAcceptKey({code: "KeyA", key: "a", shiftKey: false}),'
        ' isAcceptKey({code: "KeyA", key: "A", shiftKey: true}),'
        ' isAcceptKey({code: "KeyS", key: "s", shiftKey: false})]'
    )
    assert node_json(("components", "label", "label-helpers.js"), "isAcceptKey", expression) == [
        True,
        False,
        False,
    ]
    script = read_label_screen()
    # A matches whatever the suggestion is doing and comes before the letters that open the search
    assert '{ ...pageKey("label.accept"), description' in script
    assert script.index('pageKey("label.accept")') < script.index("match: isLetter")


def test_the_export_dialog_of_boxes_says_how_many_labeled_images_are_in_each_state():
    dialog = read_static("js", "components", "export-dialog.js")
    assert "hidden: !counts?.status" in dialog and "ui.export.states" in dialog
    for lang in ("en", "pt"):
        text = texts(lang)["ui.export.states"]
        assert "{progress}" in text and "{complete}" in text and "{none}" in text


def test_the_boxes_import_blocks_only_the_polygon_dead_end_and_forgets_the_option_on_a_format_change():
    """Images alone can still be imported; only polygons left out stop the button (#825)."""
    dialog = read_component("boxes-dialog.js")
    assert "function onlyShapes(data)" in dialog and "(data.refused?.box_shape ?? 0) > 0" in dialog
    assert "data.images === 0 || onlyShapes(data)" in dialog
    assert "(current.boxes === 0 && current.complete === 0)" not in dialog
    change = dialog[dialog.index("state.format = item.format;") :][:200]
    assert "state.polygonsAsBoxes = false;" in change


def test_the_import_dialog_clears_the_path_error_when_the_format_changes():
    """The message and the red field belonged to the path of the other format (#875)."""
    dialog = read_component("boxes-dialog.js")
    paint = dialog[dialog.index("function paintFormat(s) {") :][:700]
    assert 's.error.textContent = "";' in paint and 's.path.removeAttribute("aria-invalid");' in paint


def test_the_shapes_import_counts_in_the_singular_answers_on_enter_and_shows_progress():
    """Enter in either field starts the preview, 1 mask is not plural, the apply says it started (#855)."""
    dialog = read_component("boxes-dialog.js")
    assert "for (const field of [s.path, s.images])" in dialog
    assert 't("ui.shapeimport.count_masks", { count: data.masks })' in dialog
    assert 't("ui.labeled.starting")' in dialog and 'first.element.classList.add("dialog-wide")' in dialog
    for lang in ("en", "pt"):
        words = texts(lang)
        assert words["ui.shapeimport.count_masks.one"].startswith("{count} ")
        assert words["ui.shapeimport.count_masks.one"] != words["ui.shapeimport.count_masks.other"]
        assert words["ui.labeled.starting"]


def test_the_split_line_of_an_import_counts_the_images_the_apply_draws_and_agrees_in_number():
    """Boxes and shapes split from the sets of classes, as the apply does; 1 image is singular (#882)."""
    mapping = read_static("js", "components", "labeled-mapping.js")
    assert "classSets: (sets) => classSets(s.groups, s.choices, s.classes, sets)," in mapping
    preview = read_static("js", "components", "boxes", "boxes-dialog-preview.js")
    assert "s.purpose.paint(split.totals, Infinity, null, split.sets);" in preview
    purpose = read_static("js", "components", "labeled-purpose.js")
    assert 't("ui.labeled.purpose.keep_count", { count: split.reference })' in purpose
    for lang in ("en", "pt"):
        words = texts(lang)
        assert words["ui.labeled.purpose.keep_count.one"] != words["ui.labeled.purpose.keep_count.other"]
        assert words["ui.labeled.purpose.teach_count.one"] != words["ui.labeled.purpose.teach_count.other"]


@needs_node
def test_the_split_of_an_import_with_several_classes_per_image_is_the_one_of_the_apply():
    """Issue #1166: planSets of the preview gives every class its examples with the counts of plan_sets."""
    rng = random.Random(1166)
    for _ in range(20):
        keys = [f"k{index}" for index in range(rng.randint(1, 5))]
        sets: dict[frozenset[str], int] = {}
        for _ in range(rng.randint(1, 8)):
            members = frozenset(rng.sample(keys, rng.randint(1, len(keys))))
            sets[members] = sets.get(members, 0) + rng.randint(1, 9)
        per_class = rng.choice([1, 3, 5, 10])
        names = {key: key.upper() for key in keys}
        ordered = list(sets.items())
        body = json.dumps([{"keys": sorted(members), "images": count} for members, count in ordered])
        totals = json.dumps(
            [
                {"key": key, "name": names[key], "images": sum(n for m, n in ordered if key in m)}
                for key in keys
            ]
        )
        split = node_json(
            ("components", "labeled-purpose.js"),
            "splitCounts",
            f"splitCounts({totals}, 'teach_some', {per_class}, Infinity, null, {body})",
        )
        plan = plan_sets(sets, per_class, names)
        assert split["taught"] == sum(plan.values())
        for row in split["rows"]:
            expected = sum(count for members, count in plan.items() if row["key"] in members)
            available = sum(count for members, count in ordered if row["key"] in members)
            assert row["taught"] == expected and expected >= min(per_class, available)


def test_the_polygon_option_of_a_yolo_import_shows_only_when_the_folder_has_polygons():
    """A folder of plain boxes gets no polygon option; the classes of a run are listed by count (#861)."""
    dialog = read_component("boxes-dialog.js")
    assert "polygonsField.hidden = !(data.polygons > 0)" in dialog
    panel = read_static("js", "components", "train-panel.js")
    assert "perClass[b.id] - perClass[a.id]" in panel


def test_the_class_folders_export_report_agrees_in_pt_and_the_note_lists_the_columns_of_the_csv():
    """The pt report has no plural name before a singular verb; the note names reference_class (#890)."""
    assert texts("pt")["ui.export.card.sum.done"] == "Exportação em {format}: {parts}."
    assert texts("en")["ui.export.card.sum.done"] == "{format} exported: {parts}."
    for lang in ("en", "pt"):
        note = texts(lang)["ui.export.never"]
        assert "reference_class" in note and "images/_unlabeled" in note and "class_name" in note


def test_the_export_dialog_opens_at_once_and_speaks_plainly():
    """Issue #1202: the counts arrive after the dialog opened; no ImageFolder, no unrelated example path."""
    dialog = read_static("js", "components", "export-dialog.js")
    assert (
        "export function openExportDialog(" in dialog
        and "export async function openExportDialog(" not in dialog
    )
    assert dialog.index("const dialog = openDialog(") < dialog.index("/labels/summary")
    assert 't("ui.export.selected_none")' in dialog and 't("ui.export.never_plain")' in dialog
    for lang in ("en", "pt"):
        words = texts(lang)
        for key in ("ui.export.menu.folders", "ui.export.layout.folders", "ui.export.menu.csv"):
            assert "ImageFolder" not in words[key], key
        assert "tiles" not in words["ui.export.folder.placeholder"]
        assert (
            "class_name" not in words["ui.export.never_plain"]
            and "labels.csv" in words["ui.export.never_plain"]
        )


def test_the_export_dialog_of_polygons_and_masks_chooses_the_output_and_offers_its_formats():
    dialog = read_static("js", "components", "export-dialog.js")
    assert 'instance: ["coco", "yolo", "cvat", "labelme", "masks"]' in dialog
    assert 'semantic: ["masks", "mask_classes"]' in dialog
    assert "export function startOutput(" in dialog and "output: chosen.output" in dialog
    assert "button.hidden = s.shapes && !OUTPUT_FORMATS[chosen.output]" in dialog
    for lang in ("en", "pt"):
        words = texts(lang)
        for key in ("title", "instance", "instance_hint", "semantic", "semantic_hint"):
            assert words[f"ui.export.output.{key}"]
        assert words["error.export_output_format"]


def test_the_dialogs_offer_pascal_voc_and_labelme_and_say_what_the_marks_and_unreadable_files_are():
    parts = read_static("js", "components", "boxes", "boxes-dialog-parts.js")
    assert 'FORMATS = ["coco", "yolo", "cvat", "voc", "labelme"]' in parts
    assert 'SHAPE_FORMATS = ["coco", "yolo", "cvat", "labelme", "masks"]' in parts
    assert "flagMarks(data.flags)" in parts and "FILE_PER_IMAGE.has(data.format)" in parts
    assert "flagMarks(labels.flags)" in read_static("js", "components", "labeled-report.js")
    export = read_static("js", "components", "export-dialog.js")
    assert 'BOX_FORMATS = ["coco", "yolo", "cvat", "voc", "labelme"]' in export
    assert 'labelme: "ui.export.format.labelme_help_shapes"' in export
    for lang in ("en", "pt"):
        words = texts(lang)
        for key in ("format", "path", "placeholder", "source_help", "empty", "nothing_why"):
            assert words[f"ui.boximport.{key}.voc"] and words[f"ui.boximport.{key}.labelme"]
        assert words["ui.shapeimport.source_help.labelme"] and words["ui.boximport.flagged"]


def test_the_order_menu_and_the_reasons_are_words_never_numbers():
    script = read_static("js", "components", "review-filter.js")
    assert "ordering" in script and "ui.review.order.help_useful" in script and "setOrderReady" in script
    queue = read_static("js", "components", "label-queue.js")
    assert "ui.review.reason." in queue and "data.order" in queue
    screen = read_label_screen()
    assert "ordering: true" in screen and "label_order" in screen
    for language in ("en", "pt"):
        words = texts(language)
        for key in ("unsure", "looks_new", "variety"):
            assert not re.search(r"[0-9%]", words[f"ui.review.reason.{key}"])
        for key in ("help_to_label", "help_review", "help_useful"):
            assert not re.search(r"[0-9%]", words[f"ui.review.order.{key}"])
        assert "ui.review.order.help" not in words and words["ui.review.order.info"]


def test_the_queue_toolbar_is_one_row_from_1280_px_and_the_order_explanation_waits_for_the_button():
    css = read_label_css()
    wide = css[css.index("@media (min-width: 1280px)") :].split("\n}\n")[0]
    assert ".review-row-upper" in wide and "display: contents" in wide
    assert ".review-everything { order: 2; }" in wide
    script = read_static("js", "components", "review-filter.js")
    assert "createPopover" in script and "review-order-help" in script and "option.title" in script


def test_label_fits_a_1440_by_900_window_with_its_rows_compacted():
    """The headers of Label took rows above the image: a segmentation image scrolled at 1440 x 900 (#1358)."""
    css = read_label_css()
    # the header is one row: Keyboard shortcuts is an icon up to 1599 px
    assert "@media (min-width: 768px) and (max-width: 1599px) {" in css
    assert ".label-progress { flex: 1 1 auto; min-inline-size: min-content; }" in css
    # the explanation of the orders floats under the "?", never a row of the filter
    script = read_static("js", "components", "review-filter.js")
    assert '"muted popover-panel review-order-help"' in script and "toggleOrderHelp" not in script
    assert "s.orderInfo, s.orderHelp);" in script and "s.statusNote, s.orderHelp" not in script
    # the line of a newer version shares the row of the filter and ends in an ellipsis
    assert ".review-source-text { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }" in css
    # the slider of the suggestions and the Likely / Uncertain toggles stay one row in a narrow stage
    narrow = css[css.index("@container threshold (max-width: 759px)") :].split("\n}\n")[0]
    assert ".threshold-end { position: absolute;" in narrow
    assert ".threshold-level-word { display: none; }" in narrow
    # the bar of the image keeps one row in a narrow stage; the rows around the picture are 6 px apart
    assert ".label-toolbar #label-first, .label-toolbar #label-last { display: none; }" in css
    wide = css[css.index(".label-queue { contain: size; }") :].split("\n}\n")[0]
    assert ".label-stage { gap: var(--space-1_5); }" in wide
    # the name line and the state strip share one row on a wide stage; a phone keeps its grid
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert '<div class="label-stage-top">' in page
    assert "@container stage-top (min-width: 1000px)" in css
    assert ".label-stage-top { display: contents; }" in css
    assert ".label-stage > *, .label-stage-top > * { grid-column: 1; }" in css


def test_a_clean_import_report_becomes_a_toast_after_a_while():
    """The import report kept a row above the images until it was hidden (#1358)."""
    script = read_static("js", "components", "import-report.js")
    assert 'if (tone === "ok" || tone === "info") {' in script  # a report that needs a look stays in the page
    assert 'if (!more.hidden || section.matches(":hover, :focus-within")) {' in script
    assert 'toggle.closest(".report")?.classList.remove("report-docked");' in script  # Details brings it back
    css = read_static("css", "data.css")
    docked = css[css.index("@media (min-width: 768px) {\n  .report-docked {") :].split("\n}\n")[0]
    assert (
        "position: fixed;" in docked
        and "#data-report:has(> .report-docked) { margin-block-end: 0; }" in docked
    )


def test_data_opens_with_its_header_compacted_and_the_version_box_closed():
    """The header of Data took rows above the images: version box open, filters on two rows (#1358)."""
    panel = read_static("js", "components", "learn-panel.js")
    assert "s.folded.open = fresh && s.openFold;" in read_static("js", "components", "learn-fold.js")
    assert "openFold: false," in read_static("js", "components", "data", "data-build.js")
    css = read_static("css", "data.css")
    # the counts share the line of the title; the reason of a disabled button is one line, whole in a tooltip
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert '<header class="page-head page-head-actions data-head">' in page
    assert '<div class="data-title">' in page
    assert "reason.title = reason.textContent = why || missing;" in panel
    # from 1100 px the filters, Select all and the count share one row
    wide = css[css.index("@media (min-width: 1100px) {\n  .library-controls") :].split("\n}\n")[0]
    assert ".library-controls { display: contents; }" in wide
    assert ".library-controls > .data-row-filters { flex: 1 1 0;" in wide
    # "No image is kept to measure" is one line that can be closed, remembered per project and type
    bar = read_static("js", "components", "reference-bar.js")
    assert "reference_none_closed_${projectId}_${type}" in bar and "(none && closed)" in bar


def test_the_app_settings_cards_share_the_whole_width_and_stack_on_a_phone():
    """The cards were a 40 rem column on the left of a wide screen (#864)."""
    css = read_static("css", "app.css")
    line = next(row for row in css.splitlines() if row.startswith(".cards-column"))
    assert "repeat(auto-fit, minmax(min(100%, 24rem), 1fr))" in line and "40rem" not in line


def test_settings_keeps_the_types_of_the_project_apart_from_the_types_it_can_add():
    script = read_static("js", "components", "project-summary.js")
    assert "ui.project.types.own" in script and "ui.project.types.can_add" in script
    assert "type-offers" in script
    assert 'colspan: "3"' not in script
    for language in ("en", "pt"):
        words = texts(language)
        assert words["ui.project.types.own"] != words["ui.project.types.can_add"]


def test_the_open_phone_drawer_is_modal_and_ignores_motion_when_asked():
    """The page and bottom bar are inert behind the drawer; the menu button says it is open (#1210, #1211)."""
    sidebar = read_static("js", "shell", "sidebar.js")
    assert "const behind = phone && drawer;" in sidebar and "part.inert = behind;" in sidebar
    assert '.querySelector(".content")' in sidebar and 'getElementById("bottombar")' in sidebar
    assert '"aria-expanded", String(behind)' in sidebar
    assert 'id="open-drawer" aria-controls="sidebar" aria-expanded="false"' in (
        STATIC_DIR.parent / "templates" / "base.html"
    ).read_text(encoding="utf-8")
    css = read_static("css", "shell.css")
    assert "@media (prefers-reduced-motion: reduce) { .sidebar { transition: none; } }" in css


def test_every_section_keeps_the_sidebar_the_person_chose_and_label_has_a_page_title_like_the_others():
    sidebar = read_static("js", "shell", "sidebar.js")
    assert "return !matches(WIDE);" in sidebar and 'section === "label"' not in sidebar
    css = read_label_css()
    head = css[css.index(".label-head .area-title") :].splitlines()[0]
    assert "var(--text-xl)" in head and "label-project" not in css
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert "label-project" not in page


def test_the_answers_are_buttons_of_the_normal_size_and_the_everything_link_is_a_ghost_button():
    screen = read_label_screen()
    answers = screen[screen.index("ui.review.accept") - 200 : screen.index("ui.review.reject") + 200]
    assert "btn-sm" not in answers
    review_filter = read_static("js", "components", "review-filter.js")
    assert "btn btn-ghost btn-sm review-everything" in review_filter


def test_the_class_list_reserves_the_key_slot_of_every_row_and_hides_the_keys_on_touch():
    picker = read_static("js", "components", "class-picker.js")
    assert "picker-key-slot" in picker
    css = read_label_css()
    assert ".picker-key-slot { visibility: hidden; }" in css
    assert "@media (pointer: coarse) { .picker-key { display: none; } }" in css
    assert "min-block-size: 44px" in css[css.index("design review #541") :]


def test_the_activity_button_has_a_visible_name_like_the_other_icon_buttons():
    shell = (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    button = shell[shell.index('id="activity-button"') : shell.index('id="activity-count"')]
    assert 'data-i18n-title="ui.activity.label"' in button


def test_versions_are_one_line_rows_without_a_scroll_box_and_validation_is_in_the_detail():
    css = read_static("css", "models.css")
    assert ".versions-table { max-block-size: none; }" in css
    assert ".versions-line {" in css
    assert "block-size: 40px" in css[css.index(".versions-table { max-block-size: none; }") :]
    script = read_static("js", "components", "version-list.js")
    assert "col_validation" not in script and "validationCell" not in script
    assert 'class: "versions-line"' in script
    card = read_static("js", "components", "version-card.js")
    assert 'tile(t("ui.models.card.own_examples")' in card
    for language in ("en", "pt"):
        words = texts(language)
        assert "ui.models.card.own_examples" in words and "ui.models.versions.col_validation" not in words


def test_runs_hide_the_measure_column_until_a_run_has_a_measure_and_links_are_underlined_on_hover_only():
    script = read_static("js", "components", "run-list.js")
    assert "const showMeasure = runs.some(isMeasured);" in script
    assert 'key !== "measure" || showMeasure' in script and "ui.models.runs.not_measured_why" in script
    css = read_static("css", "models.css")
    assert ".run-history-table .btn-link, .versions-table .btn-link { text-decoration: none; }" in css
    assert "max-inline-size: 200px" in css
    for language in ("en", "pt"):
        assert "ui.models.runs.not_measured_why" in texts(language)


def test_the_number_tiles_use_the_system_face_and_a_speed_is_a_neutral_badge():
    css = read_static("css", "projects.css")
    tile = css[css.index(".metric-value {") :].splitlines()[0]
    assert "var(--mono)" not in tile and "tabular-nums" in tile
    models_css = read_static("css", "models.css")
    assert "var(--mono)" not in models_css[models_css.index(".box-tile .metric-value") :].splitlines()[0]
    picker = read_static("js", "components", "model-picker.js")
    assert 'badge-warn"' not in picker and 'speed === "good" ?' not in picker


def test_the_train_cards_stay_choosable_with_no_examples_and_the_learn_card_says_it_once_at_the_footer():
    picker = read_static("js", "components", "model-picker.js")
    assert "readOnly && /^few_/.test(unavailable?.key" in picker
    assert "familyReason(item, s.state, true)" in picker
    css = read_static("css", "models.css")
    assert ".side-actions { display: grid; gap: var(--space-2); justify-items: stretch;" in css
    assert "padding: var(--space-3) var(--space-4)" in css[css.index(".pick-row {") :].splitlines()[0]


def test_models_loading_has_the_shape_of_the_tab_that_opens():
    script = read_static("js", "pages", "models.js")
    assert "skeleton-row" in read_static("js", "shell", "loading.js")
    assert 'TABS.includes(expected) && expected !== "train" ? "rows" : "train"' in script
    assert ".skeleton-row { block-size: 2.5rem; }" in read_static("css", "models.css")


def test_the_auto_learn_block_is_one_box_and_long_class_lists_fold_into_a_plus_n_popover():
    row = read_static("js", "components", "auto-learn-row.js")
    assert "createPopover" in row and "ui.learn.auto.info" in row and "ui.learn.auto.on" not in row
    chips = read_static("js", "components", "train-panel.js")
    assert "MAX_CHIPS = 12" in chips and 'class: "chips-more-button"' in chips
    label = read_label_css()
    assert "inline-size: 96px" in label[label.index(".auto-every {") :].splitlines()[0]
    assert ".auto-pop .auto-row {" not in label  # one box, the same in the popover and in Models
    for lang in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parent.parent / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert "ui.learn.auto.on" not in texts and "ui.models.train.more_classes.other" in texts


def test_the_auto_learn_number_is_saved_when_it_is_left_not_on_every_keystroke():
    row = read_static("js", "components", "auto-learn-row.js")
    assert 's.input.addEventListener("input", () => typing(s));' in row
    assert 's.input.addEventListener("change", () => changed(s));' in row
    typing = row[row.index("function typing(s)") : row.index("function changed(")]
    assert "timer = window.setTimeout" not in typing and "validEvery(s);" in typing


def test_every_page_draws_its_loading_shape_after_150_ms_and_offers_a_retry_after_8_s(client):
    loading = read_static("js", "shell", "loading.js")
    assert "SHOW_AFTER_MS = 150" in loading and "SLOW_AFTER_MS = 8000" in loading
    assert "ui.loading.slow" in loading and "ui.retry" in loading
    for page, shape in (("data", "tiles"), ("label", "stage"), ("evaluate", "cards"), ("models", "rows")):
        assert f'"{shape}"' in read_static("js", "pages", f"{page}.js")
    # a page that was just drawn empty shows its shape at once, so it is never a title on a blank page (#1151)
    assert "delay = SHOW_AFTER_MS" in loading and "if (delay <= 0) {" in loading
    for page in ("data", "label", "evaluate", "models", "project"):
        assert re.search(r"startLoading\(.*, 0\);", read_static("js", "pages", f"{page}.js")), page
    page = client.get("/").text
    for name in ("data", "label", "evaluate"):
        assert f'<div class="loading-host" id="{name}-loading"></div>' in page
    assert "models-loading" not in page


def test_a_family_card_has_two_badges_one_line_and_the_rest_behind_details():
    picker = read_static("js", "components", "model-picker.js")
    assert 'el("summary", { text: t("ui.models.picker.details") })' in picker
    assert "SPEED_" not in picker and "badge-brand" in picker
    assert "badge-ok" not in picker and "badge-warn" not in picker
    assert 'LINE_TEXT = { memory: "ui.models.picker.line.memory"' in picker


def test_evaluate_without_reference_images_is_one_empty_state_that_opens_the_import_in_data():
    evaluate = read_static("js", "pages", "evaluate.js")
    assert (
        "if (!data.reference?.total) {" in evaluate and "drawNoReference(project, data.labeled)" in evaluate
    )
    assert '{ import: "labeled" }' in evaluate
    # a project with labeled images also offers to keep some of them (the dialog of the Data line)
    assert 'labeled > 0 ? el("a", { class: "btn btn-primary reserve-link"' in evaluate
    library = read_data_page()
    assert (
        'takeFlag("import", "labeled")' in library
        and "readQuery(window.location.hash)[key] === value" in library
    )
    assert 'startImport(s, "labeled")' in library


@needs_node
def test_a_family_that_learns_in_a_worker_uses_the_training_job_and_its_run_card():
    expression = (
        '[runsAsTraining({approach: "finetune", operations: {}}),'
        ' runsAsTraining({approach: "matching", operations: {fit: {where: "worker"}}}),'
        ' runsAsTraining({approach: "memory", operations: {fit: {where: "core"}}}), runsAsTraining(null),'
        ' runsAsTraining({functionality: "anomaly", approach: "normal_only",'
        ' operations: {fit: {where: "worker"}}})]'
    )
    found = node_json(("shell", "families.js"), "runsAsTraining", expression)
    assert found == [True, True, False, False, False]


def test_the_anomaly_type_learns_with_learn_and_lists_its_image_auroc_in_versions():
    card = read_static("js", "components", "version-card.js")
    assert 'return card.type === "anomaly";' in card
    assert 'if (status === "measured" && isAnomalyCard(card)) {' in card
    assert "rangeText(measure.auroc)" in card
    listing = read_static("js", "components", "version-list.js")
    assert "ui.models.versions.col_reference_anomaly" in listing
    assert "ui.models.versions.measured_anomaly" in card


def test_box_screen_e_key_corrects_in_review_and_toggles_errors_only_outside_it():
    """E corrects a suggestion in review; only outside review does it toggle the error layer."""
    screen = read_box_screen()
    # in a segmentation type E is the eraser (issue #226): the error layer keeps it in the types of boxes
    key_e = 'keyIs("box.errors", event) && !s.shaped && !event.repeat && !s.review.active()'
    assert key_e + " && !s.errorLayer.button.hidden" in screen


def test_a_run_that_started_on_its_own_names_the_setting_and_has_no_auto_chip():
    runs = read_static("js", "components", "run-list.js")
    assert 'run.origin === "auto" ? t("ui.learn.auto.title")' in runs
    assert "run-auto" not in runs and "ui.models.runs.origin.auto" not in runs


@needs_node
def test_the_device_control_offers_automatic_cpu_and_gpu_and_disables_what_the_family_cannot_use():
    devices = "[{id: 'cuda:0', kind: 'cuda'}, {id: 'cuda:1', kind: 'cuda'}, {id: 'cpu', kind: 'cpu'}]"
    gpu_only = "{devices: {cuda: 'good', mps: 'no', cpu: 'no'}}"
    cpu_only = "{devices: {cuda: 'no', mps: 'no', cpu: 'good'}}"
    expression = (
        f"[deviceOptions({devices}, null), deviceOptions({devices}, {gpu_only}),"
        f" deviceOptions({devices}, {cpu_only}),"
        " deviceOptions([{id: 'cpu', kind: 'cpu'}], null)]"
    )
    anything, gpu, cpu, alone = node_json(("shell", "families.js"), "deviceOptions", expression)
    assert [(item["key"], item["value"], item["reason"]) for item in anything] == [
        ("auto", "auto", None),
        ("cpu", "cpu", None),
        ("gpu", "cuda:0", None),
    ]
    assert gpu[1]["reason"] == "ui.models.train.device_for_family" and gpu[2]["value"] == "cuda:0"
    assert cpu[2]["reason"] == "ui.models.train.device_for_family" and cpu[1]["reason"] is None
    assert alone[2]["reason"] == "ui.models.train.device_none" and alone[0]["reason"] is None


def test_data_sends_a_project_of_objects_to_train_instead_of_asking_for_a_learning():
    """Boxes, polygons and masks learn in Models > Train; asking for a learning there failed (#1289)."""
    panel = read_static("js", "components", "learn-panel.js")
    data = read_data_page()
    act = panel.split("function act(s) {")[1].split("\n}")[0]
    assert "if (!s.toTrain) {" in act and "openTrain(s.projectId);" in act and "start(s, false);" in act
    assert "onclick: () => act(s) }" in panel and "onLearnOnce: () => act(s) }" in panel
    train = read_static("js", "components", "learn-train.js")
    assert 'writeSetting(`models_tab_${projectId}`, "train")' in train
    assert "toTrain: isObjectType(project.type)" in data
    assert "line.textContent = shown && !s.compact && !s.toTrain" in panel
    assert "button.title = t(`${trainKey(s.type)}.help`);" in panel
    assert 'SHAPE_TYPES.has(type) ? "ui.learn.to_train_shapes" : "ui.learn.to_train"' in train


def test_the_failure_of_a_learning_can_be_closed():
    """The failure has a Close button and goes when the next learning starts (#1289)."""
    panel = read_static("js", "components", "learn-panel.js")
    failure = panel.split("function paintFailure(s) {")[1].split("\n}")[0]
    assert 'onclick: () => dismissFailure(s) }, icon("close")' in failure
    dismiss = panel.split("function dismissFailure(s) {")[1]
    assert 'Object.assign(s, { failure: null, failureCode: "" });' in dismiss


def test_the_name_of_a_run_opens_its_card():
    """Clicking a run name selects it and brings its card into view with the focus on its title (#1296)."""
    runs = read_static("js", "components", "run-list.js")
    assert "text: runName(run), onclick: () => showCard(s, run.job) });" in runs
    show = runs.split("function showCard(s, job) {")[1].split("\n}")[0]
    assert "select(s, job);" in show and "title.focus({ preventScroll: true });" in show
    assert 'title.scrollIntoView({ block: "start", behavior: reducedMotion() ? "auto" : "smooth" });' in show


def test_the_toast_of_a_trained_version_says_where_the_suggestions_come_from():
    train = read_static("js", "components", "train-panel.js")
    assert "ui.models.train.done_pinned" in train and "ctx.info().current" in train
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{current}" in words["ui.models.train.done_pinned"]
        assert "{current}" not in words["ui.models.train.done"]
        assert "{model}" in words["ui.models.train.done_no_boxes"]


def test_the_toast_of_a_version_that_suggested_no_box_says_to_draw_them():
    train = read_static("js", "components", "train-panel.js")
    assert "ended.result?.levels" in train and 't("ui.models.train.done_no_boxes", { model })' in train


def test_a_review_answer_replaces_the_toast_of_the_one_before():
    toast = read_static("js", "shell", "toast.js")
    assert 'querySelectorAll(`.toast[data-group="${group}"]`)' in toast
    for name in ("box-review.js", "label-screen.js"):
        assert 'group: "review-answer"' in read_component(name)


def test_the_buttons_of_accept_in_batch_look_off_and_say_why_in_view():
    box = read_static("js", "components", "box-threshold.js")
    css = read_label_css()
    assert 'class: "threshold-why muted"' in box and 'aria-describedby", s.why.id' in box
    assert ".threshold-foot .btn:disabled { opacity: 0.55;" in css


def test_the_phone_layouts_of_train_and_review_fit_the_width():
    models = read_static("css", "models.css")
    label = read_label_css()
    assert (
        ".picker-top { flex-wrap: wrap; }" in models
        and ".picker-crumb, .picker-crumb-text { white-space: normal; overflow-wrap: anywhere;" in models
        and ".picker-summary { display: flex; flex-wrap: wrap;" in models
    )
    assert ".review-row-lower { grid-column: 1 / -1; flex-wrap: wrap;" in label
    assert ".review-row-lower { grid-column: 2;" not in label  # the levels no longer scroll inside a column


def test_no_text_names_the_machine_its_speed_or_a_local_path():
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{python}" not in words["error.export_not_installed"]
        assert "CPU" not in words["ui.models.group.cnn.when"]
    for manifest in (STATIC_DIR.parents[1] / "ml" / "families").glob("cls-memory-*/manifest.json"):
        assert "Custa mais tempo" not in manifest.read_text(encoding="utf-8")


def test_the_label_of_boxes_explains_an_empty_list_and_keeps_the_review_compact():
    screen = read_box_screen()
    assert "showListEmpty(s)" in screen and "ui.boxes.empty.held.action" in screen
    assert 'holder.dataset.review = "yes"' in screen  # the held notice shares the strip of the image
    threshold = read_static("js", "components", "box-threshold.js")
    assert "dock: () => dock(s)" in threshold and "is-skeleton" in threshold
    assert "export const DENSE_FROM = 3;" in read_static("js", "components", "label", "label-config.js")
    css = read_label_css()
    assert ".label-layout[data-empty] .label-rail" in css
    assert "@media (min-width: 1100px)" in css and ".threshold-count.is-skeleton" in css
    assert "grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--space-2); }" in css
    assert "max-block-size: 46vh" not in css


def test_the_hint_of_the_missing_images_is_an_estimate_and_says_when_the_project_has_too_few():
    threshold = read_static("js", "components", "box-threshold.js")
    assert "more > left" in threshold and "ui.boxreview.likely.beyond" in threshold
    for language in ("pt", "en"):
        path = STATIC_DIR.parents[1] / "i18n" / f"{language}.json"
        words = json.loads(path.read_text(encoding="utf-8"))
        assert "ui.boxreview.likely.beyond" in words
        assert "pelo menos" not in words["ui.boxreview.likely.more.other"]
        assert "at least" not in words["ui.boxreview.likely.more.other"]


def test_the_type_switch_stays_on_phones_as_a_row_of_the_top_bar():
    css = read_static("css", "shell.css")
    assert ".topbar-type { order: 10; flex: 1 0 100%; }" in css
    assert "min-block-size: 44px" in css[css.index(".topbar-type .type-switcher > button {") :]


def test_the_runs_table_has_seven_columns_and_names_map50_for_boxes():
    """The origin lives in the card, the time a run took is not shown; the start is only a day."""
    script = read_static("js", "components", "run-list.js")
    assert "col_duration" not in script and '["duration"' not in script and '["origin"' not in script
    assert "formatDay(" in script and "ui.models.runs.col_measure_map" in script
    assert 'return "ui.models.runs.measure_note_map"' in script and "text: t(measureNoteKey(runs))" in script
    for language in ("en", "pt"):
        assert "mAP50" in texts(language)["ui.models.runs.col_measure_map"]
        assert "macro-F1" not in texts(language)["ui.models.runs.measure_note_map"]
        assert "AUROC" in texts(language)["ui.models.runs.measure_note_auroc"]
        assert "macro-F1" not in texts(language)["ui.models.runs.measure_note_auroc"]


@needs_node
def test_a_segmentation_run_with_no_measure_yet_is_named_by_what_its_family_answers_with():
    expression = (
        "[primaryOf(null, ['region_probs']).key, primaryOf(null, ['instance_masks']).key,"
        " primaryOf(null, ['image_scores']).key, primaryOf(null).key,"
        " primaryOf(null, ['region_probs']).estimate, primaryOf(null, ['boxes']).key]"
    )
    keys = node_json(("components", "run-list.js"), "primaryOf", expression)
    assert keys == [
        "ui.evaluate.region.miou",
        "ui.evaluate.mask.map",
        "ui.evaluate.macro",
        "ui.evaluate.macro",
        None,
        "ui.evaluate.box.map",
    ]


@needs_node
def test_a_segmentation_run_names_its_own_measure_in_the_tile_the_note_and_the_column():
    regions = "{status: 'none', primary: 'miou', output: 'region_probs', n: {images: 8}}"
    masks = "{status: 'measured', primary: 'map50', output: 'instance_masks', n: {images: 8}, map50: {value: 0.5}}"  # noqa: E501 (JavaScript)
    boxes = "{status: 'none', primary: 'map50', n: {images: 8}}"
    measured = (
        "{status: 'measured', primary: 'miou', output: 'region_probs', n: {images: 8}, miou: {value: 0.7}}"  # noqa: E501 (JavaScript)
    )
    expression = (
        f"[primaryOf({regions}).key, primaryOf({masks}).key, primaryOf({boxes}).key,"
        f" primaryOf({measured}).estimate.value,"
        f" measureNoteKey([{{measure: {regions}}}]), measureNoteKey([{{measure: {masks}}}])]"
    )
    keys = node_json(("components", "run-list.js"), "primaryOf, measureNoteKey", expression)
    assert keys == [
        "ui.evaluate.region.miou",
        "ui.evaluate.mask.map",
        "ui.evaluate.box.map",
        0.7,
        "ui.models.runs.measure_note_miou",
        "ui.models.runs.measure_note_map",
    ]
    assert "ui.models.runs.col_measure_miou" in read_static("js", "components", "run-list.js")
    for language in ("en", "pt"):
        assert "mIoU" in texts(language)["ui.models.runs.col_measure_miou"]
        assert "mIoU" in texts(language)["ui.models.runs.measure_note_miou"]
        assert "mAP50" not in texts(language)["ui.models.runs.measure_note_miou"]


def test_a_device_the_family_cannot_use_keeps_its_reason_for_the_keyboard_and_the_screen_reader():
    panel = read_static("js", "components", "train-panel.js")
    assert (
        '"aria-disabled": item.reason ? "true" : null' in panel
        and '"aria-describedby": item.reason ? `train-device-${item.key}-why` : null' in panel
    )
    assert "disabled: item.reason" not in panel


def test_evaluate_and_compare_use_one_metric_face_and_see_errors_is_next_to_the_version():
    boxes = read_static("js", "components", "evaluate-boxes.js")
    compare = read_static("js", "components", "compare-panel.js")
    page = read_static("js", "pages", "evaluate.js")
    css = read_static("css", "models.css")
    assert (
        "metric-value mono" not in boxes and "metric-value mono" not in compare and "num mono" not in compare
    )
    assert "box-tile-main .metric-value" not in css and "difference-track" not in css
    assert 'role: "img"' in compare and "chip chip-note" in compare and "chip-warn" not in compare
    assert "errorsButton" in page and "ui.evaluate.errors.see" in boxes and "classId" in page
    assert "errors-entry" not in boxes
    for language in ("en", "pt"):
        assert "ui.evaluate.errors.see" in texts(language)
        assert texts(language)["ui.models.versions.measured_boxes"].startswith("mAP50")


def test_evaluate_without_a_version_says_so_and_links_to_models():
    evaluate = read_static("js", "pages", "evaluate.js")
    assert "if (cards.length === 0) {" in evaluate and "drawNoVersions(project)" in evaluate
    assert evaluate.index("if (cards.length === 0) {") < evaluate.index("if (!data.reference?.total) {")
    assert 'projectHref(project.id, "models")' in evaluate
    for lang in ("pt", "en"):
        texts = json.loads((STATIC_DIR.parent.parent / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert all(texts[f"ui.evaluate.none.{key}"] for key in ("title", "text", "go"))


def test_evaluate_is_drawn_again_when_the_language_changes():
    """The router draws Evaluate again with the new language, as its script writes the body (#936)."""
    router = read_static("js", "main.js")
    language = router[router.index('"cl:language"') :]
    assert '["overview", "settings", "models", "evaluate"].includes(route.section)' in language


def test_label_of_boxes_has_the_learn_button_and_the_auto_learn_bar_of_classification():
    """The boxes screen fills the header slots and its empty state focuses the button (#937)."""
    boxes = read_box_screen()
    assert 's.q("#label-learn").append(s.learn.button)' in boxes
    assert 's.q("#label-auto").append(s.learn.autoBar)' in boxes
    assert 's.q("#label-learn-card").append(s.learn.card)' in boxes
    assert "toTrain: isObjectType(s.project.type)" in boxes  # objects learn in Models > Train, as in Data
    assert 's.learn.button.querySelector("button")?.focus()' in boxes
    assert 'document.querySelector("#label-learn button")' not in boxes
    assert "s.learn.refreshTexts();" in boxes and "s.learn.refresh();" in boxes


def test_every_not_measured_dead_end_links_to_the_keep_to_measure_dialog():
    """The dead ends open the Data dialog, which sends the share or the images (#608)."""
    for parts in (
        ("components", "train-panel.js"),
        ("components", "version-card.js"),
        ("components", "evaluate-measure.js"),
        ("pages", "evaluate.js"),
    ):
        script = read_static("js", *parts)
        assert "reserve-link.js" in script, parts
    link = read_static("js", "components", "reserve-link.js")
    assert 'reserve: "1"' in link and "ui.models.boxrun.reserve" in link
    dialog = read_static("js", "components", "reserve-dialog.js")
    assert "labels/reserve" in dialog and "labels/promote" in dialog and "actionLabel" in dialog
    # issue #1148: the share says what it keeps, and warns when a class stays too small to measure, before
    assert "labels/reserve/preview?percent=" in dialog and "ui.reference.reserve.too_few" in dialog
    assert 'select.addEventListener("change", () => chooseShare(' in dialog
    library = read_data_page()
    assert 'takeFlag("reserve", "1")' in library and "startReserveShare" in library
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="selection-reserve"' in page
    for language in ("en", "pt"):
        for key in ("ui.reference.reserve.button", "ui.reference.reserve.confirm", "error.not_reservable"):
            assert key in texts(language)


@needs_node
def test_the_share_to_keep_names_the_classes_that_would_be_too_few_to_measure():
    names = '{c1: "circle", c2: "square"}'
    expression = (
        "[shareSummary({images: 9, per_class: {c2: 3, c1: 3}, kept: {c1: 3, c2: 12, c3: 0}, floor: 10},"
        f" {names}).short, shareSummary({{images: 3, per_class: {{c1: 3}}, kept: {{c1: 3}}, floor: null}},"
        f" {names}).short,"
        f" shareSummary({{images: 0, per_class: {{}}, kept: {{}}, floor: 10}}, {names}).short]"
    )
    summaries = node_json(("components", "reserve-dialog.js"), "shareSummary", expression)
    # a class below the floor is named; one that reaches it, or keeps nothing, is not; no floor, no warning
    assert summaries == [["circle"], [], []]


@needs_node
def test_a_typed_share_to_keep_is_a_whole_number_from_5_to_90():
    expression = "['5', ' 90 ', '20', '4', '91', '12.5', '1e1', '', 'abc', '-10'].map(parseShare)"
    shares = node_json(("components", "reserve-dialog.js"), "parseShare", expression)
    assert shares == [5, 90, 20, None, None, None, None, None, None, None]
    dialog = read_static("js", "components", "reserve-dialog.js")
    assert "const SHARES = [10, 20, 30, 40, 50];" in dialog
    assert 'value: OTHER, text: t("ui.reference.reserve.other")' in dialog
    assert 't("ui.reference.reserve.typed_invalid", form.range)' in dialog and "if (body === null)" in dialog
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text("utf-8"))
        assert (
            "{min}" in texts["ui.reference.reserve.typed_invalid"]
            and "{max}" in texts["ui.reference.reserve.typed"]
        )


@needs_node
def test_a_choice_of_a_family_shows_the_text_its_manifest_gives_it():
    spec = "{enum: [4, 8], 'x-enum-labels': {'4': {pt: 'quatro', en: 'four'}}}"
    expression = f"[optionLabel({spec}, 4), optionLabel({spec}, 8), optionLabel({{enum: ['a']}}, 'a')]"
    labels = node_json(("shell", "families.js"), "optionLabel", expression)
    assert labels == ["four", "8", "a"]
    assert "text: optionLabel(spec, option)" in read_static("js", "components", "param-form.js")


def test_train_waits_for_examples_and_no_card_shows_what_was_measured_on_this_machine():
    """No weights question without examples, no time or size measured here, no lost compare job (#608)."""
    train = read_static("js", "components", "train-panel.js")
    assert "start.disabled = blocked || total === 0" in train and "start.title = total === 0" in train
    card = read_static("js", "components", "version-card.js")
    assert "formatBytes" not in card and "formatDuration" not in card
    assert "durationOf" not in read_static("js", "components", "run-list.js")
    compare = read_static("js", "components", "compare-panel.js")
    assert "measureStatus(ctx.info().models.find" in compare and "reserveLink()" in compare
    for language in ("en", "pt"):
        assert "m{a}" in texts(language)["error.models_not_comparable"]
        for key in ("ui.models.runs.col_duration", "ui.models.card.took", "ui.models.card.weights"):
            assert key not in texts(language)


def test_add_classes_of_the_overview_opens_settings_on_the_field_and_deleting_speaks_plainly():
    page = read_static("js", "pages", "project.js")
    assert 'focus: "classes"' in page and 'readQuery(window.location.hash).focus === "classes"' in page
    for language in ("en", "pt"):
        for key in ("ui.project.danger.body", "ui.project.delete_recover"):
            assert not re.search(r"folder|pasta|workspace", texts(language)[key], re.IGNORECASE), (
                language,
                key,
            )


def test_delete_project_texts_do_not_promise_a_trash_the_app_cannot_open():
    """No text of the delete flow says the project goes to a trash or can be restored (#828)."""
    for language in ("en", "pt"):
        data = texts(language)
        for key in (
            "ui.project.menu.delete",
            "ui.project.delete_confirm",
            "ui.project.deleted",
            "ui.project.danger.body",
            "ui.project.delete_recover",
        ):
            assert not re.search(r"trash|lixeira", data[key], re.IGNORECASE), (language, key)


def test_the_mask_option_follows_the_types_of_the_project_not_the_one_on_view():
    """Detection first in a project that also has Segmentation still offers the masks (#827)."""
    types = read_static("js", "shell", "types.js")
    assert "export function offersMasks(project)" in types
    assert "ids.some((id) => SHAPE_TYPES.has(id) || id === ANOMALY)" in types
    library = read_data_page()
    assert "masks: offersMasks(s.project)" in library
    assert "folderDialog(project.id, tasks, (job) => followJob(s, job), offersMasks(project)," in library


def test_files_with_no_possible_mask_are_not_asked_about_masks_and_the_option_speaks_plainly():
    """Issue #1203: five photos dropped on a project with Segmentation got a long, technical mask option."""
    library = read_data_page()
    assert "masks: offersMasks(s.project) && mayHoldMasks(files)," in library
    for language in ("en", "pt"):
        words = texts(language)
        assert "segmenta" not in words["ui.data.folder.masks"].lower()
        help_text = words["ui.data.folder.masks_help"]
        assert len(help_text) < 160 and "_mask" not in help_text and "PNG" not in help_text, language


@needs_node
def test_only_a_file_that_shares_its_name_with_another_may_be_a_mask():
    def holds(*names):
        files = ", ".join(json.dumps({"name": name}) for name in names)
        return node_json(("components", "dropped-files.js"), "mayHoldMasks", f"mayHoldMasks([{files}])")

    assert not holds("a.jpg", "b.png", "c.tif")  # photos only
    assert holds("a.jpg", "a.png") and holds("Part0.jpg", "Part0_label.bmp") and holds("x.JPG", "x_MASK.PNG")
    assert not holds("a_mask.jpg", "a.jpg")  # a JPEG is never a mask


def test_a_project_without_segmentation_is_not_asked_about_masks_when_it_imports_or_exports():
    """Classification alone has no mask option in the labeled import or the class folders export (#885)."""
    labeled = read_labeled_dialog()
    assert "detectMasks: offersMasks(project) && " in labeled
    assert 'masksRow.hidden = state.kind !== "folder" || !offersMasks(project);' in labeled
    assert "const masksRow2 = offersMasks(s.project) ?" in labeled
    export = read_static("js", "components", "export-dialog.js")
    assert "hidden: boxes || !offersMasks(project)" in export
    assert "masks: !boxes && offersMasks(project) && s.masks.checked" in export


def test_the_first_drag_on_a_box_image_draws_and_the_how_to_shows_with_no_box_yet():
    """The default tool draws; the strip of an image with no box carries the one-time hint (#608)."""
    box = read_box_screen()
    assert (
        'const DEFAULT_TOOL = "box"' in box and 'const firstTool = shaped ? "polygon" : DEFAULT_TOOL;' in box
    )
    assert "setTool(s, s.firstTool)" in box
    assert "pressed: tool.id === s.firstTool" in box and "toolBeforeDraw: firstTool" in box
    assert "firstBoxHint(s, current, true)" in box and "firstBoxHint(s, current)" in box


def test_every_progress_counts_against_the_images_a_person_can_label():
    # the Label header, Overview, Data, the task rows and the jobs leave out the images kept to measure
    scope = read_static("js", "components", "label-scope.js")
    assert "export async function readProjectSummary(base)" in scope
    assert "labelableImages(summary.total_images, summary.reference?.total ?? 0)" in scope
    for name in ("box-screen.js", "label-screen.js"):
        assert "readProjectSummary(" in read_component(name)
    for name in ("task-list.js", "project-summary.js"):
        assert "labelableImages(task.images, task.references ?? 0)" in read_static("js", "components", name)
    assert "labelableImages(s.projectImages," in read_data_page()
    assert "progressBar(counts.labeled, work)" in read_static("js", "components", "project-summary.js")


def test_a_label_screen_asks_for_the_summary_once_while_it_opens():
    """Issue #1123: the numbers of the scope and the review buckets come from one `labels/summary`."""
    scope = read_static("js", "components", "label-scope.js")
    opening = scope.split("export async function readOpening(base, project, scope, classIds, includeHeld)")[1]
    opening = opening.split("\n}\n")[0]
    assert opening.count("/labels/summary") == 1 and "summaryQuery(null, classIds, includeHeld)" in opening
    assert "readLabelSummary(base, scope, classIds, includeHeld)" in opening  # a task or a job: its own scope
    assert "export function summaryQuery(scope, classIds, includeHeld)" in read_static(
        "js", "components", "review-scope.js"
    )
    boxes = read_component("box-open.js")
    open_scope = boxes.split("export async function openScope(s)")[1].split("export function initReview(s)")[
        0
    ]
    assert "readOpening(s.base, s.project, s.scope, s.classIds, s.includeHeld)" in open_scope
    assert "s.counts = reviewOf(opening.review);" in open_scope
    assert "readReview(" not in boxes and "readSummary(" not in boxes
    assert "await" not in boxes.split("export function initReview(s)")[1]
    assert (
        "  initReview(s);\n" in read_component("box-screen.js").split("export async function mountBoxes")[1]
    )
    classes = read_static("js", "components", "label", "label-init.js")
    load = classes.split("export async function loadSummary(s)")[1].split("\n}\n")[0]
    assert (
        "readOpening(s.base, s.project, s.scope, s.classIds, false)" in load
    )  # this review never counts held
    assert "s.review = opening.review?.suggestions ?? null;" in load
    assert "loadReview" not in classes and "readReview(" not in classes and "readSummary(" not in classes
    mount = read_static("js", "components", "label", "label-screen.js").split(
        "export async function mountLabel"
    )[1]
    assert mount.index("initReview(s);") < mount.index(
        "await loadSummary(s)"
    )  # the classes of the route first


def test_the_label_placeholder_stays_until_the_numbers_are_read():
    """Issue #1123: the page shows the shape of the screen, not an empty page, while the summary is read."""
    assert 'startLoading(root.querySelector("#label-loading"), "stage", restart, 0)' in read_static(
        "js", "pages", "label.js"
    )
    hide = '#label-loading").hidden = true;'
    open_scope = read_component("box-open.js").split("export async function openScope(s)")[1]
    load = read_static("js", "components", "label", "label-init.js").split(
        "export async function loadSummary(s)"
    )[1]
    for body in (open_scope.split("export function initReview")[0], load.split("\n}\n")[0]):
        assert body.count(hide) == 2, body  # after the answer, and before the error
        assert body.index("readOpening(") < body.index(hide) < body.index("showLabelError(")
        assert body.rindex(hide) > body.index("showLabelError(")
    assert hide not in read_static("js", "components", "label", "label-screen.js")


def test_the_summary_after_an_edit_is_read_as_before():
    """Issue #1123 shares only the request of the opening; a refresh reads both again."""
    for path in (("boxes", "box-data.js"), ("label", "label-review.js")):
        refresh = read_static("js", "components", *path).split("export async function refreshSummary(s)")[1]
        assert "s.summary = await readSummary(s);" in refresh and "await readReview(s)" in refresh, path


def test_the_segment_that_is_off_stays_focusable_and_says_why_in_view():
    """Without a model the segment is aria-disabled, with a visible reason and a link to Learn (#381)."""
    review = read_static("js", "components", "review-filter.js")
    assert (
        '"aria-disabled": disabled ? "true" : null' in review and "learnNote.hidden = canReview(s)" in review
    )
    assert "disabled," not in review.split("function segmentButton")[1].split("function levelChip")[0]
    assert "paintLegend(s);" in read_label_screen()


def test_suggestions_without_a_version_turn_the_review_segment_on_and_hide_the_learn_hint():
    """Suggestions of a deleted version still count as suggestions to review (#1282)."""
    review = read_static("js", "components", "review-filter.js")
    helper = review.split("function canReview(s)")[1].split("}")[0]
    assert '"to_review"' in helper and '"held_back"' in helper and "s.hasModel" in helper
    assert 'segment === "review" && !canReview(s)' in review
    assert "Learn" not in texts("pt")["ui.review.empty.go_learn"]


def test_the_label_screen_keeps_its_toasts_above_its_toolbar_and_the_queue_total_is_written_again():
    """The Undo message is anchored here too (#382) and a restored row quotes the total (#386)."""
    assert 'anchorToasts(q(s, ".label-toolbar"), s.signal)' in read_label_screen()
    queue = read_static("js", "components", "label-queue.js")
    assert 's.list.children[index].setAttribute("aria-label", describe(s, s.items[index], index))' in queue
    assert queue.index("s.total += 1;") < queue.index("s.list.insertBefore(buildBox(s, image, at)")


def test_the_kept_to_measure_chip_has_a_count_and_goes_away_at_zero():
    """The chip of Data carries the number and the sentence shows while it is on (#379)."""
    bar = read_static("js", "components", "filter-bar.js")
    assert 'referenceCount !== 0 || filter.kind === "reference"' in bar and "setReferenceCount(count)" in bar
    assert "note.hidden = data.total + data.seen > 0 && !active" in read_static(
        "js", "components", "reference-bar.js"
    )


def test_a_detection_run_card_never_draws_the_epoch_and_loss_tiles():
    """A run of the type detection has the card of steps even before its first step (#620)."""
    assert 'run.type === "detection" || typeof run.step === "string"' in read_static(
        "js", "components", "run-detail.js"
    )


def test_the_review_bar_wraps_and_the_toast_stays_above_the_toolbar():
    label = read_label_css()
    assert ".box-threshold { display: flex; flex-wrap: wrap;" in label
    assert (
        "@container (max-width: 800px)" in label
        and ".label-current > .suggest-chip { flex: 0 0 auto;" in label
    )
    toast = read_static("js", "shell", "toast.js")
    assert "new MutationObserver(place)" in toast  # the toolbar can move when the bar below it grows a row


def test_on_a_phone_the_toasts_stay_above_the_answers_of_a_review():
    toast = read_static("js", "shell", "toast.js")
    assert 'const ANSWER_ROW = ".label-current:has(.answer-buttons)";' in toast
    assert '"--toast-lift"' in toast and 'document.addEventListener("scroll", place' in toast
    assert 'removeProperty("--toast-lift")' in toast
    assert "inset-block-end: var(--toast-lift, 4.5rem)" in read_static("css", "shell.css")


def test_an_undo_toast_goes_away_with_its_screen():
    toast = read_static("js", "shell", "toast.js")
    main = read_static("js", "main.js")
    assert "export function dismissActionToasts()" in toast and "WITH_ACTION" in toast
    assert "dismissActionToasts();" in main and "screenOf(window.location.hash)" in main


def test_the_tasks_table_of_a_phone_has_no_sideways_scroll():
    css = read_static("css", "data.css")
    assert "@media (max-width: 600px) {\n  .tasks-table, .tasks-table tbody { display: block; }" in css


def test_the_device_hint_follows_the_device_chosen():
    train = read_static("js", "components", "train-panel.js")
    assert "ui.models.train.device_help_cpu" in train and "ui.models.train.device_help_gpu" in train


def test_the_error_layer_opens_after_the_queue_exists():
    screen = read_box_screen()
    assert screen.index("s.queue = createLabelQueue(") < screen.index(
        "s.errorLayer.setModel(s.loadedModel);  // after"
    )


def test_the_classes_of_boxes_have_their_own_intro():
    panel = read_static("js", "components", "class-panel.js")
    assert 'BOX_TYPES.has(type) ? "ui.project.classes.intro_boxes"' in panel
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "normal" not in words["ui.project.classes.intro_boxes"]


def test_the_final_detection_fixes_stay_in_the_scripts():
    """No literal null in a step, no masks option for boxes, never a version against itself (#621)."""
    picker = read_static("js", "components", "model-picker.js")
    assert "? [el(" in picker and "stepSize.replaceChildren(null" not in picker
    for name in ("task-dialogs.js", "folder-dialog.js"):
        assert "offerMasks" in read_static("js", "components", name)
    assert "SHAPE_TYPES.has(id)" in read_static("js", "shell", "types.js")
    compare = read_static("js", "components", "compare-panel.js")
    assert "function keepApart(s)" in compare and "option.disabled" in compare


def test_show_everything_and_the_segment_pressed_again_show_every_image():
    # issue #1364: pressed while on, Show everything went back to the segment instead of showing every image
    source = read_static("js", "components", "review-filter.js")
    assert "onclick: () => s.onEverything() })" in source and "beforeEverything" not in source
    assert "onclick: () => pickSegment(s, segment, chosen, disabled)," in source
    pick = source[source.index("function pickSegment(") : source.index("function levelChip(")]
    assert "if (chosen && s.onEverything) {" in pick and "s.onEverything();" in pick
    review = read_static("js", "components", "data", "data-review.js")
    start = review.index("export function onEverything(s)")
    everything = review[start : review.index("export function openInLabel")]
    for cleared in ("s.filter = ALL;", "s.tags = NO_TAGS;", "s.ids = [];", "s.imageSearch.clear();"):
        assert cleared in everything and "showFilter(s);" in everything
    shown = review[review.index("function showFilter(s)") : review.index("export function applyReview(")]
    assert "keepSegmentInRoute(s.filter);" in shown
    state = read_static("js", "components", "data", "data-state.js")
    assert "segmentFromRoute(window.location.hash)" in state and "keepSegmentInRoute(filter, false);" in state
    css = read_label_css()
    assert '.review-everything[aria-pressed="true"] { background: var(--brand-soft)' in css


def test_the_box_screen_remembers_its_segment_and_shows_loading_not_empty():
    screen = read_box_screen()
    assert "export function startSegment(saved, counts)" in screen
    assert "writeSetting(s.segmentKey, state.segment)" in screen
    assert "startSegment(readSetting(s.segmentKey), s.counts)" in screen
    assert 't(loading ? "ui.loading" : "ui.label.queue.empty")' in screen
    assert "dataset.loading = String(s.firstLoad && index < 0)" in screen
    assert '.label-work[data-loading="true"] .label-canvas' in read_label_css()


def test_undo_toasts_replace_each_other_and_chips_stay_inside_the_image():
    screen = read_box_screen()
    assert screen.count("group: UNDO_GROUP") == 3
    fit = read_static("js", "components", "chip-fit.js")
    assert 'chip.classList.add("is-flip")' in fit
    assert 'keepChipsInside(s.surface, ".box-chip")' in read_component("box-editor.js")
    assert 'keepChipsInside(s.surface, ".sg-tag")' in read_component("box-review.js")
    assert ".box-chip.is-flip, .sg-tag.is-flip" in read_static("css", "overlays.css")


@needs_node
def test_enter_accepts_the_selected_suggestion_whatever_the_tool_and_adds_a_box_only_with_nothing_to_answer():
    """Issue #629: with the Box tool (the default) Enter added a stray box instead of accepting."""
    expression = (
        "[enterAction({suggestion: true, boxSelected: false, tool: 'box'}),"
        " enterAction({suggestion: true, boxSelected: false, tool: 'select'}),"
        " enterAction({suggestion: false, boxSelected: false, tool: 'box'}),"
        " enterAction({suggestion: true, boxSelected: true, tool: 'box'}),"
        " enterAction({suggestion: false, boxSelected: false, tool: 'select'})]"
    )
    shown = node_json(("components", "box-keys.js"), "enterAction", expression)
    assert shown == ["accept", "accept", "add", "add", None]
    screen = read_box_screen()
    # the Correct state keeps the suggestion active, so Enter accepts the moved box as corrected
    assert (
        '(isEnter(event) && !event.shiftKey && enter(s) === "accept")' in screen
        and 'enter(s) === "add"' in screen
    )
    assert 's.editor.tool() !== "box"' not in screen


@needs_node
def test_mark_complete_waits_while_a_suggestion_of_the_image_has_no_answer():
    """Issue #629: Complete left the suggestion pending, so the image was complete and still in To review."""
    expression = (
        "[completeBlocker(true, {shown: 1, total: 1}), completeBlocker(true, {shown: 0, total: 2}),"
        " completeBlocker(true, {shown: 0, total: 0}), completeBlocker(false, {shown: 1, total: 1})]"
    )
    shown = node_json(("components", "box-keys.js"), "completeBlocker", expression)
    assert shown == ["shown", "hidden", None, None]
    screen = read_box_screen()
    assert "completeBlocker(complete, s.review.tally())" in screen
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for blocker in ("shown", "hidden"):
            for form in ("one", "other"):
                assert "{count}" in words[f"ui.boxes.complete.pending.{blocker}.{form}"]


def test_the_review_strip_names_what_accept_in_bulk_takes_and_hints_the_correct_keys():
    """Issue #629: the button said "all" but takes the Likely boxes; Correct had no visible hint."""
    for language, likely in (("en", "Likely"), ("pt", "Prováveis")):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert likely in words["ui.boxreview.accept_all"]
        assert "Enter" in words["ui.boxreview.editing"] and "Esc" in words["ui.boxreview.editing"]
        assert "Enter" in words["ui.boxreview.hint"]
    screen = read_box_screen()
    assert '"muted current-how current-editing"' in screen
    css = read_label_css()
    assert ".label-current:has(.current-editing) > .threshold-actions { display: none; }" in css


def test_the_bulk_accept_buttons_stay_in_the_strip_whatever_is_selected():
    """Issue #629: they moved between the strip and the bar with the selection, so the image jumped."""
    screen = read_box_screen()
    assert "  if (s.wide.matches) {" in screen and "holder.append(s.threshold.actions);" in screen
    assert 's.wide.matches && holder.dataset.review === "yes"' not in screen
    css = read_label_css()
    assert ".box-threshold .threshold-range { order: 2; flex: 1 1 120px;" in css


@needs_node
def test_a_corner_dragged_past_the_opposite_edge_flips_the_box_and_keeps_the_minimum_size():
    # issue #630: the box collapsed to a sliver at the edge instead of following the pointer
    expression = (
        '[resizeBox([0.2, 0.2, 0.2, 0.2], "se", -0.3, -0.3, 0.01, 0.01),'
        ' resizeBox([0.2, 0.2, 0.2, 0.2], "nw", 0.3, 0.3, 0.01, 0.01),'
        ' resizeBox([0.2, 0.2, 0.2, 0.2], "e", -0.1, 0, 0.01, 0.01),'
        ' resizeBox([0.2, 0.2, 0.2, 0.2], "e", -0.2, 0, 0.01, 0.01),'
        ' resizeBox([0.2, 0.2, 0.2, 0.2], "w", 0.9, 0, 0.01, 0.01),'
        ' resizeBox([0.2, 0.2, 0.2, 0.2], "s", 0, 0.1, 0.01, 0.01)]'
    )
    box_editor = ("components", "boxes", "box-geometry.js")
    flipped, other, same, edge, clamped, grown = node_json(box_editor, "resizeBox", expression)
    assert [round(value, 6) for value in flipped] == [0.1, 0.1, 0.1, 0.1]
    assert [round(value, 6) for value in other] == [0.4, 0.4, 0.1, 0.1]
    assert [round(value, 6) for value in same] == [0.2, 0.2, 0.1, 0.2]
    assert [round(value, 6) for value in edge] == [0.2, 0.2, 0.01, 0.2]
    assert [round(value, 6) for value in clamped] == [0.4, 0.2, 0.6, 0.2]
    assert [round(value, 6) for value in grown] == [0.2, 0.2, 0.2, 0.3]


def test_the_header_progress_bar_fills_to_the_labeled_share_in_every_type():
    """The bar beside "9 of 15 labeled (60%)" stayed empty when no class was counted (No object, #1297)."""
    progress = read_static("js", "components", "label-progress.js")
    assert "const share = total > 0 ? Math.min(100, (100 * labeled) / total) : 0;" in progress
    assert '{ class: "progress-fill", style: `inline-size: ${share}%`' in progress
    assert "const plain = Math.max(0, labeled - counted);" in progress
    assert 'class: "progress-seg progress-plain"' in progress
    css = read_label_css()
    assert ".progress-fill { display: flex; flex: none; min-inline-size: 4px; overflow: hidden; }" in css
    assert ".progress-plain { --c: var(--brand); }" in css  # a token: right in the light and the dark theme


def test_the_counters_follow_an_edit_and_say_what_they_count():
    # issue #630: the tabs and the class counters lagged a second behind the edit
    screen = read_box_screen()
    recount = screen[screen.index("export function recount(s, before, after) {") :]
    recount = recount[: recount.index("\n}\n")]
    assert "s.picker.setCounts(s.summary.per_class)" in recount
    assert "s.reviewFilter.setCounts(s.counts, s.loadedModel)" in recount
    assert "title = words(hint)" in read_static("js", "components", "label-progress.js")
    assert "title: s.words(s.hint)" in read_static("js", "components", "class-picker.js")


def test_the_rows_of_the_shapes_list_carry_a_number_and_a_size():
    # issue #630: rows read "pedestrian, pedestrian" with nothing to tell them apart
    shapes = read_static("js", "components", "shape-list.js")
    assert 'class: "shape-meta muted"' in shapes and "ui.boxes.shapes.number" in shapes


def test_the_buttons_of_a_shape_row_are_named_with_its_number_and_the_details_wrap():
    """Two rows of one class had the same eye and "more" names, and the size was cut by an ellipsis (#856)."""
    shapes = read_static("js", "components", "shape-list.js")
    assert 'words("ui.boxes.hide_one", { name, number })' in shapes
    assert 'words("ui.boxes.more_one", { name, number })' in shapes
    assert "title: `${name} ${number}, ${sizeOf(box)}`" in shapes
    css = read_label_css()
    assert ".shape-name { min-inline-size: 0; overflow-wrap: anywhere;" in css
    assert ".shape-meta { display: inline-block;" in css
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("hide_one", "more_one"):
            assert "{number}" in texts[f"ui.boxes.{key}"] and "{number}" in texts[f"ui.shapes.{key}"]


def test_the_errors_toggle_has_a_name_and_a_count_in_the_plural():
    # issue #630: an unlabeled eye icon, and "1 of 1 boxes"
    layer = read_static("js", "components", "box-error-layer.js")
    assert 'icon("warning")' in layer and 'button.title = words("ui.labelerrors.hint"' in layer
    assert "count: tally.total" in read_static("js", "components", "box-threshold.js")


def test_the_status_filters_of_the_labeled_tab_wrap_on_a_phone_instead_of_hiding_the_last_chip():
    css = read_label_css()
    phone = css[css.index("@media (pointer: coarse) {") :]
    rule = next(line for line in phone.splitlines() if line.strip().startswith(".review-statuses {"))
    assert "nowrap" not in rule and "overflow-x" not in rule  # a scroller cut "No object" with no cue (#888)


def test_a_phone_keeps_the_review_levels_in_one_row_and_the_boxes_bar_in_two_rows():
    css = read_label_css()
    # one row of four chips, not a 2 x 2 grid
    assert ".review-levels { display: flex; flex-wrap: nowrap;" in css
    # the zoom buttons are shown, only the reading is not
    assert "#label-zoom, #label-clear { display: none; }" in css
    assert ".label-toolbar > .toolbar-break { order: 2; flex: 0 0 100%;" in css
    # the errors toggle shares row two with undo, redo, more and Mark complete: it never stands alone on a row
    assert ".label-toolbar > #label-errors { order: 4; }" in css
    assert ".label-toolbar > .label-complete { order: 5;" in css
    assert "toolbar-gap toolbar-break" in read_static("..", "templates", "index.html")
    # nothing floats over the photo but the current label: the name line is above it, the rail is a column
    assert ".label-stage-head { grid-row: 2;" in css
    assert ".label-rail { position: absolute" not in css


def test_a_resize_that_changes_the_layout_closes_the_drawer():
    sidebar = read_static("js", "shell", "sidebar.js")
    assert 'window.addEventListener("resize"' in sidebar and "layoutKey()" in sidebar


RUN_ROWS = """[
  {state: "done", family: "f", variant: "nano", device: "cpu", started: "2026-01-01T10:00:00Z",
   finished: "2026-01-01T10:10:00Z", epochs: 10, support: {images: 6}},
  {state: "done", family: "f", variant: "nano", device: "cpu", started: "2026-01-01T09:00:00Z",
   finished: "2026-01-01T09:20:00Z", epochs: 10, support: {images: 6}},
  {state: "done", family: "f", variant: "nano", device: "cuda:0", started: "2026-01-01T08:00:00Z",
   finished: "2026-01-01T08:01:00Z", epochs: 10, support: {images: 6}},
  {state: "failed", family: "f", variant: "nano", device: "cpu", started: "2026-01-01T07:00:00Z",
   finished: "2026-01-01T07:00:05Z", epochs: 1, support: {images: 6}},
  {state: "done", family: "f", variant: "base", device: "cpu", started: "2026-01-01T06:00:00Z",
   finished: "2026-01-01T09:00:00Z", epochs: 1, support: {images: 1}}
]"""


@needs_node
def test_the_estimate_comes_from_finished_runs_of_the_same_family_variant_and_device():
    expression = (
        f"[pastRate({RUN_ROWS}, {{family: 'f', variant: 'nano', kind: 'cpu', auto: 'cpu'}}),"
        f" pastRate({RUN_ROWS}, {{family: 'f', variant: 'nano', kind: 'cuda', auto: 'cpu'}}),"
        f" pastRate({RUN_ROWS}, {{family: 'f', variant: 'small', kind: 'cpu', auto: 'cpu'}}),"
        " estimateSeconds(15, 12, 20), estimateSeconds(null, 12, 20), estimateSeconds(15, 0, 20),"
        " runRate({started: 'x', finished: 'y', epochs: 1, support: {images: 1}})]"
    )
    names = "pastRate, estimateSeconds, runRate"
    rates = node_json(("shell", "train-estimate.js"), names, expression)
    assert rates == [15, 1, None, 3600, None, None, None]  # the median of 10 and 20 s per image and epoch


def test_the_train_side_says_a_slow_cpu_and_the_estimate_of_the_project():
    panel = read_static("js", "components", "train-panel.js")
    assert "family?.devices?.[kind] ===" in panel and "pastRate(s.feed.runs()" in panel
    assert "ui.models.train.slow_device" in panel  # a GPU the family marks slow warns too
    assert "drawPace(s, boxes ? state.support : total)" in panel


def test_label_of_a_segmentation_type_opens_the_workspace_of_shapes_with_the_polygon_tool():
    page = read_static("js", "pages", "label.js")
    assert "BOX_TYPES.has(project.type) || SHAPE_TYPES.has(project.type)" in page
    assert "drawTypeSoon" not in page
    notice = read_static("js", "components", "type-soon.js")
    assert 'page === "label"' not in notice and "ui.type_soon.text.label" not in notice
    tools = read_static("js", "components", "label-tools.js")
    assert "segmentation: SHAPE_TOOLS" in tools and "instance_segmentation" not in tools
    assert '{ id: "polygon", icon: "polygon", label: "ui.label.tool.polygon"' in tools
    screen = read_box_screen()
    assert 'const firstTool = shaped ? "polygon" : DEFAULT_TOOL;' in screen
    assert "s.editor = s.shaped ? createPolygonEditor({" in screen and "shapes: s.shaped" in screen
    # P, M and the walk of the points only in a segmentation type; B only in a type of boxes
    assert '...(s.shaped ? polygonKeys(s) : [{ ...pageKey("box.box")' in screen
    assert "...(s.shaped ? [...segmentKeys(s), ...brushKeys(s), ...drawingKeys(s)] : [])," in screen
    assert "say(known.key)" in screen and 't("ui.boxes.' not in screen
    assert "polygon:" in read_static("js", "shell", "icons.js")
    draw = read_static("js", "components", "draw-mode.js")
    assert 'polygon: "ui.label.tool.polygon_short"' in draw and 'polygon: "polygon"' in draw
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert not {"ui.type_soon.title.label", "ui.type_soon.text.label"} & set(texts)


@needs_node
def test_the_geometry_of_polygons_finds_rings_edges_snaps_and_holes():
    square = "[[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]"
    hole = "[[0.2, 0.2], [0.3, 0.2], [0.3, 0.3], [0.2, 0.3]]"
    scale = "{width: 1000, height: 1000}"
    expression = (
        f"[ringBounds({square}).map((v) => Math.round(v * 100) / 100),"
        f" Math.round(ringArea({square}) * 100) / 100,"
        f" insideShape({{points: {square}, holes: [{hole}]}}, {{x: 0.25, y: 0.25}}),"
        f" insideShape({{points: {square}, holes: [{hole}]}}, {{x: 0.4, y: 0.4}}),"
        f' shapesUnder([{{id: "big", points: {square}, holes: []}},'
        f' {{id: "small", points: {hole}, holes: []}}], {{x: 0.25, y: 0.25}}),'
        f" nearestEdge({square}, [0.3, 0.105], {scale}).index,"
        f" snapPoint([0.503, 0.104], [{{points: {square}}}], {scale}, 8, false),"
        f" snapPoint([0.3, 0.104], [{{points: {square}}}], {scale}, 8, false),"
        f" snapPoint([0.3, 0.104], [{{points: {square}}}], {scale}, 8, true).kind,"
        f" clampPoint([0.003, 1.2], {scale}, 6), clampPoint([0.5, 0.5], {scale}, 6),"
        f" withVertex({square}, 0, [0.3, 0.1]).length, edgeMiddle({square}, 0),"
        f" moveRings([{square}], 0.9, 0)[0][1][0],"
        f" canCut({{points: {square}, holes: []}}, {hole}),"
        f" canCut({{points: {square}, holes: [{hole}]}}, {hole}),"
        f" canCut({{points: {square}, holes: []}}, [[0.4, 0.4], [0.9, 0.4], [0.9, 0.9]]),"
        f" ringPath([[0, 0], [0.5, 0], [0.5, 0.5]], {{width: 200, height: 100}})]"
    )
    names = (
        "ringBounds, ringArea, insideShape, shapesUnder, nearestEdge, snapPoint, clampPoint, withVertex,"
        " edgeMiddle, moveRings, canCut, ringPath"
    )
    shown = node_json(("components", "shapes", "polygon-geometry.js"), names, expression)
    assert shown == [
        [0.1, 0.1, 0.4, 0.4],
        0.16,
        False,  # inside the hole: not on the polygon
        True,
        ["small", "big"],  # the smallest shape under the pointer first
        0,  # the top edge
        {"point": [0.5, 0.1], "kind": "vertex"},  # within 8 px of a vertex
        None,  # near an edge, but edges do not snap unless asked
        "edge",
        [0, 1],  # on the border within 6 px, and kept on the image
        [0.5, 0.5],
        5,
        [0.3, 0.1],
        1,  # the move stops at the right edge of the image
        True,
        False,  # a hole on another hole
        False,  # a hole that leaves the polygon
        "M0 0L100 0L100 50Z",
    ]


@needs_node
def test_the_polygon_tool_closes_on_the_first_vertex_or_a_double_click_and_never_under_three_points():
    expression = (
        "[polygonClick({count: 4, onFirst: true, double: false}),"
        " polygonClick({count: 2, onFirst: true, double: false}),"
        " polygonClick({count: 3, onFirst: false, double: true}),"
        " polygonClick({count: 1, onFirst: false, double: true}),"
        " polygonClick({count: 0, onFirst: false, double: false}), vertexKey(1, 4), readVertexKey('2:7'),"
        ' shapeDrawOrder([{id: "a", kind: "mask", bbox: [0, 0, 0.1, 0.1]}, {id: "b", kind: "polygon",'
        " points: [[0, 0], [1, 0], [1, 1]], holes: []}]).map((item) => item.id)]"
    )
    shown = node_json(
        ("components", "shapes", "polygon-helpers.js"),
        "polygonClick, vertexKey, readVertexKey, shapeDrawOrder",
        expression,
    )
    assert shown == ["close", "short", "close", "add", "add", "1:4", [2, 7], ["b", "a"]]
    editor = read_polygon_editor()
    # the rubber band is solid at 60 %, the first vertex closes, Ctrl suspends the snap, a finger has 44 px
    assert 'svg("path", { class: "poly-band", d: band })' in editor
    assert "place(s, point, event.ctrlKey || event.metaKey)" in editor and "TOUCH_HIT_PX / 2" in editor
    css = read_static("css", "overlays.css")
    assert ".poly-band { stroke: color-mix(in srgb, var(--c) 60%, transparent);" in css
    assert ".poly-ring-selected { stroke: var(--selected-on-canvas);" in css
    assert (
        ".poly-hatch-white { fill: var(--handle-fill); }" in css
        and ".poly-hatch-black { fill: var(--handle-ring); }" in css
    )


def test_a_cut_starts_only_on_a_polygon_and_says_so_before_any_point_is_drawn():
    editor = read_polygon_editor()
    assert 'if (s.mode === "cut" && !startCut(s, point)) {' in editor
    # none selected: the polygon under the first point is selected; none there: the HUD says why
    assert "function startCut(s, point) {" in editor and "select(s, id);" in editor
    assert 'say(s, selected === null ? "ui.shapes.cut.no_target" : "ui.shapes.cut.outside");' in editor
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "ui.shapes.cut.no_target" in texts and "ui.shapes.hud.cut" in texts


@needs_node
def test_a_segmentation_session_reads_and_writes_polygons_and_keeps_masks_untouched():
    out = (
        '{rev: 3, complete: false, absent: [], objects: [{id: "o1", kind: "polygon", class: "c1",'
        ' points: [[0.1, 0.2], [0.4, 0.2], [0.3, 0.6]], holes: [], source: "human", occluded: true},'
        ' {id: "o2", kind: "mask", class: "c2", bbox: [0.5, 0.1, 0.2, 0.3], area: 0.03, png: "masks/x.png"},'
        ' {id: "o3", kind: "box", class: "c1", bbox: [0, 0, 0.1, 0.1]}]}'
    )
    expression = (
        f"[stateFrom({out}, true).boxes.map((item) => [item.id, item.kind, item.class_id,"
        " item.bbox.map((v) => Math.round(v * 10) / 10)]),"
        f" stateFrom({out}).boxes.map((item) => item.id),"
        f" stateFrom({out}, true).boxes.map(shapeBody),"
        " rounded({boxes: [{kind: 'polygon', points: [[0.1234567, 0.5]],"
        " holes: [[[0.3333333, 0.1]]]}]}).boxes[0].points[0][0]]"
    )
    shown = node_json(("components", "box-session.js"), "stateFrom, shapeBody, rounded", expression)
    assert shown[0] == [
        ["o1", "polygon", "c1", [0.1, 0.2, 0.3, 0.4]],
        ["o2", "mask", "c2", [0.5, 0.1, 0.2, 0.3]],
    ]
    assert shown[1] == ["o3"]  # a type of boxes reads only boxes
    assert shown[2] == [
        {
            "id": "o1",
            "class_id": "c1",
            "kind": "polygon",
            "source": "human",
            "occluded": True,  # a flag the person set is sent, the two that are off are sent as off
            "truncated": False,
            "difficult": False,
            "points": [[0.1, 0.2], [0.4, 0.2], [0.3, 0.6]],
            "holes": [],
        },
        {"id": "o2", "class_id": "c2", "kind": "mask", "source": "human"},  # no pixels: the stored mask stays
    ]
    assert shown[3] == 0.123457
    session = read_static("js", "components", "box-session.js")
    assert '`${s.base}/labels/${imageId}/${s.shapes ? "shapes" : "boxes"}`' in session


def test_a_fine_tuning_calls_its_split_the_checking_examples_and_says_they_are_not_the_measure():
    """Issue #1198: one word for the examples set aside while it trains, never "validation"."""
    detail = read_static("js", "components", "run-detail.js")
    assert "...splitNote(run.split)" in detail and "ui.models.run.split_why" in detail
    assert 'family?.approach === "finetune" ? splitNote(run.split)' in read_static(
        "js", "components", "run-list.js"
    )
    assert "splitNote(card.split)" in read_static("js", "components", "version-card.js")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key, text in texts.items():
            if key.startswith(("ui.models.run.", "ui.models.chart.", "ui.models.card.")):
                words = re.sub(r"\{[^}]*\}", "", text).lower()  # the name of a parameter is not a word
                assert "validation" not in words and "validaç" not in words, key
        assert "measure" in texts["ui.models.run.split_why"] or "medir" in texts["ui.models.run.split_why"]


def test_detection_training_says_that_only_complete_images_teach_and_label_says_what_complete_does():
    """Issue #1200: a person who drew a box is never told there are none; Complete is explained."""
    panel = read_static("js", "components", "train-panel.js")
    assert (
        "words.none_open && s.ctx.inProgress > 0" in panel and panel.count("noExamples(s, words)") == 3
    )  # the function and its two uses
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("ui.models.train.no_boxes_complete", "ui.models.train.no_objects_complete"):
            assert texts[key] and texts[key] != texts[key.replace("_complete", "")]
        assert "{shown}" in texts["ui.models.train.in_progress.other"]
        assert (
            "Complete" in texts["ui.models.train.in_progress.other"]
            or "completa" in texts["ui.models.train.in_progress.other"]
        )
        assert texts["ui.boxes.footer.not_complete"] != texts["ui.boxes.footer.not_complete"].split(":")[0]


def test_a_job_that_started_again_after_a_restart_says_so_in_activity_and_in_the_run():
    """Issue #1190: `resumed` of the job is a sentence in the Activity row and in the card of the run."""
    activity = read_static("js", "shell", "activity.js")
    assert (
        'job.resumed > 0 ? el("span", { class: "activity-phase muted", text: t("ui.activity.restarted") })'
        in activity
    )
    detail = read_static("js", "components", "run-detail.js")
    assert (
        "t(key)" in detail
        and "ui.models.run.restarted_ended" in detail
        and detail.count("...restartedNote(run)") == 2
    )
    assert "...restartedNote(run)" in read_static("js", "components", "run-list.js")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.activity.restarted"] and texts["ui.models.run.restarted"]
        assert (
            "version" not in texts["ui.models.run.restarted_ended"]
            and "versão" not in texts["ui.models.run.restarted_ended"]
        )


def test_the_train_screen_shows_progress_and_cancel_beside_the_button_and_says_what_a_cancel_kept():
    """Issue #1197: fine-tuning shows its state next to Train, and a cancelled run says nothing was lost."""
    panel = read_static("js", "components", "train-panel.js")
    assert (
        'el("div", { class: "side-actions" }, s.working, s.start' in panel
        and "paintWorking(s, found);" in panel
    )
    assert 'found.state === "cancelled" ? t("ui.models.runs.cancelled_note")' in panel
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{done}" in texts["ui.models.train.working"] and "{total}" in texts["ui.models.train.working"]


def test_the_hints_of_the_label_screen_say_shapes_in_a_segmentation_type():
    # issue #1112: the hints outside `ui.boxes.*` that said "box" for a segmentation type
    words = read_static("js", "components", "shape-words.js")
    for hint in (
        "ui.label.progress.hint",
        "ui.picker.count_hint",
        "ui.review.segment_hint.labeled",
        "ui.status.hint.in_progress",
        "ui.status.empty.in_progress",
        "ui.labelerrors.hint",
        "ui.evaluate.errors.kind.extra",
    ):
        assert f'"{hint}"' in words
        for language in ("en", "pt"):
            texts = json.loads(
                (STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8")
            )
            shaped = texts["ui.shapes." + hint.removeprefix("ui.")]
            assert "box" not in shaped.lower() and "caixa" not in shaped.lower(), hint
            if hint != "ui.labelerrors.hint" or language == "pt":  # the en hint has no box word to replace
                assert "box" in texts[hint].lower() or "caixa" in texts[hint].lower(), hint
    for path, call in (
        (("components", "label-progress.js"), "words(hint)"),
        (
            ("components", "review-filter.js"),
            's.words(s.boxes ? "ui.review.segment_hint.labeled" : "ui.review.segment_hint.labeled_image")',
        ),
        (("components", "review-filter.js"), "s.words(`ui.status.hint.${status}`)"),
        (("components", "review-empty.js"), "words(`ui.status.empty.${status}`)"),
    ):
        assert call in read_static("js", *path), call
    assert "words: s.say" in read_static("js", "components", "boxes", "box-build.js")
    # the picker hands `words` on to its state, and the error layer words its hint and its summary
    picker = read_static("js", "components", "class-picker.js")
    assert "words = t," in picker and "onCreate, words, hint, describe" in picker
    layer = read_static("js", "components", "box-error-layer.js")
    assert 'words("ui.labelerrors.hint"' in layer and "words(`ui.evaluate.errors.kind." in layer
    assert "onChange: () => undefined,\n    words: s.say," in read_static(
        "js", "components", "boxes", "box-build.js"
    )


def test_the_hints_of_classification_and_anomaly_speak_of_classes_not_boxes():
    """Issue #1217: the progress line and the class counts of a type without boxes say nothing of boxes."""
    init = read_static("js", "components", "label", "label-init.js")
    assert 'hint: "ui.label.progress.hint_image"' in init
    build = read_static("js", "components", "boxes", "box-build.js")
    assert 'hint: "ui.label.progress.hint"' in build and 'hint: "ui.picker.count_hint"' in build
    assert 'hint = "ui.picker.count_hint_image"' in read_static("js", "components", "class-picker.js")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key in ("ui.label.progress.hint_image", "ui.picker.count_hint_image"):
            lowered = texts[key].lower()
            assert not any(word in lowered for word in ("box", "caixa", "complet")), key


def test_the_labeled_tab_of_an_image_type_does_not_speak_of_boxes():
    # issue #1172: classification and anomaly have no boxes, so the tooltip of Labeled has its own words
    filter_source = read_static("js", "components", "review-filter.js")
    assert (
        's.boxes ? "ui.review.segment_hint.labeled" : "ui.review.segment_hint.labeled_image"' in filter_source
    )
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        hint = texts["ui.review.segment_hint.labeled_image"]
        assert "box" not in hint.lower() and "caixa" not in hint.lower() and "shape" not in hint.lower()


@needs_node
def test_a_segmentation_type_says_shapes_where_boxes_says_boxes():
    expression = (
        '[shapeKey("ui.boxes.delete"), shapeKey("ui.boxes.count"), shapeKey("ui.boxes.redo"),'
        ' shapeKey("ui.close"), shapeKey("ui.draw.peek")]'
    )
    shown = node_json(("components", "shape-words.js"), "shapeKey", expression)
    # without the texts loaded no key has a text: every key stays itself (the browser loads them)
    assert shown == ["ui.boxes.delete", "ui.boxes.count", "ui.boxes.redo", "ui.close", "ui.draw.peek"]
    words = read_static("js", "components", "shape-words.js")
    assert "hasText(other) || hasText(`${other}.other`)" in words
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        for key, text in texts.items():
            box_key = key.replace("ui.shapes.", "ui.boxes.", 1)
            draw_key = (
                key.replace("ui.shapes.draw.", "ui.draw.", 1) if key.startswith("ui.shapes.draw.") else ""
            )
            if key.startswith("ui.shapes.") and (box_key in texts or draw_key in texts):
                assert "box" not in text.lower() and "caixa" not in text.lower(), key
    draw = read_static("js", "components", "draw-mode.js")
    assert "words: options.words ?? t" in draw and 'words("ui.draw.enter_hint")' in draw
    assert 'say("ui.draw.two_taps")' in read_box_screen()
    shapes = read_static("js", "components", "shape-list.js")
    assert "words = t }" in shapes and 't("ui.boxes.' not in shapes


MASK_NAMES = (
    "workSize, bitsFrom, unpack, stampSegment, fullResolution, fillHoles, fillInside, combine, bitsHas,"
    " bitsExtent, maskChanged, stepSize, clampSize, sizeOfSlider, sliderOfSize, presetSize, smoothPoint,"
    " ringOffset"
)


@needs_node
def test_a_painted_mask_is_saved_pixel_for_pixel_as_it_is_shown():
    expression = (
        "(() => { const grid = workSize(40, 30); const values = new Uint8Array(grid.width * grid.height);"
        " const box = stampSegment(values, grid, [10, 10], [25, 12], 3);"
        " const bits = bitsFrom(values, {x: 0, y: 0, w: grid.width, h: grid.height}, grid);"
        " const full = fullResolution(bits);"
        " const small = workSize(40, 30, 300); const few = new Uint8Array(small.width * small.height);"
        " stampSegment(few, small, [5, 5], [12, 6], 2);"
        " const half = bitsFrom(few, {x: 0, y: 0, w: small.width, h: small.height}, small);"
        " const big = fullResolution(half);"
        " const near = (i) => few[Math.floor(Math.floor(i / 40) / 2) * 20 + Math.floor((i % 40) / 2)];"
        " return [grid.scale, box !== null, bits.count > 0, full.every((v, i) => v === values[i]),"
        " [small.width, small.height], big.reduce((a, b) => a + b, 0) === 4 * half.count,"
        " big.every((v, i) => v === near(i)), bitsHas(bits, 10, 10), bitsHas(bits, 39, 29),"
        " JSON.stringify(bits) === JSON.stringify(bits.key)]; })()"
    )
    shown = node_json(("components", "shapes", "mask-pixels.js"), MASK_NAMES, expression)
    # the PNG of a save is the grid at the size of the image:
    # equal on a full grid, nearest-neighbour on a reduced one
    assert shown == [1, True, True, True, [20, 15], True, True, True, False, True]


@needs_node
def test_holes_fill_and_alt_click_fills_only_inside_a_closed_outline():
    expression = (
        "(() => { const grid = workSize(30, 30); const values = new Uint8Array(900);"
        " const sides = [[[5, 5], [20, 5]], [[20, 5], [20, 20]], [[20, 20], [5, 20]], [[5, 20], [5, 5]]];"
        " for (const [a, b] of sides) { stampSegment(values, grid, a, b, 1); }"
        " const ring = bitsFrom(values, {x: 0, y: 0, w: 30, h: 30}, grid);"
        " const full = fillHoles(ring); const inside = fillInside(ring, 12, 12);"
        " const gap = new Set([4 * 30 + 12, 5 * 30 + 12, 6 * 30 + 12]);"
        " const open = bitsFrom(values.map((v, i) => (gap.has(i) ? 0 : v)), {x: 0, y: 0, w: 30, h: 30},"
        " grid);"
        " const cut = combine(full, ring, 'subtract'); const joined = combine(ring, cut, 'union');"
        " return [full.count > ring.count, inside.count === full.count, fillInside(ring, 5, 5),"
        " fillInside(ring, 25, 25), fillInside(open, 12, 12), fillHoles(cut) === cut,"
        " joined.count === full.count, combine(ring, ring, 'subtract'),"
        " bitsExtent(full).area === full.count / 900]; })()"
    )
    shown = node_json(("components", "shapes", "mask-pixels.js"), MASK_NAMES, expression)
    assert shown == [True, True, None, None, None, True, True, None, True]


@needs_node
def test_a_save_sends_the_pixels_of_a_mask_only_when_they_changed():
    expression = (
        "(() => { const grid = workSize(4, 4); const whole = {x: 0, y: 0, w: 4, h: 4};"
        " const a = bitsFrom(new Uint8Array(16).fill(1), whole, grid);"
        " const b = bitsFrom(new Uint8Array(16).fill(1), whole, grid);"
        " return [maskChanged({bits: a}, null), maskChanged({bits: a}, {bits: a}),"
        " maskChanged({bits: b}, {bits: a}), maskChanged({png: 'x.png'}, {png: 'x.png'}),"
        " maskChanged({png: 'x.png'}, {png: 'x.png', bits: a}),"
        " maskChanged({png: 'y.png'}, {png: 'x.png'})]; })()"
    )
    shown = node_json(("components", "shapes", "mask-pixels.js"), MASK_NAMES, expression)
    # an undo back to the stored mask sends the stored pixels again: the server has the painted ones
    assert shown == [True, False, True, False, True, True]


@needs_node
def test_the_brush_size_steps_presets_and_ring_follow_the_design():
    expression = (
        "[stepSize(24, true, false), stepSize(24, true, true), stepSize(24, false, false),"
        " stepSize(300, true, true), stepSize(1, false, false), stepSize(2, true, false),"
        " clampSize(1, 1), clampSize(500, 1), clampSize(300, 2),"
        " sizeOfSlider(0), sizeOfSlider(1000), sizeOfSlider(sliderOfSize(24)),"
        " presetSize('M', 2), presetSize('L', 0.1),"
        " smoothPoint([0, 0], [10, 0], 0), smoothPoint([0, 0], [10, 0], 2),"
        " ringOffset(30, 0, 56), ringOffset(200, 0, 56)]"
    )
    shown = node_json(("components", "shapes", "mask-pixels.js"), MASK_NAMES, expression)
    assert shown == [28, 36, 21, 300, 1, 3, 4, 300, 200, 1, 300, 24, 16, 300, [10, 0], [5, 0], 56, -56]


def test_the_brush_lives_in_the_polygon_workspace_with_its_keys_and_texts():
    screen = read_box_screen()
    assert "...(s.shaped ? [...segmentKeys(s), ...brushKeys(s), ...drawingKeys(s)] : [])" in screen
    assert 'pageKey("box.brush")' in screen and "brush.penToggle()" in screen and "brush.penMove(" in screen
    assert 'keyIs("box.errors", event) && !s.shaped' in screen  # E is the eraser there, not the error layer
    assert "semantic:" not in screen  # one segmentation type: the brush paints each object
    assert "maskPng: (imageId, item, before) => s.editor.maskPng(" in screen
    editor = read_polygon_editor()
    assert "createMaskBrush(" in editor and "createMaskLayer(" in editor
    brush = read_shapes_group("brush")
    assert "ringOffset(" in brush
    assert 'showToast(t("ui.brush.phone_hint"), { timeout: UNDO_TOAST_MS, group: DRAW_HINT })' in screen
    css = read_static("css", "overlays.css")
    assert ".brush-ring.is-eraser" in css and ".brush-ring.is-tiny" in css
    assert "image-rendering: pixelated" in css
    texts = {
        language: json.loads(
            (STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for language in ("en", "pt")
    }
    assert "ui.brush.protect" not in texts["en"] and "ui.brush.protect" not in texts["pt"]
    assert texts["en"]["ui.brush.holes"] == "Fill holes"
    assert texts["pt"]["ui.brush.holes"] == "Preencher buracos"
    assert texts["en"]["ui.brush.alt_hint"] == "Alt+click: fill inside outline"
    for key in re.findall(r'"(ui\.brush\.[a-z_.]+)"', brush + editor + screen):
        assert key in texts["en"] and key in texts["pt"], key


def test_answering_the_last_suggestion_keeps_the_image_open_until_it_is_marked_complete():
    screen = read_box_screen()
    assert 'q("#label-advance")' in screen
    assert 'q(s, "#label-advance")' in read_label_screen()
    said = screen[screen.index("export function sayAllAnswered") :]
    assert '"ui.boxreview.all_answered"' in said[: said.index("\n}\n")]
    for name in ("function rejectSuggestion", "function answerSuggestion", "function acceptAll"):
        body = screen[screen.index("export " + name) :]
        body = body[: body.index("\n}\n")]
        assert "sayAllAnswered(s)" in body and "s.queue.move(1)" not in body, name


SAM_NAMES = "candidateKey, decodeBody, isDrag, isWide, preparingText, relativeBox, stepCandidate"


@needs_node
def test_click_to_segment_names_the_candidates_and_walks_them():
    expression = (
        "[[0, 1, 2].map((index) => candidateKey(index, 3)), candidateKey(0, 1),"
        " stepCandidate(2, 1, 3), stepCandidate(0, -1, 3), stepCandidate(0, 1, 0)]"
    )
    shown = node_json(("components", "shapes", "sam-helpers.js"), SAM_NAMES, expression)
    assert shown == [
        ["ui.sam.candidate.part", "ui.sam.candidate.piece", "ui.sam.candidate.whole"],
        "ui.sam.candidate.single",
        0,
        2,
        0,
    ]


@needs_node
def test_click_to_segment_tells_a_click_from_a_box_and_writes_the_prompts():
    expression = (
        "[isDrag([0, 0], [3, 2]), isDrag([0, 0], [4, 3]), relativeBox([0.8, -0.2], [0.2, 0.5]),"
        " decodeBody('i1', [{point: [0.1, 0.2], positive: true},"
        " {point: [0.3, 0.4], positive: false}], null),"
        " decodeBody('i1', [], [0, 0, 1, 1], 'mobilesam')]"
    )
    shown = node_json(("components", "shapes", "sam-helpers.js"), SAM_NAMES, expression)
    assert shown == [
        False,
        True,
        [0.2, 0, 0.8, 0.5],
        {"image_id": "i1", "component": "sam21", "points": [[0.1, 0.2, 1], [0.3, 0.4, 0]]},
        {"image_id": "i1", "component": "mobilesam", "points": [], "box": [0, 0, 1, 1]},
    ]


@needs_node
def test_click_to_segment_says_about_n_seconds_only_when_measured_and_warns_on_a_wide_mask():
    expression = "[preparingText(null), preparingText(0), preparingText(7.6).key, isWide(0.81), isWide(0.8)]"
    shown = node_json(("components", "shapes", "sam-helpers.js"), SAM_NAMES, expression)
    assert shown[0] == {"key": "ui.sam.preparing.unknown", "params": {}} and shown[1] == shown[0]
    assert shown[2:] == ["ui.sam.preparing.about", True, False]


def test_click_to_segment_is_a_tool_of_the_segmentation_types_with_its_keys_and_texts():
    sam = read_shapes_group("sam")
    editor = read_polygon_editor()
    screen = read_box_screen()
    assert "createMaskSam(" in editor and "segment: segmentService(s)," in screen
    assert "s.editor.segmentImage?.(image.id, s.queue.itemAt(index + 1)?.id ?? null);" in screen
    assert 'window.addEventListener("pagehide", () => closeSegment(s), { signal });' in screen
    assert 'navigator.sendBeacon?.("/api/ml/sam/close")' in screen
    # a label of the person is never changed: an accepted mask is a new object
    assert "const list = [...s.host.shapes(), made];" in sam and "semantic" not in sam
    assert 'source: "human"' in sam
    # "Best guess" only when the server rated every candidate (best is null otherwise)
    assert "if (index === s.best) {" in sam
    draw = read_static("js", "components", "draw-mode.js")
    assert 'segment: "ui.label.tool.segment_short"' in draw and 'segment: "segment"' in draw
    assert "segment:" in read_static("js", "shell", "icons.js")
    css = read_static("css", "overlays.css")
    assert ".sam-marker.is-negative::before" in css and "var(--prompt-box)" in css
    assert "--ok" not in css.split("click-to-segment (components/shapes/mask-sam.js")[1]
    assert "--danger" not in css.split("click-to-segment (components/shapes/mask-sam.js")[1]
    texts = {
        language: json.loads(
            (STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for language in ("en", "pt")
    }
    assert texts["en"]["ui.sam.best"] == "Best guess" and texts["pt"]["ui.sam.best"] == "Melhor palpite"
    assert texts["en"]["ui.sam.hud.alt"] == "Alt+click: add −"
    for key in re.findall(r'"(ui\.(?:sam|label\.tool\.segment)[a-z_.]*)"', sam + editor + screen + draw):
        assert all(key in found or f"{key}.other" in found for found in texts.values()), key


CONVERT_NAMES = "polygonBits, simplifyOutline, simplifyRing"


@needs_node
def test_a_polygon_becomes_the_pixels_whose_centres_it_holds_and_a_hole_stays_empty():
    expression = (
        "(() => { const grid = { width: 10, height: 10 };"
        " const square = polygonBits({ points: [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]] }, grid);"
        " const ring = polygonBits({ points: [[0, 0], [1, 0], [1, 1], [0, 1]],"
        " holes: [[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]]] }, grid);"
        " return [[square.x, square.y, square.w, square.h, square.count], ring.count,"
        " polygonBits({ points: [[0.51, 0.51], [0.52, 0.51], [0.52, 0.52]] }, grid)]; })()"
    )
    shown = node_json(("components", "shapes", "polygon-convert.js"), CONVERT_NAMES, expression)
    assert shown == [[2, 2, 4, 4, 16], 100 - 16, None]


@needs_node
def test_simplify_keeps_the_corners_and_drops_the_vertices_inside_the_tolerance():
    expression = (
        "(() => { const edge = [[0, 0], [5, 0.2], [10, 0], [10, 10], [0, 10]];"
        " const tiny = [[0, 0], [1, 0], [0, 1]];"
        " return [simplifyRing(edge, 0.5), simplifyRing(edge, 0), simplifyRing(edge, 0.1).length,"
        " simplifyRing(tiny, 5),"
        " simplifyOutline([[[0, 0], [0.5, 0.01], [1, 0], [1, 1], [0, 1]]], 1,"
        " { width: 100, height: 100 })]; })()"
    )
    shown = node_json(("components", "shapes", "polygon-convert.js"), CONVERT_NAMES, expression)
    assert shown[0] == [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert len(shown[1]) == 5 and shown[2] == 5 and shown[3] == [[0, 0], [1, 0], [0, 1]]
    assert shown[4] == [[[0, 0], [1, 0], [1, 1], [0, 1]]]


@needs_node
def test_click_to_segment_keeps_a_candidate_as_polygons_with_their_own_ids_and_outline():
    expression = (
        "(() => { const part = { points: [[0, 0], [0.5, 0.001], [1, 0], [1, 1], [0, 1]], holes: [] };"
        " const made = polygonsOf([part, part], { width: 100, height: 100 }, 'c001', idsFrom('o3', 2));"
        " return [idsFrom('o3', 3), idsFrom('o1', 0), made.map((item) => [item.id, item.kind, item.class_id,"
        " item.source, item.points.length, item.outline[0].length, item.tolerance])]; })()"
    )
    names = SAM_NAMES + ", idsFrom, polygonsOf"
    shown = node_json(("components", "shapes", "sam-helpers.js"), names, expression)
    assert shown[:2] == [["o3", "o4", "o5"], []]
    assert shown[2] == [
        ["o3", "polygon", "c001", "human", 4, 5, 0.5],
        ["o4", "polygon", "c001", "human", 4, 5, 0.5],
    ]


def test_the_polygon_strip_converts_to_a_mask_and_simplifies_what_came_from_a_mask():
    editor = read_polygon_editor()
    sam = read_shapes_group("sam")
    screen = read_box_screen()
    assert (
        'commit(s, s.shapes.map((shape) => (shape.id === polygon.id ? made : shape)), "convert");' in editor
    )
    assert 'kind !== "simplify"' in editor  # an edited polygon no longer follows its traced outline
    assert 's.simplifySlider.addEventListener("change"' in editor  # one undo step per release
    assert "s.service.outline({ image_id: target, png: item.png })" in sam
    assert 'readSetting(KEEP_KEY, "mask")' in sam
    assert "outline: (body) => api(`${path}/outline`" in screen
    css = read_label_css()
    assert ".poly-convert" in css and "min-block-size: 36px" in css
    texts = {
        language: json.loads(
            (STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for language in ("en", "pt")
    }
    assert (
        texts["en"]["ui.shapes.convert"] == "Convert to mask"
        and texts["pt"]["ui.shapes.convert"] == "Converter em máscara"
    )
    assert (
        texts["en"]["ui.sam.keep.polygon"] == "Polygon" and texts["pt"]["ui.sam.keep.polygon"] == "Polígono"
    )
    keys = re.findall(
        r'"(ui\.(?:shapes\.(?:convert|simplif|done\.(?:convert|simplify))|sam\.keep|sam\.outline_failed|sam\.accepted_polygon)[a-z_.]*)"',
        editor + sam,
    )
    assert keys
    for key in keys:
        assert key in texts["en"] and key in texts["pt"], key


@needs_node
def test_a_mask_gets_an_outline_that_is_the_same_width_on_screen_at_any_zoom():
    expression = (
        "(() => { const values = Uint8Array.from([1, 1, 1, 1, 1, 1, 1, 1, 1]);"
        " const edges = [];"
        " for (let row = 0; row < 3; row += 1) { for (let column = 0; column < 3; column += 1) {"
        " edges.push(onEdge(values, 3, 3, column, row, 1)); } }"
        " const hole = Uint8Array.from([1, 1, 1, 1, 0, 1, 1, 1, 1]);"
        " return [edges, onEdge(hole, 3, 3, 0, 0, 1), edgeWidth(640, 640), edgeWidth(4096, 800),"
        " edgeWidth(640, 0), edgeWidth(100, 1000)]; })()"
    )
    shown = node_json(("components", "shapes", "mask-layer.js"), "edgeWidth, onEdge", expression)
    assert shown[0] == [True] * 4 + [False] + [True] * 4  # in a 3 x 3 box only the middle is inside
    assert shown[1:] == [True, 2, 8, 960, 1]


def test_a_tool_picked_on_the_rail_gives_the_focus_to_the_image_so_enter_and_esc_act_on_it():
    screen = read_box_screen()
    sam = read_shapes_group("sam")
    editor = read_polygon_editor()
    layer = read_static("js", "components", "shapes", "mask-layer.js")
    assert "if (s.rail.element.contains(document.activeElement)) {" in screen
    assert "s.canvas.element.focus({ preventScroll: true });" in screen
    # a mouse click lets go of the option buttons (a key press keeps the focus): Enter accepts the candidate
    assert sam.count("letGo(event, ") == 5  # the function and its four buttons
    assert "if (event.detail > 0) {" in sam
    assert "const edge = dimmed ? EDGE_DIM : selected || hovered ? 1 : EDGE_ALPHA;" in editor
    assert "outlined(s, item.bits, item.color, thick)" in layer


def test_click_to_segment_says_when_the_next_image_is_ready_and_offers_the_region_suggestion():
    sam = read_shapes_group("sam")
    screen = read_box_screen()
    review = read_shapes_group("review")
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    # the tick is for the tool on screen only, and it is said once per change
    assert "const now = active(s) && s.nextId !== null && s.ready.has(s.nextId);" in sam
    assert "if (now !== s.nextShown) {" in sam
    assert 'id="label-next-ready" class="label-next-ready" role="status"' in page
    assert "onNextReady: (on) => paintNextReady(s, on)," in screen
    # the link shows only for an image with a suggested region, and accepting goes on with the brush
    assert "s.regionButton.hidden = !s.host.hasRegion();" in sam
    assert 'hasRegion: () => s.review.list().some((item) => item.kind === "region"),' in screen
    assert "if (s.review.acceptRegion()) {" in screen and 'setTool(s, "brush");' in screen
    assert 'reachable(s).find((item) => item.kind === "region")' in review
    assert "editor.refreshSegment?.();" in screen
    texts = {
        language: json.loads(
            (STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for language in ("en", "pt")
    }
    assert texts["en"]["ui.sam.next_ready"] == "Next image ready"
    assert texts["pt"]["ui.sam.next_ready"] == "Próxima imagem pronta"
    assert texts["en"]["ui.sam.region.use"] == "Use the region suggestion, then fix with the brush"
    assert texts["pt"]["ui.sam.region.use"] == "Usar a sugestão de região e corrigir com o pincel"
    for key in ("ui.sam.next_ready", "ui.sam.region.use", "ui.sam.region.hint", "ui.sam.region.done"):
        assert key in sam + screen


def test_the_learn_line_names_the_measure_of_segmentation_models():
    learn = read_static("js", "components", "learn-panel.js")
    assert 'map50: "ui.learn.result.measured_mask_map"' in learn
    assert 'miou: "ui.learn.result.measured_miou"' in learn
    assert 'typeof measure.n === "object" ? measure.n.images : measure.n' in learn
    texts = {
        lang: json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for lang in ("pt", "en")
    }
    assert "mAP50" in texts["pt"]["ui.learn.result.measured_mask_map"]
    assert "mIoU" in texts["en"]["ui.learn.result.measured_miou"]


def test_an_anomaly_version_shows_its_image_auroc_in_the_card_the_learn_line_and_compare():
    learn = read_static("js", "components", "learn-panel.js")
    assert (
        'card.head?.head ?? (card.family in NAMES ? card.family : "bank")' in learn
        and "ui.learn.result.measured_auroc" in learn
    )
    card = read_static("js", "components", "version-card.js")
    assert "if (measure.auroc) {" in card and 'part(t("ui.models.compare.auroc"), "auroc")' in card
    panel = read_static("js", "components", "compare-panel.js")
    assert 'anomaly: "ui.models.compare.intro_anomaly"' in panel


def test_compare_of_the_anomaly_type_draws_the_image_auroc_and_the_two_sides():
    panel = read_static("js", "components", "compare-panel.js")
    assert 'result.primary === "auroc"' in panel and "drawAnomalyVerdict(result, families, cards)" in panel
    assert "ui.models.compare.difference_auroc" in panel and "result.sides.map" in panel
    assert "ui.models.compare.help.not_enough_sides" in panel


def test_the_anomaly_suggestion_chip_says_the_side_first():
    chip = read_static("js", "components", "provenance-chip.js")
    assert 'anomaly && !item.reserved ? t("ui.learn.suggestion.abnormal"' in chip
    assert "suggestedName(named, anomaly)" in chip
    screen = read_label_screen()
    assert "rejectedItems(s, guess), s.project.type === ANOMALY)" in screen
    assert "anomaly: s.project.type === ANOMALY" in screen
    info = read_static("js", "components", "label-info.js")
    assert "suggestion.anomaly === true" in info


@needs_node
def test_the_score_map_colours_follow_the_ramp_and_stay_inside_it():
    names = "HEAT_TOKENS, parseHex, rampColor, gridPixels"
    expression = (
        "(() => { const stops = [[0, 0, 0], [100, 100, 100], [200, 200, 200]];"
        " return [parseHex('#fde725'), parseHex('nope'), rampColor(stops, 0), rampColor(stops, 0.25),"
        " rampColor(stops, 1), rampColor(stops, 7), rampColor(stops, -1), rampColor(stops, NaN),"
        " Array.from(gridPixels(stops, [0, 1])), HEAT_TOKENS.length]; })()"
    )
    found = node_json(("shell", "heat.js"), names, expression)
    assert found[:2] == [[253, 231, 37], [0, 0, 0]]
    assert found[2:8] == [[0, 0, 0], [50, 50, 50], [200, 200, 200], [200, 200, 200], [0, 0, 0], [0, 0, 0]]
    assert found[8] == [0, 0, 0, 255, 200, 200, 200, 255]
    assert found[9] == 7


def test_show_where_is_off_by_default_remembered_and_says_why_it_is_disabled():
    code = read_static("js", "components", "anomaly-map.js")
    assert 'readSetting(KEY + projectId, "off") === "on"' in code
    assert 'writeSetting(KEY + projectId, on ? "on" : "off")' in code
    for reason in ("kept_to_measure", "no_version", "no_map"):
        assert f"ui.anomaly.where.{reason}" in code
    screen = read_label_screen()
    assert 'pageKey("label.where")' in screen and 'canvas.layer("heatmap")' in screen
    assert "rail.setDisabled" in screen


def test_show_where_does_not_toggle_without_a_map_and_the_defect_region_says_why_it_is_disabled():
    code = read_static("js", "components", "anomaly-map.js")
    assert "if (reason !== null)" in code and "onBlocked(t(REASONS[reason]" in code
    region = read_static("js", "components", "anomaly-region.js")
    assert 'readSetting(KEY + projectId, "on") !== "off"' in region
    assert 'writeSetting(KEY + projectId, on ? "on" : "off")' in region
    assert "/defect-region.png" in region and 'onBlocked(t("ui.anomaly.region.none"))' in region
    screen = read_label_screen()
    assert 'rail.setPressed("where", on && reason === null)' in screen
    assert 'canvas.layer("labels")' in screen and "region?.setImage(image)" in screen
    assert 'pageKey("label.region")' in screen
    css = read_label_css()
    assert ".canvas-layer .anomaly-region" in css


@needs_node
def test_the_anomaly_card_says_how_the_threshold_was_chosen_and_when_no_answer_is_likely():
    expression = (
        "(() => { const n = anomalyLevelNotes; const key = (items) => items.map((x) => x.split(' ')[0]);"
        " return [n(null), key(n({threshold: null, normal_images: 3})),"
        " key(n({threshold: 0.2, normal_images: 12, likely_abnormal: 0.4})),"
        " key(n({threshold: 0.2, normal_images: 12, likely_abnormal: null, missing_images: {defect: 22}})),"
        " key(n({threshold: 0.2, normal_images: 12, likely_abnormal: null})),"
        " key(n({threshold: 0.2, normal_images: 12, likely_abnormal: 0.4, separation: {status: 'overlap'}})),"
        " key(n({threshold: 0.2, normal_images: 12, likely_abnormal: 0.4,"
        " separation: {status: 'separated'}}))]; })()"
    )
    found = node_json(("shell", "measure.js"), "anomalyLevelNotes", expression)
    assert found[0] == []
    assert found[1] == ["ui.models.card.anomaly_no_threshold"]
    assert found[2] == ["ui.models.card.anomaly_threshold"]
    assert found[3] == ["ui.models.card.anomaly_threshold", "ui.models.card.anomaly_no_likely_missing"]
    assert found[4] == ["ui.models.card.anomaly_threshold", "ui.models.card.anomaly_no_likely"]
    assert found[5] == ["ui.models.card.anomaly_threshold", "ui.models.card.anomaly_overlap"]
    assert found[6] == ["ui.models.card.anomaly_threshold"]


def test_the_label_workspace_keeps_44_px_touch_targets_between_768_and_1099_px():
    css = read_label_css()
    block = css[css.index("@media (pointer: coarse) and (min-width: 768px) and (max-width: 1099px)") :]
    selectors = (
        ".label-app .btn,",
        ".label-app .tab,",
        ".label-app .chip,",
        'input[type="range"],',
        ".label-app .segmented > button",
    )
    for selector in selectors:
        assert selector in block
    assert "min-block-size: var(--hit-min)" in block
    assert "inline-size: var(--hit-min)" in block
    shell = read_static("css", "shell.css")
    assert ".topbar .btn, .topbar-type .chip { min-block-size: var(--hit-min)" in shell


def test_the_learn_button_of_the_anomaly_type_counts_its_normal_images():
    panel = read_static("js", "components", "learn-panel.js")
    assert 's.type === "anomaly" && state' in panel
    assert "item.reserved === true" in panel
    assert "state.per_class[s.normalId]" in panel
    assert 't("ui.learn.button_normal", { count, shown: formatNumber(count) })' in panel
    assert 't("ui.learn.button_again_normal"' in panel
    assert "learnLabel(s, newest, state)" in panel


def test_a_family_that_works_from_sentences_learns_without_a_count_of_images():
    panel = read_static("js", "components", "learn-panel.js")
    assert "count === 0 && state.min_classes === 0" in panel
    assert 't("ui.learn.button_prompts")' in panel and 't("ui.learn.button_again_prompts"' in panel
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        assert "{count}" not in words["ui.learn.button_prompts"]
        assert "{model}" in words["ui.learn.button_again_prompts"]


def test_the_result_of_an_anomaly_version_names_what_its_family_keeps():
    panel = read_static("js", "components", "learn-panel.js")
    assert "card.family in NAMES ? card.family" in panel
    for family in (
        "ano-padim",
        "ano-efficientad",
        "ano-winclip",
        "ano-dinomaly",
        "ano-musc",
        "ano-embedding",
    ):
        assert f'"{family}": "ui.learn.head.{family.removeprefix("ano-")}"' in panel
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for family in (
            "ano-padim",
            "ano-efficientad",
            "ano-winclip",
            "ano-dinomaly",
            "ano-musc",
            "ano-embedding",
        ):
            assert words[f"ui.learn.head.{family.removeprefix('ano-')}"]


def test_the_train_and_version_words_explain_themselves_to_a_newcomer():
    # issue #1147: "ridge", "Proven", "M parameters" and "self-supervised backbones" were never explained
    for name in ("version-card.js", "run-list.js"):
        script = read_static("js", "components", name)
        assert 'rows.push([t("ui.models.card.head"), headName(card)]);' in script, name
        assert "card.head.head]" not in script, name
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        assert all(":" in words[f"ui.learn.head.{head}"] for head in ("prototype", "ridge", "knn"))
        assert "(" in words["ui.models.picker.params_range"] and "(" in words["ui.models.picker.size_params"]
        assert len(words["ui.models.maturity.experimental"].split()) > 1
        assert "ackbone" not in words["ui.models.group.dino.when"]
        assert "ackbone" not in words["ui.models.group.clip.when"]
    families = STATIC_DIR.parents[1] / "ml" / "families"
    for folder in ("cls-finetune-dinov2", "cls-finetune-timm"):
        manifest = json.loads((families / folder / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["name"]["pt"].startswith("Fine-tuning")  # pt keeps fine-tuning in English


def test_the_anomaly_legend_of_a_phone_sits_below_the_image():
    css = read_label_css()
    phone = css[css.index("@media (max-width: 767px) {  /* a phone: the legend sits below the image") :]
    assert ".anomaly-legend { position: static;" in phone.split("}")[0]
    assert ".label-work > .anomaly-legend { flex: 1 0 100%; }" in phone


def test_the_info_of_an_anomaly_suggestion_says_what_it_looks_like_and_why():
    info = read_static("js", "components", "label-info.js")
    texts_en = (STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8")
    assert "paintWhy(s, suggestion)" in info
    assert "WHY[`${side}_${level}`]" in info
    for side in ("normal", "abnormal"):
        for level in ("likely", "uncertain"):
            assert f'"ui.learn.why.{side}_{level}"' in texts_en


def test_the_label_header_wraps_below_1100_px_with_a_valid_rule():
    css = read_label_css()
    assert ".label-head:has(.label-scope-host:not([hidden])) @media" not in css
    rule = (
        "@media (max-width: 1099px) { .label-head:has(.label-scope-host:not([hidden])) { flex-wrap: wrap; }"
    )
    assert rule in css


def test_the_anomaly_card_gives_the_shares_at_the_threshold_as_counts():
    card = read_static("js", "components", "version-card.js")
    assert "measure.at_threshold" in card
    assert '"ui.models.card.anomaly_at_threshold"' in card
    assert "shares.defects_found.hits" in card and "shares.normal_flagged.n" in card


def test_the_label_header_wraps_before_the_progress_meets_the_learn_button_and_the_info_chip_wraps():
    # issue #1360: from 1400 px the strip did not wrap, so the progress sentence broke over the job picker
    css = read_label_css()
    assert ".label-head { flex-wrap: wrap;" in css and ".label-head { flex-wrap: nowrap;" not in css
    assert "@media (max-width: 1399px) { .label-head" not in css
    assert ".label-progress { flex: 1 1 auto; min-inline-size: min-content; }" in css
    assert ".label-progress .progress-text { flex: none;" in css and "white-space: nowrap; }" in css
    assert ".info-list .suggest-chip { flex-wrap: wrap;" in css
    assert ".info-list .suggest-name { overflow: visible;" in css


@needs_node
def test_a_run_of_the_anomaly_type_shows_the_image_auroc_not_the_macro_f1():
    anomaly = "{status: 'measured', primary: 'auroc', n: 14, normal: 10, abnormal: 4, auroc: {value: 0.91, low: 0.7, high: 1.0}}"  # noqa: E501 (JavaScript)
    expression = f"[primaryOf({anomaly}), primaryOf({{status: 'not_enough_data'}}).key]"
    primary, other = node_json(("components", "run-list.js"), "primaryOf", expression)
    assert primary["key"] == "ui.models.compare.auroc" and primary["n"] == 14
    assert primary["estimate"]["value"] == 0.91
    assert other == "ui.evaluate.macro"


@needs_node
def test_the_overlay_of_regions_hatches_the_differences_in_two_tones_and_tints_the_matches():
    colours = "{suggest: [200, 0, 0], reference: [0, 200, 0], companion: [0, 0, 0]}"
    cases = (
        (1, 0, 0),
        (2, 0, 0),
        (2, 2, 0),
        (2, 5, 0),
        (3, 0, 0),
        (3, 3, 0),
        (3, 5, 0),
        (4, 5, 5),
        (0, 0, 0),
    )
    calls = [f"overlayPixel({code}, {x}, {y}, {colours})" for code, x, y in cases]
    pixels = f"Array.from(overlayPixels(new Uint8ClampedArray([1,0,0,255, 0,0,0,255]), 2, 1, {colours}))"
    expression = f"[{', '.join(calls)}, isRegions({{output: 'region_probs'}}), isRegions({{}}), {pixels}]"
    *shown, regions, objects, tinted = node_json(
        ("components", "evaluate-masks.js"), "overlayPixel, overlayPixels, isRegions", expression
    )
    match, extra, extra_companion, extra_gap, missed, missed_companion, missed_gap, wrong, none = shown
    assert match == [0, 200, 0, 56] and wrong == [200, 0, 0, 110] and none == [0, 0, 0, 0]
    # a hatch is the coloured line, its black companion, then the gap
    assert extra == [200, 0, 0, 235] and extra_companion == [0, 0, 0, 235] and extra_gap == [0, 0, 0, 0]
    assert missed == [0, 200, 0, 235] and missed_companion == [0, 0, 0, 235] and missed_gap == [0, 0, 0, 0]
    assert (regions, objects) == (True, False)
    assert tinted == [0, 200, 0, 56, 0, 0, 0, 0]


@needs_node
def test_a_segmentation_run_says_what_it_learned_and_measured_by_its_output():
    common = "number: 3, type: 'segmentation', counts: {instances: 40}, support: {n: 12}"
    measured = "measure: {status: 'measured', n: {images: 12}, miou: {value: 0.5, low: 0.4, high: 0.6}}"
    regions = f"{{{common}, output: 'region_probs', {measured}}}"
    objects = f"{{{common}, output: 'instance_masks', measure: {{status: 'none'}}}}"
    line, empty = node_json(
        ("components", "run-detail.js"),
        "boxRunLine",
        f"[boxRunLine({regions}, 'F'), boxRunLine({objects}, 'F')]",
    )
    assert line["reserve"] is False and "maskrun" in line["learned"] and "maskrun" in line["measured"]
    assert empty["reserve"] is True and "maskrun" in empty["learned"]


def test_the_phone_row_of_a_suggestion_keeps_its_chip_above_the_answers():
    css = read_label_css()
    # on a phone the chip says what Accept accepts, so only the state sentence and the hint give way
    assert (
        ".label-current:has(.answer-buttons) > .current-state, "
        ".label-current:has(.answer-buttons) > .current-how { display: none; }" in css
    )
    assert ".label-current:has(.answer-buttons) > .suggest-chip { max-inline-size: 100%; }" in css
    assert ".label-current:has(.answer-buttons) > .suggest-chip, " not in css


def test_a_measured_version_of_regions_says_the_miou_of_its_baseline():
    card = read_static("js", "components", "version-card.js")
    assert "withBaseline(shapeMeasureTiles(" in card and "card.baseline?.miou" in card
    assert "ui.models.measure.baseline_regions" in card


def test_the_bar_of_the_threshold_keeps_its_place_when_the_last_suggestion_is_answered():
    # issue #683: the bar went away and the image grew into its room, so the image moved
    bar = read_static("js", "components", "box-threshold.js")
    screen = read_box_screen()
    css = read_label_css()
    assert "reserve: (on) => reserve(s, on)" in bar
    assert "ui.boxreview.threshold.answered" in bar and "is-answered" in bar
    assert "s.threshold.reserve(s.answeredFor !== null)" in screen
    assert ".box-threshold.is-answered { min-block-size: 66px; }" in css


def test_a_tag_inside_the_selected_suggestion_stays_above_it():
    # issue #684: the selected box (z-index 2) hid the tag of a smaller box inside it
    css = read_static("css", "overlays.css")
    assert ".sg-box:not(.is-selected) > .sg-tag { z-index: 3; }" in css


def test_the_toasts_of_an_image_close_when_another_image_opens():
    # issue #685: the answers and the "all answered" sentence of the previous image stayed over the next one
    toast = read_static("js", "shell", "toast.js")
    screen = read_box_screen()
    review = read_component("box-review.js")
    assert "export function dismissToastGroups(groups)" in toast
    assert "dismissToastGroups(IMAGE_TOAST_GROUPS)" in screen
    assert 'IMAGE_TOAST_GROUPS = ["review-answer", "review-notice", "complete-pending"]' in screen
    assert 'notice: { group: "review-notice" }' in review and 'kind: "warn", ...s.shape.notice' in review


def test_the_class_chip_of_the_review_strip_keeps_its_name_on_a_narrow_strip():
    # issue #686: the buttons squeezed the chip to one letter; it now keeps its width
    css = read_label_css()
    assert ".label-current > .suggest-chip { flex: 0 0 auto; max-inline-size: 14rem;" in css
    assert ".label-current > .suggest-chip .suggest-word { display: none; }" in css


def test_the_check_note_has_its_own_line_at_any_width():
    # issue #712: the note was a hint of the strip, so it was hidden below 900 px
    screen = read_box_screen()
    assert "paintCheckNote(" in screen and "box-check-note" not in screen
    assert "note.dataset.kind = CHECK_NOTE" in screen


def test_the_strip_of_a_suggestion_drops_the_no_label_sentence_to_give_room_to_the_chip_and_the_note():
    # issue #829: at 900 px the sentence took the room and the chip and the rejection note were cut
    screen = read_label_screen()
    assert "strip(s, guess, guessed), answerButtons(s, guessed), rejectedLine(s, guess, guessed)" in screen
    assert ': [el("span", { class: "current-state", text: t("ui.label.current.none") })]' in screen


def test_the_segmentation_hud_stays_on_one_line_and_clear_of_the_card_and_the_tool_grid():
    """HUD: one line from 768 px (#699), is at the top on a phone (#711), the grid hides the hint (#700)."""
    label = read_label_css()
    assert (
        "@media (min-width: 768px) {" in label and ".poly-hud > .btn, .poly-hud-count { flex: none;" in label
    )
    assert ".poly-hud-text { flex: 1 1 0; line-height: 1.3; }" in label
    assert ".poly-hud { inset-block: var(--space-2) auto;" in label
    draw = read_static("css", "draw.css")
    assert "body.is-drawing:has(.draw-tool-panel:not([hidden])) .toasts { visibility: hidden; }" in draw


def test_the_stage_of_shapes_is_not_sticky_on_a_phone_so_the_tabs_stay_in_reach():
    """The tall stage of a segmentation project covered the Classes, Shapes and Info tabs (#849)."""
    label = read_label_css()
    assert ".label-stage:has(> .poly-options) { position: static; }" in label
    assert ".label-stage { position: sticky; inset-block-start: 0;" in label  # the others keep it


def test_the_option_strip_of_shapes_keeps_one_height_so_a_change_of_tool_does_not_move_the_image():
    """The brush and the eraser wrap onto a second row; the strip holds two rows from 768 px (#850) on a tall
    window; a short one gives that room to the picture (#1370)."""
    label = read_label_css()
    assert ".poly-options { align-content: flex-start; min-block-size: 5rem; }" in label
    assert "@media (min-width: 768px) and (min-height: 1000px) {\n  .poly-options { align-content" in label


def test_the_hint_of_shapes_is_a_band_under_the_image_from_768_px_and_never_over_it():
    """The HUD no longer covers the image or shares its line with the buttons (#851)."""
    label = read_label_css()
    assert ".label-canvas:has(> .poly-hint) { flex-direction: column;" in label
    assert ".poly-hint { flex: none; display: flex; min-block-size: 4rem; }" in label
    assert ".poly-hint > .poly-hud { position: static;" in label
    editor = read_polygon_editor()
    assert 's.hint = el("div", { class: "poly-hint" }, s.hud);' in editor and "    hud: s.hint," in editor


def test_the_state_strip_of_the_label_screen_is_a_row_above_the_image_on_a_phone():
    # issue #689: the strip lay over the bottom of the photo
    css = read_label_css()
    assert ".label-current { grid-row: 3; margin: 0 0 var(--space-2); justify-self: stretch; }" in css
    assert ".label-work { grid-row: 4;" in css


def test_zero_takes_the_plural_form_of_a_count_in_both_languages():
    # issue #687: pt-BR puts 0 with one, so the task line read "0 imagem · 0 task"
    script = read_static("js", "shell", "i18n.js")
    assert 'count === 0 ? "other" : plurals.select(count)' in script


def test_a_disabled_choice_of_a_segmented_control_is_muted_and_never_struck_through():
    # issue #688: the GPU option had a line through it, which reads as an error
    css = read_static("css", "models.css")
    assert '.segmented > button[aria-disabled="true"] { color: var(--muted); cursor: not-allowed; }' in css
    assert ".btn.picker-crumb, .picker-crumb, .picker-crumb-text { white-space: normal;" in css


def test_the_box_screen_repaints_every_text_when_the_language_changes():
    # issue #821: the queue chips, "Show everything" and the dismiss button kept the old language
    screen = read_box_screen()
    assert '"cl:language", () => paintLanguage(s)' in screen
    handler = screen[screen.index("export function paintLanguage(s) {") :]
    handler = handler[: handler.index("\n}\n")]
    assert (
        "s.reviewFilter.refresh();" in handler
        and "s.threshold.refresh();" in handler
        and "paintStrip(s);" in handler
    )
    assert "export function paintHelp(s)" in screen


def test_an_anomaly_version_is_named_by_its_bank_in_the_train_panel():
    """Issue #806: a version without a head said "prototype"; it is the bank of Normal patches."""
    panel = read_static("js", "components", "learn-panel.js")
    text = panel[panel.index("export function learnedText(card) {") :]
    assert "headName(card)" in text[: text.index("\n}\n")]
    named = panel[panel.index("export function headName(card) {") :]
    assert "NAMES[headKind(card)]" in named[: named.index("\n}\n")]
    assert "card.head?.head] ??" not in panel


def test_an_anomaly_version_without_enough_data_says_how_many_images_each_side_needs():
    """Issue #807: the row said "Not enough data (35)", a bare count of the reserved images."""
    card = read_static("js", "components", "version-card.js")
    cell = card[card.index("export function referenceCell(card) {") :]
    cell = cell[: cell.index("\n}\n")]
    assert 'status === "not_enough_data" && isAnomalyCard(card)' in cell
    assert "ui.models.versions.not_enough_anomaly" in cell and "floor: formatNumber(measure.floor" in cell


def test_draw_mode_shows_the_options_of_the_tool_in_a_row_of_44_px_targets_and_fill_holes_is_in_more():
    """Draw mode of a segmentation type: size slider and presets over the bar, no hint, a 44 px HUD (#248)."""
    draw = read_static("css", "draw.css")
    assert ".label-stage.is-draw > .poly-options {" in draw
    assert "grid-template-rows: auto minmax(0, 1fr) auto auto;" in draw
    assert ".label-stage.is-draw > .draw-bar { display: flex; grid-row: 4; }" in draw
    assert ".brush-size-slider { flex: 1; min-inline-size: 0; block-size: 44px; }" in draw
    assert ".label-stage.is-draw .poly-hud .btn { min-block-size: 44px; }" in draw
    assert "inset-block: calc(44px + 60px + env(safe-area-inset-top, 0px)) auto;" in draw
    screen = read_box_screen()
    assert "!s.brushHinted && !s.draw?.isOpen() &&" in screen
    assert 'label: t("ui.brush.holes"), icon: "brush", onSelect: () => s.editor.brush.fillHoles()' in screen


def test_the_picker_line_of_a_family_that_compares_the_images_with_each_other_says_so():
    picker = read_static("js", "components", "model-picker.js")
    assert 'pool: "ui.models.picker.line.pool"' in picker and "properties?.closest_share" in picker
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        assert "{" not in words["ui.models.picker.line.pool"]
    assert (
        "sem rótulos"
        in json.loads((STATIC_DIR.parent.parent / "i18n" / "pt.json").read_text(encoding="utf-8"))[
            "ui.models.picker.line.pool"
        ]
    )


@needs_node
def test_the_picker_line_of_a_family_by_example_or_derived_says_boxes_or_masks_by_what_it_answers():
    cases = [
        ("matching", ["boxes"]),
        ("matching", ["region_probs"]),
        ("matching", ["instance_masks"]),
        ("derived", ["boxes"]),
        ("derived", ["instance_masks"]),
        ("memory", ["region_probs"]),
    ]
    families = [
        {"approach": approach, "produces": produces, "params": {"properties": {}}}
        for approach, produces in cases
    ]
    keys = node_json(("components", "model-picker.js"), "lineOf", f"{json.dumps(families)}.map(lineOf)")
    assert [key.removeprefix("ui.models.picker.line.") for key in keys] == [
        "matching",
        "matching_masks",
        "matching_masks",
        "derived",
        "derived_masks",
        "memory",
    ]


def test_the_picker_lines_by_example_or_derived_speak_of_boxes_or_of_masks():
    picker = read_static("js", "components", "model-picker.js")
    assert 'matching: "ui.models.picker.line.matching_masks"' in picker
    assert 'derived: "ui.models.picker.line.derived_masks"' in picker
    for language, box in (("pt", "caixas"), ("en", "boxes")):
        words = texts(language)
        assert box in words["ui.models.picker.line.matching"]
        assert "masks" not in words["ui.models.picker.line.matching"]
        assert "masks" in words["ui.models.picker.line.matching_masks"]
        assert "masks" in words["ui.models.picker.line.derived_masks"]
        assert "masks" not in words["ui.models.picker.line.derived"]


def test_a_version_that_follows_an_anomaly_version_says_so():
    card = read_static("js", "components", "version-card.js")
    assert 'card.source.type === "anomaly" ? "ui.models.versions.follows_anomaly"' in card
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        assert "{model}" in words["ui.models.versions.follows_anomaly"]


def test_a_version_and_a_run_show_the_warnings_kept_and_the_batch_used():
    """The cards say the warnings of a version in words, and the parameters the batch used (#1111)."""
    detail = read_static("js", "components", "run-detail.js")
    assert "const used = run.params_used ?? {};" in detail and '"ui.models.param.used"' in detail
    assert detail.count("...warningNotes(run.warned)") == 2  # the run cards of Train
    assert "...warningNotes(card.warned)" in read_static("js", "components", "version-card.js")
    assert "...warningNotes(run.warned)" in read_static("js", "components", "run-list.js")


@needs_node
def test_the_warnings_kept_are_said_in_words_and_the_batch_used_is_next_to_the_asked_one():
    expression = (
        "[paramRows({params: {batch_size: 4, epochs: 3}, params_used: {batch_size: 2}}, undefined),"
        " paramRows({params: {batch_size: 4}}, undefined),"
        " warningTexts([{code: 'batch_reduced', params: {batch_size: 2, asked: 4}, count: 1},"
        " {code: 'bad_image', params: {}, count: 3}, {code: 'not_for_people', params: {}, count: 1}]),"
        " warningTexts(undefined)]"
    )
    used, asked, texts, none = node_json(
        ("components", "run-detail.js"), "paramRows, warningTexts", expression
    )
    assert used[0][0] == "batch_size" and used[0][1].startswith("ui.models.param.used")
    assert used[1] == ["epochs", "3"] and asked == [["batch_size", "4"]]
    assert len(texts) == 2 and texts[0].startswith("ui.models.warning.batch_reduced") and none == []


def test_the_download_consent_dialog_says_how_big_the_download_is():
    """Weights and examples both show the size, in both languages, with no hardware or timing word (#1143)."""
    panel = read_static("js", "components", "learn-panel.js")
    assert "params.bytes > 0" in panel and 'text("size", { size: formatSize(params.bytes) })' in panel
    assert "export function formatSize(bytes)" in read_static("js", "shell", "format.js")
    for lang in ("pt", "en"):
        for area in ("learn", "example"):
            text = texts(lang)[f"ui.{area}.consent.size"]
            assert "{size}" in text and not re.search(r"GPU|CPU|second|segundo|minut|hour|hora", text)


def test_activity_names_the_learning_not_its_preparation_and_shows_the_step_as_a_detail():
    """The embed job that a learning queued is named after the learning; the step is a second line (#1153)."""
    activity = read_static("js", "shell", "activity.js")
    assert 'job.kind === "ml_embed" && job.params?.learn_type ? "learn_and_suggest"' in activity
    assert '"activity-phase muted"' in activity
    assert ".activity-phase {" in read_static("css", "shell.css")


def test_cancelling_a_job_says_so_at_once_and_keeps_the_button_off_until_it_ends():
    """The download, the comparison and the measure show "Cancelling..." right after Cancel (#1144)."""
    dialog = read_static("js", "components", "example-dialog.js")
    assert (
        "showCancelling(text, bar, dialog);" in dialog
        and 'text.textContent = t("ui.example.progress.cancelling")' in dialog
    )
    assert "new Promise((done) => { ended = () => done(false); })" in dialog  # the button stays disabled
    assert "workingStrip(run.job, () => cancelCompare(s, run), true)" in read_static(
        "js", "components", "compare-panel.js"
    )
    assert "ui.evaluate.box.measure_cancelling" in read_static("js", "components", "measure-again.js")
    for lang in ("pt", "en"):
        for key in ("ui.example.progress", "ui.models.compare", "ui.evaluate.box.measure"):
            assert texts(lang)[f"{key}_cancelling" if key.endswith("measure") else f"{key}.cancelling"]


def test_every_path_field_of_the_import_dialogs_has_the_browse_picker():
    # issue #1286: a Browse button beside each path, an in-app picker served by /api/browse
    picker = read_static("js", "components", "path-picker.js")
    assert "/api/browse?" in picker and "ui.browse.button" in picker
    assert 'dispatchEvent(new Event("input"' in picker
    for name in ("folder-dialog.js", "labeled-dialog.js", "boxes/boxes-dialog-source.js"):
        source = read_static("js", "components", *name.split("/"))
        assert "createPathPicker(" in source and ".panel" in source, name
    boxes = read_static("js", "components", "boxes", "boxes-dialog-source.js")
    picks = 'masks: "folder", voc: "folder", labelme: "folder" }'
    assert 'PICK_MODE = { coco: "json", cvat: "xml", yolo: "folder", ' + picks in boxes
    assert "picker.setMode(state.kind)" in read_static("js", "components", "labeled-dialog.js")


def test_the_picker_is_a_factory_with_one_state_object_and_no_nested_named_functions():
    picker = read_static("js", "components", "path-picker.js")
    assert "const s = {" in picker and "\n  function " not in picker and "\n    function " not in picker
    for language in ("en", "pt"):
        path = STATIC_DIR.parents[1] / "i18n" / f"{language}.json"
        words = json.loads(path.read_text(encoding="utf-8"))
        for key in re.findall(r'"(ui\.browse\.[a-z_]+)"', picker):
            assert key in words, (language, key)


def test_the_overview_labels_title_sits_above_its_card_like_classes():
    # issue #1292
    summary = read_static("js", "components", "labels-card.js")
    head = 'el("div", { class: "section-head" }, el("h2", { class: "section-title"'
    assert head + ', text: t("ui.project.labels.title")' in summary
    assert '{ class: "labels-card" }' in summary
    assert 'class="section labels-card"' not in (STATIC_DIR.parent / "templates" / "index.html").read_text(
        encoding="utf-8"
    )


def test_empty_states_and_folder_dialog_point_to_the_labeled_import_and_the_reference():
    # issue #1295
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'data-i18n="ui.data.empty.labeled"' in page
    hint = read_static("js", "components", "folder-hint.js")
    assert "/api/browse?" in hint and "MIN_SUBFOLDERS = 2" in hint and "ui.data.folder.labeled_hint" in hint
    dialog = read_static("js", "components", "folder-dialog.js")
    assert "createFolderHint(" in dialog and "openLabeled" in dialog
    assert 'startImport(s, "labeled")' in read_static("js", "components", "data", "data-import.js")
    assert "ui.evaluate.empty.ways" in read_static("js", "pages", "evaluate.js")
    for key in (
        "ui.data.empty.labeled",
        "ui.data.folder.labeled_hint",
        "ui.data.folder.labeled_go",
        "ui.evaluate.empty.ways",
    ):
        assert key in texts("en") and key in texts("pt"), key


def test_language_and_theme_are_direct_controls_in_the_top_bar_and_stay_in_the_menu_on_narrow_screens():
    # issue #1299
    page = read_static("..", "templates", "base.html")
    assert page.count("data-lang-pick=") == 1 and 'id="theme-button"' in page  # the loop draws EN and PT
    assert page.count("menu-narrow") >= 5  # the menu groups are hidden when the bar has the controls
    css = read_static("css", "shell.css")
    assert "@media (min-width: 768px) { .menu-narrow { display: none; } }" in css
    assert ".topbar-lang, .topbar-theme { display: none; }" in css
    topbar = read_static("js", "shell", "topbar.js")
    assert "THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length]" in topbar and "ui.theme.tooltip" in topbar


@needs_node
def test_tag_query_sends_each_tag_and_the_mode_only_with_several():
    expression = """[tagQuery(NO_TAGS), tagQuery({names: ["Night"], mode: "all"}),
        tagQuery({names: ["Night", "blurry"], mode: "all"})]"""
    assert node_json(("components", "tag-filter.js"), "tagQuery, NO_TAGS", expression) == [
        {},
        {"tag": ["Night"]},
        {"tag": ["Night", "blurry"], "tag_mode": "all"},
    ]


@needs_node
def test_a_tag_change_is_written_into_the_images_on_screen():
    expression = """(() => {
        const images = [{id: "a", tags: ["Night"]}, {id: "b"}, {id: "c", tags: ["dim", "night"]}];
        const added = applyTagChange(images, {kind: "add", ids: ["a", "b"], name: "Blurry"}).map((i) => i.id);
        const removed = applyTagChange(images, {kind: "remove", ids: ["a"], name: "NIGHT"}).map((i) => i.id);
        const renamed = applyTagChange(images, {kind: "rename", name: "night", to: "Dim"}).map((i) => i.id);
        return [added, removed, renamed, images.map((i) => i.tags), sameTag(" Bad  light ", "bad light")];
    })()"""
    assert node_json(("components", "image-tags.js"), "applyTagChange, sameTag", expression) == [
        ["a", "b"],
        ["a"],
        ["c"],
        [["Blurry"], ["Blurry"], ["Dim"]],
        True,
    ]


@needs_node
def test_count_tags_counts_each_tag_once_per_image_whatever_its_case():
    expression = 'countTags([{tags: ["Night", "b"]}, {tags: ["night"]}, {}])'
    assert node_json(("components", "tag-editor.js"), "countTags", expression) == [
        {"name": "b", "count": 1},
        {"name": "Night", "count": 2},
    ]


def test_the_data_page_shows_and_filters_the_tags_in_its_own_module():
    tags = read_static("js", "components", "data", "data-tags.js")
    assert 'insertBefore(button, q("#selection-remove"))' in tags
    assert "createTagFilter(" in tags and "createTagEditor(" in tags and "applyTagChange(" in tags
    assert "decorate: markDecorate" in read_static("js", "components", "data", "data-build.js")
    selection = read_static("js", "components", "data", "data-selection.js")
    assert "extra: stackParts(lightboxFlag(s), lightboxTags(s))" in selection
    assert "...tagQuery(s.tags)" in read_static("js", "components", "data", "data-state.js")
    assert "buildTags(s);" in read_static("js", "components", "data-library.js")
    paint = read_static("js", "components", "data", "data-paint.js")
    assert "|| tagged;" in paint and 'ui.tags.nomatch"' in paint


@needs_node
def test_mark_query_sends_the_flag_and_the_check_only_when_they_narrow_the_list():
    # issue #1316: the chips Flagged / Checked / Not checked of Data
    expression = """[markQuery(NO_MARKS), markQuery({flagged: true, checked: null}),
        markQuery({flagged: false, checked: false}), markQuery({flagged: true, checked: true}),
        marksChosen(NO_MARKS), marksChosen({flagged: false, checked: false})]"""
    assert node_json(("components", "image-flags.js"), "markQuery, marksChosen, NO_MARKS", expression) == [
        {},
        {"flagged": "true"},
        {"checked": "false"},
        {"flagged": "true", "checked": "true"},
        False,
        True,
    ]


@needs_node
def test_a_flag_change_is_written_into_the_images_on_screen_and_keeps_the_time_of_the_flag():
    expression = """(() => {
        const images = [{id: "a", flag: {note: "", at: "t0"}}, {id: "b", flag: null}, {id: "c"}];
        const change = {kind: "add", ids: ["a", "b"], note: "blurry", at: "t1"};
        const added = applyFlagChange(images, change).map((i) => i.id);
        const removed = applyFlagChange(images, {kind: "remove", ids: ["b", "c"]}).map((i) => i.id);
        return [added, removed, images.map((i) => i.flag ?? null)];
    })()"""
    assert node_json(("components", "image-flags.js"), "applyFlagChange", expression) == [
        ["a", "b"],
        ["b"],
        [{"note": "blurry", "at": "t0"}, None, None],
    ]


def test_the_data_page_flags_images_from_the_selection_bar_the_viewer_and_filters_them_with_chips():
    # issue #1316: the badge with the note in its tooltip, the chips, the Flag button of the selection bar
    # and the viewer
    flags = read_static("js", "components", "data", "data-flags.js")
    assert 'insertBefore(button, q("#selection-remove"))' in flags and 'id: "selection-flag"' in flags
    assert '"ui.flags.filter_flagged"' in flags and '"ui.flags.filter_not_checked"' in flags
    assert "readMarks(s.project.id, s.project.type)" in flags and "applyFlagChange(loaded, change)" in flags
    assert "noteInput(" in flags and 'createFlagRow({ id: "flag-note-viewer"' in flags
    assert "sendFlag(s.project.id, change, failure" in flags
    shared = read_static("js", "components", "image-flags.js")
    assert "/flags/add" in shared and "/flags/remove" in shared and "FLAG_NOTE_MAX = 200" in shared
    assert "errorText(error)" in shared and "export async function sendFlag(" in shared
    assert "maxlength: String(FLAG_NOTE_MAX)" in read_static("js", "components", "flag-row.js")
    assert 'class: "thumb-flag", title' in shared
    assert "...markQuery(s.marks)" in read_static("js", "components", "data", "data-state.js")
    assert "buildFlags(s);" in read_static("js", "components", "data-library.js")
    assert "clearMarks(s, false);" in read_static("js", "components", "data", "data-review.js")
    paint = read_static("js", "components", "data", "data-paint.js")
    assert "|| marksChosen(s.marks);" in paint and '"ui.flags.nomatch"' in paint
    assert 'flag: "M5 21V4' in read_static("js", "shell", "icons.js")
    css = read_static("css", "flags.css")
    assert ".thumb-flag {" in css and ".selection-flag-text { display: none; }" in css


def test_label_flags_the_image_on_screen_with_a_badge_the_info_tab_and_shift_m():
    # issue #1316 part 3: the badge beside the name, the flag row and the Checked row of the Info tab, the key
    flags = read_static("js", "components", "label-flags.js")
    assert 'createFlagRow({ id: "flag-note-label", describe: flagState' in flags
    assert "applyFlagChange(images, change)" in flags and '"ui.flags.flagged_at_note"' in flags
    assert 'keyMatch("label.flag"' in flags and 's.tabs.show("info")' in flags
    info = read_static("js", "components", "label-info.js")
    assert "s.flag?.show(image);" in info
    assert '"ui.flags.info_checked", formatDate(facts.image.checked_at)' in info
    for module, badge in (
        (("label", "label-init.js"), 'labelFlagSection(s, q(s, "#label-flag-badge"))'),
        (("boxes", "box-build.js"), 'labelFlagSection(s, s.q("#label-flag-badge"))'),
    ):
        built = read_static("js", "components", *module)
        assert badge in built and "flag: s.flag });" in built
    wire = read_static("js", "components", "label", "label-wire.js")
    assert wire.index("flagKey(s),") < wire.index("match: isLetter")  # Shift + M before the class search
    assert "flagKey(s)," in read_static("js", "components", "boxes", "box-shortcuts.js")
    assert "image.checked_at = null;" in read_static("js", "components", "label", "label-answer.js")
    page = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="label-flag-badge" role="img" hidden' in page
    css = read_static("css", "flags.css")
    assert ".label-flag-badge {" in css
    phone = (
        "dialog:has(.flag-note) .dialog-foot .btn, .lightbox-flag .btn, .flag-note { min-block-size: 44px; }"
    )
    assert phone in css


def test_shift_m_is_free_on_every_label_screen():
    # the Flag key never takes a key the Label screens already use (M alone, F and Shift + F keep it)
    label = read_static("js", "components", "label", "label-wire.js")
    boxes = read_static("js", "components", "boxes", "box-shortcuts.js")
    for keys in (label, boxes):
        assert keys.count('keyMatch("label.flag"') == 0
    assert 'pageKey("label.where")' in label
    assert '{ ...pageKey("box.mode")' in boxes  # `codes` needs Shift up


def test_check_labels_walks_the_labels_not_checked_yet_on_the_classes_screen():
    # issue #1316 part 4: the mode, the choice of images, Confirm (C), Flag, a class change and the end
    shell = read_static("js", "shell", "image-filter.js")
    assert 'export const CHECKING = "checking";' in shell
    query = 'return `state=labeled&checked=false${filter.flagged ? "&flagged=true" : ""}${classes}`;'
    assert query in shell
    check = read_static("js", "components", "label-check.js")
    assert "return { kind: CHECKING, classIds: [], flagged: true };" in check
    assert '.querySelector(".review-row-upper")?.append(c.button);' in check
    assert 's.root.querySelector("#label-layout").before(c.element);' in check
    assert 't("ui.check.progress", { done: formatNumber(c.done), total: formatNumber(all) })' in check
    # the check is written before the image leaves the walk, so the next page never brings it back
    assert check.index("/checked/add") < check.index("s.queue.remove(image.id)")
    assert "/checked/remove" in check and 'actionLabel: t("ui.label.undo")' in check
    assert "enterCheck(s, ALL_LABELED)" in check and '"ui.check.check_all"' in check
    assert '"ui.check.empty"' in check
    wire = read_static("js", "components", "label", "label-wire.js")
    key = '...keyMatch("label.confirm", () => isChecking(s))'
    assert key in wire and wire.index(key) < wire.index("flagKey(s),") < wire.index("match: isLetter")
    answer = read_static("js", "components", "label", "label-answer.js")
    assert "checkChanged(s, image);" in answer and "confirmCheck(s);  // " in answer
    paint = read_static("js", "components", "label", "label-paint.js")
    assert "if (isChecking(s)) {\n    showCheckEnd(s);" in paint and "paintCheck(s);" in paint
    assert "buildCheck(s, CHECK_SCREEN);" in read_static("js", "components", "label", "label-screen.js")
    assert "s.onFlagged?.(change);" in read_static("js", "components", "label-flags.js")
    assert "filter.kind === CHECKING ? null" in read_static("js", "components", "review-scope.js")
    css = read_static("css", "flags.css")
    assert ".label-check-open, .label-check .btn, .label-check-which { min-block-size: 44px; }" in css


def test_c_is_free_on_every_label_screen():
    # Confirm of "Check labels" never takes a key a Label screen or the app already uses
    # (Ctrl + C stays copy): C is used once per screen, only while checking
    label = read_static("js", "components", "label", "label-wire.js")
    boxes = read_static("js", "components", "boxes", "box-shortcuts.js")
    key = '...keyMatch("label.confirm", () => isChecking(s))'
    assert label.count('"label.confirm"') == 1 and key in label
    assert boxes.count('"label.confirm"') == 1 and key in boxes
    assert boxes.index(key) < boxes.index("flagKey(s),")
    scripts = (STATIC_DIR / "js").rglob("*.js")
    users = {path.name for path in scripts if '"label.confirm"' in path.read_text(encoding="utf-8")}
    assert users == {
        "label-wire.js",
        "box-shortcuts.js",
        "key-catalog.js",
    }  # nor the polygon, brush and app keys


def test_check_labels_is_one_module_that_every_label_screen_uses():
    # issue #1316 part 5: the screen of boxes, polygons and masks walks the labels with the
    # same module
    check = read_static("js", "components", "label-check.js")
    assert "export function buildCheck(s, screen)" in check
    assert (
        "await s.check.screen.settle?.(s, image);" in check
    )  # a change on its way is saved before the check
    assert check.index("settle?.(s, image)") < check.index("await markChecked(s, image, true)")
    assert "openNear(s, removed.index, s.check.screen.showImage)" in check
    assert not (STATIC_DIR / "js" / "components" / "label" / "label-check.js").exists()
    assert "return openNear(s, index, showImage);" in read_static("js", "components", "label", "label-nav.js")
    screen = read_static("js", "components", "boxes", "box-screen.js")
    assert "buildCheck(s, CHECK_SCREEN);" in screen
    assert "settle: (s, image) => s.session.settle(image.id)," in screen
    assert 'help: (s) => s.say("ui.boxes.check.help"),' in screen
    assert "settle: (imageId) =>" in read_static("js", "components", "box-session.js")
    nav = read_static("js", "components", "boxes", "box-nav.js")
    assert "if (isChecking(s)) {\n    showCheckEnd(s);" in nav
    paint = read_static("js", "components", "boxes", "box-paint.js")
    assert "export function paintQueue(s) {\n  paintCheck(s);" in paint
    hooks = read_static("js", "components", "boxes", "box-hooks.js")
    assert 'paintWhich(s);  // "Check labels" keeps walking' in hooks
    build = read_static("js", "components", "boxes", "box-build.js")
    assert "paintWhich(s);\n  paintCheck(s);" in build  # the language change
    # a change to the label takes Checked off at once, before the save (the server drops it with the new rev)
    marks = read_static("js", "components", "boxes", "box-marks.js")
    assert marks.count("uncheck(s, image.id);") == 3 and "if (uncheck(s, imageId) &&" in marks
    assert marks.index("uncheck(s, image.id);\n  s.session.change(") > 0
    # Overview starts the walk and Label opens on it
    links = read_static("js", "components", "mark-links.js")
    asked = '{ segment: null, level: null, includeReference: false, check: "all" }'
    assert f"requestReview(projectId, {asked});" in links
    assert '{ text: t("ui.check.open"), onClick: () => openCheck(project.id) },' in links
    assert "return checkFilter(asked.check, []);" in read_static("js", "components", "review-scope.js")
    card = read_static("js", "components", "labels-card.js")
    # a type of boxes: only the rows of the marks
    assert "host.hidden = !review && marks.length === 0;" in card
    assert "...[links].flat().map(" in card
    assert "export function drawLabels(" not in read_static("js", "components", "project-summary.js")


def test_overview_and_evaluate_link_the_flags_and_checks_to_the_grid():
    links = read_static("js", "components", "mark-links.js")
    assert "requestFilter(projectId, { kind, classIds: [], marks });" in links
    assert 'openMarkedData(project.id, "labeled", { checked: false })' in links
    assert 'openMarkedData(project.id, "all", { flagged: true })' in links
    assert "images?role=reference&flagged=true&limit=1" in links
    summary = read_static("js", "components", "project-summary.js")
    assert "markRows(marks, project, labelsRow)" in summary
    assert "readMarks(project.id, project.type)" in summary
    assert "drawFlaggedReference(flagLine, project);" in read_static("js", "pages", "evaluate.js")
    state = read_static("js", "components", "data", "data-state.js")
    assert 'marks: { ...NO_MARKS, ...(asked?.marks ?? {}), issues: takeFlag("issues", "1") },' in state
    build = read_static("js", "components", "data", "data-build.js")
    assert "...referenceQuery(s), ...markQuery(s.marks), ...idsQuery(s.ids) }," in build


def test_the_grid_sends_a_list_of_the_scope_as_repeated_keys_and_decorates_its_tiles():
    grid = read_static("js", "components", "image-grid.js")
    assert "[value].flat().map((one) => [key, one])" in grid
    assert "s.decorate?.(cell, image);" in grid


def test_the_viewer_keeps_the_arrow_keys_for_its_text_boxes():
    lightbox = read_static("js", "components", "lightbox.js")
    assert "extra?.element" in lightbox and "extra?.show(image)" in lightbox
    assert 'event.target.closest("input, textarea")' in lightbox


@needs_node
def test_the_label_queue_filters_by_tags_and_a_tag_change_reaches_its_images():
    # issue #1315: the Label queue filters by tags with the state and the class, and the Info tab edits them
    expression = """await (async () => {
        const images = [{id: "a", tags: ["night"]}, {id: "b"}];
        const scopes = [];
        let counted = 0;
        const shown = [];
        const s = {queueScope: {type: "detection", task: "t1"},
            queue: {setScope: async (...args) => scopes.push(args), itemAt: (index) => images[index]},
            tagFilter: {reload: () => { counted += 1; }, set: (chosen) => shown.push(chosen)}};
        await filterByTags(s, s.queueScope, {names: ["night", "dim"], mode: "all"});
        onTagChange(s, {kind: "rename", name: "Night", to: "noite"});
        onTagChange(s, {kind: "add", ids: ["b"], name: "lote 1"});
        return [scopes, s.tags, shown, images.map((image) => image.tags ?? []), counted];
    })()"""
    # issue #1406: a chosen tag that is renamed stays chosen under its new name; the queue only takes the new
    # parameters (quiet), so it stays in place
    assert node_json(("components", "label-tags.js"), "filterByTags, onTagChange", expression) == [
        [
            [{"type": "detection", "task": "t1", "tag": ["night", "dim"], "tag_mode": "all"}],
            [{"type": "detection", "task": "t1", "tag": ["noite", "dim"], "tag_mode": "all"}, True],
        ],
        {"names": ["noite", "dim"], "mode": "all"},
        [{"names": ["noite", "dim"], "mode": "all"}],
        [["noite"], ["lote 1"]],
        2,
    ]


@needs_node
def test_a_renamed_tag_stays_chosen_in_the_tag_filter_under_its_new_name():
    # issue #1406: the filter follows the new name (a rename onto a tag already chosen counts once)
    expression = """(() => {
        const chosen = {names: ["Night", "dim"], mode: "all"};
        return [
            renameChosen(chosen, {kind: "rename", name: "night", to: "noite"}),
            renameChosen(chosen, {kind: "rename", name: "night", to: "Dim"}),
            renameChosen(chosen, {kind: "rename", name: "blurry", to: "soft"}) === chosen,
            renameChosen(chosen, {kind: "remove", ids: ["a"], name: "night"}) === chosen,
        ];
    })()"""
    assert node_json(("components", "tag-filter.js"), "renameChosen", expression) == [
        {"names": ["noite", "dim"], "mode": "all"},
        {"names": ["Dim"], "mode": "all"},
        True,
        True,
    ]
    tags = read_static("js", "components", "data", "data-tags.js").replace("\r\n", "\n")
    assert "const renamed = renameChosen(s.tags, change);" in tags
    assert "s.tags = renamed;\n    s.tagFilter?.set(renamed);" in tags
    queue = read_static("js", "components", "label-queue.js")
    assert "return quiet ? Promise.resolve(!s.failed) : reload(s, s.filter, null);" in queue


def test_the_label_queue_slides_over_the_sticky_image_on_a_phone():
    # issue #1406: under 768 px the pinned image covered the filter row of the queue (+ Class, Tags)
    css = read_static("css", "label-responsive.css")
    phone = css[css.index("@media (max-width: 767px)") :]
    assert ".label-queue { order: 3; position: relative; z-index: 6; }" in phone
    assert ".label-stage { position: sticky; inset-block-start: 0; z-index: 5;" in phone
    upward = ".tag-filter-panel { inset-block: auto calc(100% + var(--space-1)); inset-inline: auto 0; }"
    assert ".label-queue " + upward in phone


def test_both_label_screens_draw_the_tag_filter_after_the_class_filter_and_the_tags_in_info():
    bar = read_static("js", "components", "filter-bar.js")
    assert "s.classFilter.element, ...(s.after ? [s.after] : []), ...levelChips(s));" in bar
    for screen in (("label", "label-init.js"), ("boxes", "box-build.js")):
        code = read_static("js", "components", *screen)
        assert "after: queueTagFilter(s, s.queueScope)," in code
        assert "tags: labelTagSection(s), flag: s.flag });" in code
    for paint in (("label", "label-paint.js"), ("boxes", "box-strip.js")):
        assert "    image,\n" in read_static("js", "components", *paint).replace("\r\n", "\n")
    info = read_static("js", "components", "label-info.js")
    assert "s.list, flag?.element ?? null, tags?.element ?? null, s.rejectedBlock" in info
    assert "if (s.tags && image?.id !== s.tagged) {" in info
    queue = read_static("js", "components", "label-queue.js")
    assert "[value].flat().map((one) => [key, one])" in queue
    assert ".label-tags[hidden] { display: none; }" in read_static("css", "tags.css")


def test_the_tag_filter_shares_the_line_of_the_class_filter_and_add_class_is_centred():
    css = read_label_css()
    assert ".label-queue .class-filter { flex: 1 1 0; min-inline-size: 0; }" in css
    centred = ".class-add { flex: none; margin: 0; align-items: center; justify-content: center; }"
    assert centred in read_static("css", "projects.css")


def test_the_portuguese_texts_call_a_tag_a_tag():
    words = texts("pt")
    tagged = {key: text for key, text in words.items() if key.startswith(("ui.tags.", "error.tag"))}
    assert tagged and not [key for key, text in tagged.items() if "etiqueta" in text.lower()]
    assert words["ui.tags.title"] == "Tags"


@needs_node
def test_an_answer_without_a_suggestion_is_not_kept_so_a_later_one_shows():
    expression = """await (async () => {
        const answers = [{ has_suggestion: false }, { has_suggestion: true, level: "uncertain" }];
        const answer = { ok: true, status: 200, headers: new Headers() };
        globalThis.fetch = async () => ({ ...answer, json: async () => answers.shift() });
        const reader = createSuggestions({ projectId: "p0001", type: "anomaly" });
        const first = await reader.load("i1");
        const second = await reader.load("i1");
        const kept = await reader.load("i1");
        return [first.has_suggestion, second.has_suggestion, kept === second];
    })()"""
    assert node_json(("components", "label-suggestion.js"), "createSuggestions", expression) == [
        False,
        True,
        True,
    ]


def test_the_reason_learn_is_off_names_the_normal_images_the_chosen_family_needs():
    panel = read_static("js", "components", "learn-panel.js")
    assert "minimum: formatNumber(state.min_classes)" in panel and "count: state.needed" in panel
    for language in ("en", "pt"):
        words = texts(language)
        assert (
            "ui.learn.reason.need_normal" not in words
        )  # the old sentence said 1, whatever the family needs
        assert all("{minimum}" in words[f"ui.learn.reason.need_normal.{form}"] for form in ("one", "other"))
    assert texts("en")["ui.learn.reason.need_normal.other"].startswith("Label {shown} more images as Normal")


@needs_node
def test_the_header_learn_sends_and_names_the_family_and_size_kept_from_train():
    expression = """(() => {
        const kept = new Map();
        const storage = { getItem: (k) => kept.get(k) ?? null, setItem: (k, text) => kept.set(k, text) };
        globalThis.window = { localStorage: storage };
        const variants = [{ id: "vits14", label: "ViT-S/14" }, { id: "vitb14", label: "ViT-B/14" }];
        const both = { cpu: { variant: "vits14" }, cuda: { variant: "vits14" } };
        const family = (id, name, recommended) => (
            { id, functionality: "anomaly", name: { en: name }, recommended_for: recommended, defaults: both,
              variants }
        );
        const families = [family("ano-anomalydino", "AnomalyDINO", ["cpu"]),
            family("ano-dinomaly", "Dinomaly", [])];
        const panel = { getOptions: null, projectId: "p0001", type: "anomaly", families };
        const named = () => learnModelName(families, "anomaly", readTrainChoice("p0001", "anomaly"));
        const before = [panelOptions(panel), named()];
        const chosen = { family: "ano-dinomaly", variant: "vitb14", params: { steps: 800 } };
        saveTrainChoice("p0001", "anomaly", chosen);
        saveTrainChoice("p0001", "segmentation", { family: "sem-memory-dense", variant: "s" });
        const after = [panelOptions(panel), named()];
        const gone = panelOptions({ ...panel, families: families.slice(0, 1) });
        const train = panelOptions({ ...panel, getOptions: () => ({ family: "ano-musc" }) });
        return [before, after, gone, train, readTrainChoice("p0001", "segmentation")];
    })()"""
    names = "learnModelName, panelOptions, readTrainChoice, saveTrainChoice"
    before, after, gone, train, other = node_json(("components", "train-choice.js"), names, expression)
    assert before == [{}, {"name": "AnomalyDINO · ViT-S/14", "chosen": False}]
    assert after == [
        {"family": "ano-dinomaly", "variant": "vitb14"},
        {"name": "Dinomaly · ViT-B/14", "chosen": True},
    ]
    assert gone == {} and train == {"family": "ano-musc"} and other is None
    panel = read_static("js", "components", "learn-panel.js")
    assert "getOptions = null" in panel and "s.getOptions()" not in panel and "modelNote(s)" in panel
    train_panel = read_static("js", "components", "train-panel.js")
    assert "saveTrainChoice(s.project.id, s.project.type, s.picker.choice())" in train_panel
    assert "query: startQuery(s.project)" in train_panel


@needs_node
def test_reset_to_defaults_shows_only_when_the_choice_differs_and_says_it_restored_them():
    expression = (
        "[atDefaults({ variant: 'a', params: {} }, 'a'), atDefaults({ variant: 'b', params: {} }, 'a'),"
        " atDefaults({ variant: 'a', params: { k: 2 } }, 'a')]"
    )
    assert node_json(("components", "model-picker.js"), "atDefaults", expression) == [True, False, False]
    picker = read_static("js", "components", "model-picker.js")
    assert 'title: t("ui.models.picker.reset_help"), hidden: true, onclick: () => resetChoice(s)' in picker
    assert "onChange: () => formChanged(s)" in picker
    reset = picker[picker.index("function resetChoice(s) {") :]
    reset = reset[: reset.index("\n}")]
    assert "s.said.textContent = text" in reset and 'showToast(text, { kind: "ok" })' in reset
    assert texts("en")["ui.models.picker.reset"] == "Reset to defaults"
    assert texts("pt")["ui.models.picker.reset"] == "Restaurar padrões"


def test_the_learn_button_of_train_spans_its_column_and_the_device_control_fits_its_choices():
    css = read_static("css", "models.css")
    assert ".side-actions { display: grid; gap: var(--space-2); justify-items: stretch;" in css
    assert (
        ".side-actions .learn-host { flex-direction: column; align-items: stretch; text-align: center; }"
        in css
    )
    assert ".train-side .field > .segmented { align-self: flex-start; }" in css


def css_rules(css: str, selector: str) -> list[str]:
    """Give the declarations of every rule of a stylesheet whose selector list names a selector.

    Args:
        css: the stylesheet.
        selector: the selector, for example ``".label-work"``.

    Returns:
        The declarations of each rule, in the order of the stylesheet.
    """
    pattern = r"(?:^|[{},])\s*([^{}]*?" + re.escape(selector) + r"(?![\w-])[^{}]*)\{([^{}]*)\}"
    return [body for _, body in re.findall(pattern, css)]


def picture_floor(css: str) -> tuple[int, int]:
    """Read the floor of the picture of Label: the pixels and the share of the window height.

    Args:
        css: the stylesheets of Label.

    Returns:
        ``(pixels, percent)`` of ``--picture-min: max(<pixels>px, <percent>dvh)``.
    """
    found = re.search(r"--picture-min: max\((\d+)px, (\d+)dvh\)", css)
    assert found, "the picture of Label has no floor"
    return int(found.group(1)), int(found.group(2))


def test_the_picture_of_label_never_shrinks_under_its_floor_on_a_short_window():
    """A zoomed page or a short window collapsed the picture to a strip (#1370).

    The picture keeps max(320 px, 60% of the window) and the page scrolls when the rows around it do not fit.
    """
    css = read_label_css()
    pixels, percent = picture_floor(css)
    assert pixels >= 320 and percent >= 60
    work = css_rules(css, ".label-work")
    assert any("min-block-size: var(--picture-min)" in body for body in work)
    # no later rule of the wide layouts lowers the floor (a phone has its own image row of 46% of the screen)
    wide = css[css.index("--picture-min") : css.index("/* ---------- narrower screens")]
    assert all("min-block-size: 0" not in body for body in css_rules(wide, ".label-work"))
    # the blocks around the picture grow with it, so the page scrolls instead of squeezing it
    assert "body[data-workspace] .label-layout { flex: 1 0 auto; }" in css
    assert ".label-queue { contain: size; }" in css  # the side lists scroll inside the stage height
    assert ".label-classes { contain: size; }" in css
    page = [body for body in css_rules(css, "body[data-workspace] .page") if "overflow" in body]
    assert page and all("overflow-y: auto" in body for body in page)


GEOMETRY = ("components", "curation", "map-geometry.js")


@needs_node
def test_a_point_goes_to_the_canvas_and_back_and_the_zoom_keeps_the_point_under_the_pointer():
    code = """(() => {
      const size = { width: 440, height: 440 };
      const view = { zoom: 2, x: 0.1, y: -0.2 };
      const [px, py] = toScreen(view, size, 0.3, 0.4);
      const [x, y] = toWorld(view, size, px, py);
      const zoomed = zoomAt(view, size, 100, 150, 1.5);
      const [wx, wy] = toWorld(view, size, 100, 150);
      const [zx, zy] = toWorld(zoomed, size, 100, 150);
      return { back: [x, y], same: [wx - zx, wy - zy], zoom: zoomed.zoom };
    })()"""
    found = node_json(GEOMETRY, "toScreen, toWorld, zoomAt", code)
    assert found["back"] == pytest.approx([0.3, 0.4]) and found["same"] == pytest.approx([0, 0], abs=1e-9)
    assert found["zoom"] == pytest.approx(3.0)


@needs_node
def test_the_zoom_stays_between_its_limits():
    code = """[
      zoomAt({zoom: 39, x: 0, y: 0}, {width: 100, height: 100}, 50, 50, 5).zoom,
      zoomAt({zoom: 0.6, x: 0, y: 0}, {width: 100, height: 100}, 50, 50, 0.1).zoom,
    ]"""
    assert node_json(GEOMETRY, "zoomAt", code) == [40, 0.5]


@needs_node
def test_points_inside_a_shape_and_a_box_from_two_corners():
    code = """(() => {
      const xs = [0, 0.5, 2, -0.5];
      const ys = [0, 0.5, 2, 0.1];
      const box = boxPolygon([-1, -1], [1, 1]);
      return { box, inside: pointsInside(xs, ys, box), few: pointsInside(xs, ys, [[0, 0], [1, 1]]) };
    })()"""
    found = node_json(GEOMETRY, "boxPolygon, pointsInside", code)
    assert found["box"] == [[-1, -1], [1, -1], [1, 1], [-1, 1]]
    assert found["inside"] == [0, 1, 3] and found["few"] == []


@needs_node
def test_the_hull_keeps_the_corners_and_the_simplified_outline_keeps_the_limit():
    code = """(() => ({
      hull: convexHull([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]).length,
      pair: convexHull([[0, 0], [1, 1]]).length,
      kept: simplify(Array.from({ length: 300 }, (_, i) => [i, i]), 24).length,
      short: simplify([[0, 0], [1, 1]], 24).length,
      centre: centre([[0, 0], [2, 4]]),
    }))()"""
    found = node_json(GEOMETRY, "convexHull, simplify, centre", code)
    assert found == {"hull": 4, "pair": 2, "kept": 24, "short": 2, "centre": [1, 2]}


def test_the_overview_has_the_line_that_points_to_curation():
    page = read_static("js", "pages", "project.js")
    template = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    link = read_static("js", "components", "curation", "curation-link.js")
    assert 'id="curation-link"' in template and 'mountCurationLink(q("#curation-link"), project)' in page
    assert "counts.leaks" in link and "ui.curation.overview_open" in link and '"data_tab"' in link


@needs_node
def test_the_hover_tip_keeps_16_px_from_the_pointer_and_never_covers_it():
    # issue #1421 (crosshair): near the end and bottom edges the tip sat under the pointer
    code = """(() => {
      const size = { width: 400, height: 300 }, tip = { width: 128, height: 150 };
      const out = [];
      for (const px of [0, 30, 199, 201, 380, 400]) {
        for (const py of [0, 20, 149, 151, 290, 300]) {
          const [x, y] = tipPlace(px, py, size, tip);
          const gap = Math.max(x - px, px - (x + tip.width), y - py, py - (y + tip.height));
          out.push([gap, x >= 0 && y >= 0 && x + tip.width <= size.width && y + tip.height <= size.height]);
        }
      }
      return out;
    })()"""
    found = node_json(("components", "curation", "map-tools.js"), "tipPlace", code)
    assert all(gap >= 16 and inside for gap, inside in found)


def test_the_whole_map_frame_shows_a_crosshair_for_every_tool():
    css = read_static("css", "curation.css")
    assert all("cursor: crosshair" in body for body in css_rules(css, ".cur-map-frame"))
    assert all("cursor: crosshair" in body for body in css_rules(css, ".cur-canvas") if "cursor" in body)
    scripts = "".join(
        read_static("js", "components", "curation", name)
        for name in ("map-tools.js", "map-render.js", "curation-map.js", "map-geometry.js")
    )
    assert ".cursor" not in scripts and "grab" not in scripts  # no tool turns it into a pointer or a hand


@needs_node
def test_the_map_keys_pick_a_tool_zoom_fit_and_list_the_keys():
    # issue #1421 (toolbar): V B L H, Space, 0, + and -, ? on the focused map; other keys do nothing
    code = """[
      "v", "B", "l", "h", " ", "0", "+", "=", "-", "?", "x",
    ].map((key) => keyAction({ key })).concat([keyAction({ key: "b", ctrlKey: true })])"""
    found = node_json(("components", "curation", "map-toolbar.js"), "keyAction", code)
    assert found == [
        "tool:click",
        "tool:box",
        "tool:lasso",
        "tool:pan",
        "pan-hold",
        "fit",
        "zoom-in",
        "zoom-in",
        "zoom-out",
        "shortcuts",
        None,
        None,
    ]


def test_the_map_toolbar_has_three_groups_and_map_options_holds_the_layout():
    # issue #1421 (toolbar): Clear selection leaves the toolbar for the x of the action bar
    toolbar = read_static("js", "components", "curation", "map-toolbar.js").replace("\r\n", "\n")
    assert "m.toolbar.replaceChildren(tools, view, group);" in toolbar
    options = toolbar[toolbar.index("function paintOptions(") :]
    options = options[: options.index("\n}\n")]
    for key in ("ui.curation.map.layout", "ui.curation.map.recompute", "ui.curation.map.install"):
        assert key in options
    assert "ui.curation.map.clear" not in toolbar
    map_js = read_static("js", "components", "curation", "curation-map.js")
    assert (
        "layoutLine" not in map_js and "mapKeyDown(m, event)" in map_js and "buildZoomControls(m)" in map_js
    )
    assert "ui.curation.map.clear" in read_static("js", "components", "curation", "curation-actions.js")


@needs_node
def test_a_click_off_the_points_picks_a_cluster_only_while_the_clusters_are_shown():
    # issue #1421 (Show clusters): hidden, Select picks points only, never a cluster
    geometry = STATIC_DIR.joinpath("js", *GEOMETRY).as_uri()
    code = (
        f'await import("{geometry}").then(({{ homeView, toScreen }}) => {{'
        """
      const xs = [-0.5, -0.4, -0.45, 0.5, 0.6, 0.55], ys = [-0.5, -0.5, -0.4, 0.5, 0.5, 0.6];
      const data = { ids: ["a", "b", "c", "d", "e", "f"], x: xs, y: ys, cluster: [0, 0, 0, 1, 1, 1] };
      const size = { width: 400, height: 400 };
      const [px, py] = toScreen(homeView(), size, -0.45, -0.47);
      return [true, false].map((showClusters) => {
        const picks = [];
        const hooks = { onPick: (...args) => picks.push(args) };
        const m = { data, size, view: homeView(), showClusters, hooks };
        clickAt(m, px, py, false);
        return picks[0];
      });
    })"""
    )
    shown, hidden = node_json(("components", "curation", "map-tools.js"), "clickAt", code)
    assert shown == [[0, 1, 2], False, 0] and hidden == [[], False, -1]


def test_the_show_clusters_switch_hides_hulls_numbers_and_chips_and_is_kept_per_project():
    toolbar = read_static("js", "components", "curation", "map-toolbar.js")
    assert 'role: "switch"' in toolbar and "`curation_clusters.${projectId}`" in toolbar
    assert (
        'c: "clusters", C: "clusters"' in toolbar and '["C", t("ui.curation.map.show_clusters")]' in toolbar
    )
    render = read_static("js", "components", "curation", "map-render.js").replace("\r\n", "\n")
    assert "if (m.showClusters !== false) {\n    drawClusters(ctx, m, palette);" in render
    map_js = read_static("js", "components", "curation", "curation-map.js")
    assert "m.clusterList.hidden = !m.showClusters;" in map_js and "ui.curation.map.clusters_hidden" in map_js


@needs_node
def test_a_bar_menu_item_that_changes_nothing_is_disabled_with_its_reason_and_says_how_many_change():
    # issue #1421 (action bar): "None has a suggestion.", "All are already kept to measure.", "3 of 10 change"
    code = """[
      selectionNotes({ count: 10, taught: 3, measure: 0, unlabeled: 7, suggested: 10 }),
      selectionNotes({ count: 4, taught: 0, measure: 4, unlabeled: 0 }),
      selectionNotes({ count: 4, taught: 0, measure: 1, unlabeled: 3, suggested: 0 }),
    ]"""
    module = ("components", "curation", "curation-bar-menus.js")
    some, kept, unlabeled = node_json(module, "selectionNotes", code)
    assert some["teach"] == {"disabled": True, "key": "ui.curation.bar.none_measure", "params": {}}
    assert some["measure"] == {
        "disabled": False,
        "key": "ui.curation.bar.some_change",
        "params": {"count": 3, "total": 10},
    }
    assert some["review"] is None and kept["teach"] is None
    assert kept["measure"]["key"] == "ui.curation.bar.all_measure" and kept["review"]["disabled"] is True
    assert unlabeled["measure"]["key"] == "ui.curation.bar.none_labeled"
    assert unlabeled["review"]["key"] == "ui.curation.bar.none_suggested"
    assert texts("pt")["ui.curation.bar.none_suggested"] == "Nenhuma tem sugestão."
    assert texts("en")["ui.curation.bar.some_change.other"] == "{count} of {total} change"


def test_the_action_bar_is_label_view_role_more_and_exclude_and_pt_says_usar_para_ensinar():
    # issue #1421 (action bar): one primary, two menus, one destructive; Save as region leaves Regions
    bar = read_static("js", "components", "curation", "curation-actions.js")
    order = [
        "clear,",
        '"ui.curation.label_n"',
        "viewButton(hooks),",
        "role,",
        "more,",
        "excludeMenu(",
    ]
    assert 'text: t("ui.curation.bar.view_images")' in bar
    start = bar.index("const buttons = [")
    places = [bar.index(part, start) for part in order]
    assert places == sorted(places) and "createMenu" not in bar
    assert 'kind: "danger", title: t("ui.curation.bar.exclude_help")' in bar
    for key in ("teach", "measure", "review", "open_images", "save_region", "create_tag"):
        assert f't("ui.curation.bar.{key}_help")' in bar
    pt, en = texts("pt"), texts("en")
    assert pt["ui.curation.teach_with"] == "Usar para ensinar"
    assert en["ui.curation.teach_with"] == "Use to teach"
    assert (pt["ui.curation.bar.role"], pt["ui.curation.bar.more"]) == ("Papel", "Mais")
    assert pt["ui.curation.label_n.other"] == "Rotular {count}"
    assert en["ui.curation.show_images"] == "Open in Images"
    assert not [key for key, text in pt.items() if key.startswith("ui.curation") and "exclu" in text.lower()]
    regions = read_static("js", "components", "curation", "curation-regions.js")
    assert "from_selection" not in regions and "ui.curation.region.from_selection" not in pt
    selection = read_static("js", "components", "curation", "curation-selection.js")
    assert "const ticked = s.grid.selectedIds().filter((id) => selected.has(id));" in selection


@needs_node
def test_with_the_clusters_hidden_the_empty_selection_never_mentions_a_cluster():
    # issue #1421: hidden clusters still read "Pick a cluster or draw on the map"
    code = "[[true, true], [true, false], [false, true], [false, false]].map(([c, f]) => emptyKey(c, f))"
    keys = node_json(("components", "curation", "curation-findings-view.js"), "emptyKey", code)
    assert keys[:2] == ["ui.curation.nothing_selected", "ui.curation.nothing_selected_plain"]
    for lang in ("pt", "en"):
        hidden = [texts(lang)[key] for key in keys[2:]]
        assert all("cluster" not in text.lower() for text in hidden), hidden
    assert "m.onClusters?.();" in read_static("js", "components", "curation", "map-toolbar.js")


@needs_node
def test_the_gallery_steps_to_the_previous_and_next_group_and_stops_at_either_end():
    # issue #1421 (gallery): [ and ] go to the previous and next cluster or region
    code = "[stepGroup([0, 1, 2], 1, -1), stepGroup([0, 1, 2], 1, 1), stepGroup([0, 1, 2], 0, -1), "
    code += 'stepGroup(["r1", "r2"], "r2", 1), stepGroup([0, 1], 5, 1)]'
    module = ("components", "curation", "curation-gallery.js")
    assert node_json(module, "stepGroup", code) == [0, 2, None, None, None]


def test_the_gallery_opens_from_four_places_and_a_tile_click_opens_the_lightbox():
    # issue #1421 (gallery): View images, a double click on a cluster, Enter on a chip or region, Show images;
    # the selection grid under the map ignored a click (its onOpen was empty)
    curation = read_static("js", "components", "curation", "curation.js")
    assert "onOpen: (index) => viewImage(s, s.grid, index), clickOpens: true" in curation
    assert "view: () => openGroup(s, currentGroup(s))" in curation
    assert "onOpenGroup: (group) => openGroup(s, group)" in curation
    tools = read_static("js", "components", "curation", "map-tools.js")
    assert 'm.onOpenGroup?.({ kind: "cluster", id: m.focusCluster });' in tools
    map_js = read_static("js", "components", "curation", "curation-map.js")
    assert 'if (event.key === "Enter" && chip) {' in map_js
    regions = read_static("js", "components", "curation", "curation-regions.js")
    assert regions.count('hooks.open({ kind: "region", id: region.id })') == 2
    grid = read_static("js", "components", "image-grid.js")
    assert "} else if (s.clickOpens) {\n    setActive(s, index);\n    s.onOpen(index);" in grid.replace(
        "\r\n", "\n"
    )
    gallery = read_static("js", "components", "curation", "curation-gallery.js")
    assert 'event.key === "[" ? -1 : 1' in gallery and "clickOpens: true" in gallery
    assert "g.dialog.showModal();" in gallery and "createActionBar(s," in gallery
    css = read_static("css", "curation.css")
    assert ".cur-gallery .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }" in css
    assert texts("pt")["ui.curation.gallery.back"] == "Voltar ao mapa"
    assert texts("en")["ui.curation.gallery.title.other"] == "{source} · {count} images"


def test_the_gallery_opens_with_the_whole_group_ticked_and_its_bar_acts_on_the_ticked_images():
    # issue #1440: the bar said "Label 8" with no image ticked, and Space dropped the selection to one image
    gallery = read_static("js", "components", "curation", "curation-gallery.js")
    assert "g.grid.selectAll(s.ids);" in gallery and "ids: () => g.grid.selectedIds()," in gallery
    assert "galleryIds" not in gallery
    grid = read_static("js", "components", "image-grid.js")
    assert "selectAll: (ids) => selectEverything(s, ids)," in grid
    assert "function selectEverything(s, ids = s.images.map((image) => image.id)) {" in grid


def test_the_regions_panel_draws_no_empty_part_and_the_curation_tab_is_translated_in_pt():
    # issue #1420: a missing block was drawn as the text "null"; the pt tab read "Curation"
    regions = read_static("js", "components", "curation", "curation-regions.js")
    assert "element.replaceChildren(...parts.filter(Boolean));" in regions
    words = json.loads((STATIC_DIR.parent.parent / "i18n" / "pt.json").read_text(encoding="utf-8"))
    assert words["ui.curation.tab"] == "Curadoria" and "Curation" not in words["ui.curation.overview_open"]


@needs_node
def test_a_view_keeps_the_filters_of_the_data_page_and_matches_them_again():
    # issue #1315: a view keeps the segment, the classes, the tags and the search; another filter leaves it
    expression = """(() => {
        const s = {filter: {kind: "status", classIds: ["c2", "c1"], status: ["complete"]},
            tags: {names: ["Night"], mode: "any"}, nameText: "train"};
        const kept = filterOfPage(s);
        const again = {...kept, class_ids: ["c1", "c2"], tags: ["night"]};
        return [kept, sameViewFilter(kept, again), sameViewFilter(kept, {...kept, search: "other"})];
    })()"""
    assert node_json(("components", "data", "data-views.js"), "filterOfPage, sameViewFilter", expression) == [
        {
            "kind": "labeled",
            "class_ids": ["c2", "c1"],
            "level": None,
            "include_reference": False,
            "tags": ["Night"],
            "tag_mode": "any",
            "search": "train",
        },
        True,
        False,
    ]


def test_the_data_page_draws_the_views_after_the_tag_filter_and_opens_the_view_of_the_address():
    library = read_static("js", "components", "data-library.js")
    assert "buildTags(s);\n  buildViews(s);" in library.replace("\r\n", "\n")
    assert "await restoreView(s);" in library
    assert library.index("restoreView(s)") < library.index("openPage(s)")
    views = read_static("js", "components", "data", "data-views.js")
    assert "s.tagFilter.element.after(element);" in views
    paint = read_static("js", "components", "data", "data-paint.js").replace("\r\n", "\n")
    assert "paintViews(s);\n}" in paint


def test_the_model_line_of_data_and_label_changes_the_version_with_the_make_current_flow():
    """Change version picks an earlier version without learning again, through Make current (#1359)."""
    fold = read_static("js", "components", "learn-fold.js")
    panel = read_static("js", "components", "learn-panel.js")
    # the same flow and dialog as Models > Versions: no second way to make a version current
    assert 'import { confirmMakeCurrent, makeCurrent } from "./version-actions.js";' in fold
    assert "/current" not in fold and "method:" not in fold
    assert "referenceCell(card)" in fold and 'el("span", { text: t("ui.models.versions.current") })' in fold
    assert 'el("div", { class: "learn-fold-row", hidden: true }, s.folded, s.switcher.element)' in panel
    assert "s.onLearned(null);" in panel  # Data and Label read the suggestions again
    # a version older than the newest writes the suggestions: the line says so
    assert "current !== null && newest !== undefined && current !== newest" in fold
    for name in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{name}.json").read_text(encoding="utf-8"))
        assert "{newest}" in words["ui.learn.switch.earlier"] and words["ui.learn.switch"]


@needs_node
def test_the_curation_map_fills_the_window_height_side_by_side_and_stays_square_when_stacked():
    # issue #1421 (layout): from 1100 px the map is the window less its head; issue #1441:
    # the room above and under is measured (a fixed 200 px left it 144 px below the fold), at least 480 px
    code = "[mapHeight(1200, {width: 1920, height: 1000}, 402), "
    code += (
        "mapHeight(700, {width: 1440, height: 900}, 442), mapHeight(500, {width: 900, height: 900}, 300), "
    )
    code += "mapHeight(900, {width: 1000, height: 1200}), "
    code += "mapHeight(1200, {width: 1920, height: 1080}, 300.6)]"
    module = ("components", "curation", "curation-map.js")
    assert node_json(module, "mapHeight", code) == [598, 480, 500, 640, 779]
    source = read_static("js", "components", "curation", "curation-map.js")
    assert "roomAround(m))" in source and "observer.observe(document.body);" in source


def test_the_gallery_sizes_and_the_data_header_buttons_are_44_px_tap_targets_on_a_phone():
    # issue #1442: at 375 px the S M L buttons were 36 px wide and Import, Export, Trash and Learn 40 px high
    curation = read_static("css", "curation.css")
    assert (
        "  .cur-gallery .btn-icon, .cur-gallery-sizes .btn { min-inline-size: var(--hit-min); }" in curation
    )
    data = read_static("css", "data.css")
    assert "  .data-actions .menu > .btn, .data-actions .btn { min-block-size: var(--hit-min); }" in data


def test_the_wide_curation_has_a_side_column_and_the_phone_never_scrolls_sideways():
    # issue #1421 (layout): at 1440 px the checks are one row of chips and a 22 rem column holds the clusters,
    # the regions and the selection line; at 375 px the checks wrapped in a strip that scrolled sideways
    css = read_static("css", "curation.css")
    chips = "@media (min-width: 1440px), (max-width: 767px) {\n  .cur-tiles { display: flex; flex-wrap: wrap;"
    assert chips in css
    assert "overflow-x: auto" not in css and "scroll-snap" not in css
    assert '"map clusters" "map regions" "map summary"' in css and "minmax(0, 1fr) 22rem" in css
    assert ".cur-maprow, .cur-side { display: contents; }" in css
    assert ".cur-bar-host { position: static; }" not in css
    assert ".cur-bar-host { inset-block-end: calc(3.5rem + env(safe-area-inset-bottom, 0px)); }" in css
    curation = read_static("js", "components", "curation", "curation.js")
    assert 'el("div", { class: "cur-side" }, s.map.clusters, s.regionsPanel.element)' in curation
    assert len(curation.splitlines()) <= 500


def test_the_phone_bar_keeps_label_view_and_more_actions_and_moves_the_rest_to_its_menu():
    # issue #1421 (layout): on a phone the bar is [×] Label N · View · ⋯, and ⋯ holds Role, More and Exclude
    actions = read_static("js", "components", "curation", "curation-actions.js")
    sheet = 'sheetMenu(t("ui.curation.bar.more_actions"), (panel, close) => fillSheet(s, hooks, panel, close)'
    assert sheet in actions
    assert "...roleItems(s, hooks, notes), ...moreItems(s, hooks, notes)" in actions
    assert "...excludeParts(s, hooks, close)]" in actions
    css = read_static("css", "curation.css")
    assert ".cur-actions .cur-bar-role, .cur-actions .cur-bar-more, .cur-actions .cur-bar-exclude," in css
    assert texts("pt")["ui.curation.bar.more_actions"] == "Mais ações"
    assert texts("en")["ui.curation.bar.view_short"] == "View"


def test_tags_and_saved_filters_explain_themselves_and_pt_says_filtros_salvos():
    # issue #1421 (Tags and Views): "Views" read as a screen in pt; neither control said what it does
    pt, en = texts("pt"), texts("en")
    assert (pt["ui.views.button"], en["ui.views.button"]) == ("Filtros salvos", "Saved filters")
    assert pt["ui.views.tooltip"] == "Guarde os filtros atuais com um nome e volte a eles com um clique."
    assert en["ui.tags.tooltip"].startswith("Mark images with your own words (e.g. night, batch 3)")
    assert pt["ui.views.empty"].startswith("Nenhum filtro salvo. Escolha estado, classe, tags ou busca")
    assert pt["ui.tags.no_selection"] == "Selecione imagens para dar uma tag."
    assert pt["ui.curation.region.tag_hint"].startswith("Uma região é uma área do mapa")
    for lang in (pt, en):
        views = [key for key in lang if key.startswith(("ui.views.", "error.view_"))]
        assert not [key for key in views if re.search(r"\bviews?\b", lang[key], re.IGNORECASE)]
    views = read_static("js", "components", "data", "data-views.js")
    assert 's.viewsButton.title = t("ui.views.tooltip");' in views
    assert "s.viewsPanel.replaceChildren(help, list," in views and 'text: t("ui.views.help")' in views
    tag_filter = read_static("js", "components", "tag-filter.js")
    assert '"data-i18n-title": "ui.tags.tooltip"' in tag_filter
    assert "s.panel.replaceChildren(help, el(" in tag_filter and "s.panel.replaceChildren(\n    help," in (
        tag_filter.replace("\r\n", "\n")
    )
    tags = read_static("js", "components", "data", "data-tags.js")
    assert 'id: "selection-tags", title: t("ui.tags.tooltip"), "data-i18n-title": "ui.tags.tooltip"' in tags
    assert 'text: t("ui.tags.no_selection")' in tags
    regions = read_static("js", "components", "curation", "curation-regions.js")
    assert 't("ui.curation.region.tag_hint")' in regions
    css = read_static("css", "tags.css")
    assert "#data-class-filters .data-views, #data-class-filters .tag-filter { position: static; }" in css


DOCS = Path(__file__).resolve().parents[3] / "docs"


def test_the_docs_list_the_same_map_shortcuts_as_the_question_mark_of_the_map():
    # issue #1421 (docs): the shortcuts of UX.md and the pt guide match the "?" of the Curation map
    toolbar = read_static("js", "components", "curation", "map-toolbar.js")
    body = toolbar[toolbar.index("export function mapShortcuts()") :]
    body = body[: body.index("];")]
    rows = re.findall(r'\[(?:"([^"]+)"|t\("([^"]+)"\)), t\("([^"]+)"\)\]', body)
    assert len(rows) == 11
    for doc, lang in (("UX.md", "en"), ("GUIA.pt-BR.md", "pt")):
        words = texts(lang)
        text = (DOCS / doc).read_text(encoding="utf-8")
        for key, key_text, action in rows:
            assert f"| `{key or words[key_text]}` | {words[action]} |" in text, (doc, key or key_text)
    ux = (DOCS / "UX.md").read_text(encoding="utf-8")
    assert '*saved filters* ("filtros salvos"' in ux and '*gallery* ("galeria")' in ux
    assert '*Show clusters* ("Mostrar clusters"' in ux and "the tiles scroll sideways" not in ux
    guide = (DOCS / "GUIA.pt-BR.md").read_text(encoding="utf-8")
    assert "## A janela Curadoria" in guide and "**Filtros salvos**" in guide


@needs_node
def test_the_search_by_text_starts_with_the_kept_backbone_and_says_where_it_stands():
    # issue #1331: the backbone kept for the project wins while it is offered, else the default of the server
    options = '[{component: "siglip2"}, {component: "pe"}, {component: "tips"}]'
    picked = node_json(
        ("components", "text-search-state.js"),
        "pickBackbone",
        f'[pickBackbone({options}, "pe", "siglip2"), pickBackbone({options}, "gone", "tips"), '
        f"pickBackbone({options}, null, null), pickBackbone([], null, null)]",
    )
    assert picked == ["pe", "tips", "siglip2", None]
    code = """[
      preparationHint({images: 20, embedded: 20, download_bytes: 0}),
      preparationHint({images: 20, embedded: 5, download_bytes: 0}),
      preparationHint({images: 20, embedded: 0, download_bytes: 9}),
      preparationHint({images: 0, embedded: 0, download_bytes: 9}),
      jobLine({state: "queued", progress: {done: 0, total: 0}}).key,
      jobLine({state: "running", progress: {done: 4, total: 20, unit: "items", phase: "embed"}}),
      jobLine({state: "running", progress: {done: 9, total: 90, unit: "bytes", phase: "download"}}).key,
      jobLine({state: "running", progress: {done: 0, total: 1, phase: "encode_text"}}).key,
      answerLine({ready: false, reason: "no_images"}).key,
      answerLine({ready: false, reason: "not_embedded"}).key,
      answerLine({ready: true, reason: null}),
      endLine(null).key, endLine({state: "cancelled"}).key, endLine({state: "failed"}).key,
      endLine({state: "done"}),
      backboneName({component: "pe", name: {pt: "PE pt", en: "PE"}}, "pt"),
      backboneName({component: "x"}, "en")
    ]"""
    names = "pickBackbone, preparationHint, jobLine, answerLine, endLine, backboneName"
    found = node_json(("components", "text-search-state.js"), names, code)
    assert found[0] is None and found[3] is None
    assert found[1] == {"key": "ui.text_search.hint_embed", "values": {"count": 15}}
    assert found[2]["key"] == "ui.text_search.hint_download"
    assert found[4] == "ui.text_search.queued"
    assert found[5]["key"] == "ui.text_search.step_embed_count"
    assert (found[5]["done"], found[5]["total"]) == (4, 20)
    assert found[6:8] == ["ui.text_search.step_download", "ui.text_search.step_encode"]
    assert found[8:11] == ["ui.text_search.no_images", "ui.text_search.not_ready", None]
    assert found[11:15] == [
        "ui.text_search.still_running",
        "ui.text_search.cancelled",
        "ui.text_search.failed",
        None,
    ]
    assert found[15:] == ["PE pt", "x"]


@needs_node
def test_a_selection_of_curation_keeps_the_order_it_was_made_in():
    # issue #1331: a search by text gives the images best first; the server keeps them in the project's order
    kept = node_json(
        ("components", "curation", "curation-selection.js"),
        "keptInOrder",
        'keptInOrder(["c", "a", "x", "b"], ["a", "b", "c"])',
    )
    assert kept == ["c", "a", "b"]


def test_the_search_by_text_is_a_filter_of_images_and_a_selection_of_curation(client):
    # issue #1331: one box in the Images toolbar and one in the head of Curation; no grid or bar of its own
    page = client.get("/").text
    assert '<div id="data-text-search"></div>' in page and '<div id="data-text-status"></div>' in page
    build = read_static("js", "components", "data", "data-build.js")
    assert "onResults: (ids, query) => setIds(s, ids, query), onClear: () => setIds(s, [])" in build
    chip = read_static("js", "components", "ids-chip.js")
    assert 'export const TEXT_KEY = "text";' in chip and 't("ui.text_search.chip", { count, query })' in chip
    curation = read_static("js", "components", "curation", "curation.js")
    assert "createCurationSearch(s, (ids, source) => select(s, ids, source))" in curation
    assert "leaveSearch(s, source);" in curation
    search = read_static("js", "components", "text-search.js")
    assert 'event.key === "Enter"' in search and 'event.key === "Escape"' in search
    assert 'error.code === "weights_consent_required" && !consent' in search
    assert '"ui.text_search.consent_accept"' in search and "/api/jobs/${current.id}" in search
    assert "createImageGrid" not in search and "selection-bar" not in search
    css = read_static("css", "data.css")
    assert ".text-search .input, .text-search .btn { min-block-size: var(--control-row);" in css
    assert ".text-search .btn, .text-search .input { min-block-size: var(--hit-min); }" in css
    for lang in ("pt", "en"):
        words = texts(lang)
        assert "{name}" in words["ui.text_search.note"] and "{query}" in words["ui.text_search.source"]


def test_the_training_set_dialog_warns_of_the_classes_a_part_holds_none_of():
    dialog = read_static("js", "components", "training-set-dialog.js")
    assert "preview.empty" in dialog and "ui.trainset.few.empty" in dialog
    assert "preview.few.length === 0 && preview.empty.length === 0" in dialog
    for language in ("pt", "en"):
        path = STATIC_DIR.parents[1] / "i18n" / f"{language}.json"
        words = json.loads(path.read_text(encoding="utf-8"))
        assert "{classes}" in words["ui.trainset.few.empty"]


@needs_node
def test_the_groups_of_evaluate_name_each_group_note_the_floor_and_link_the_errors_of_a_worse_group():
    names = "groupingsOf, groupName, noteKey, errorsHref, cutsText, shareText, groupsErrorText"
    ids = ", ".join(f"'i{n:03d}'" for n in range(520))
    expression = (
        "[groupingsOf('classification'), groupingsOf('anomaly'), groupingsOf('detection'),"
        " groupingsOf('segmentation'), groupName('night', 'tag'), groupName(null, 'tag'),"
        " groupName('', 'batch'),"
        " groupName('small', 'size'), noteKey({status: 'not_enough_data'}, 'macro_f1'),"
        " noteKey({status: 'not_enough_data'}, 'auroc'), noteKey({status: 'none'}, 'map50'),"
        " noteKey({status: 'measured', much_worse: true}, 'map50'), noteKey({status: 'measured'}, 'map50'),"
        " errorsHref('p0001', {error_ids: ['i001', 'i002']}), errorsHref('p0001', {error_ids: []}),"
        f" errorsHref('p0001', {{error_ids: [{ids}]}}).split(',').length, shareText(0.0033), shareText(0.03),"
        " groupsErrorText({code: 'groups_not_available', params: {reason: 'output'}}),"
        " groupsErrorText({code: 'groups_not_available', params: {reason: 'answers_not_kept'}})]"
    )
    found = node_json(("components", "evaluate-groups.js"), names, expression)
    cls, anomaly, boxes, masks, tag, untagged, no_batch, small = found[:8]
    short, side, nothing, worse, plain = found[8:13]
    assert cls == anomaly == ["tag", "batch"] and boxes == masks == ["tag", "batch", "size"]
    assert tag == "night" and untagged.endswith("groups.untagged") and no_batch.endswith("groups.no_batch")
    assert small.endswith("groups.size.small")
    assert short == "ui.evaluate.groups.short" and side == "ui.evaluate.groups.short_side"
    assert nothing == "ui.evaluate.groups.nothing" and worse == "ui.evaluate.groups.much_worse"
    assert plain is None
    href, none, capped, small_cut, large_cut, regions, answers = found[13:]
    assert href == "#/p/p0001/data?ids=i001,i002" and none is None and capped == 500  # the most Data takes
    assert (small_cut, large_cut) == ("0.33%", "3%")
    assert regions.endswith("unavailable.output") and answers.endswith("unavailable.answers")
    page = read_static("js", "pages", "evaluate.js")
    assert "groups.element" in page and "showGroups(groups, card)" in page and "groups.cache.clear()" in page
    for language in ("en", "pt"):
        words = texts(language)
        assert "{floor}" in words["ui.evaluate.groups.short"]
        assert "{rest}" in words["ui.evaluate.groups.worse"]
        assert words["ui.evaluate.groups.by.tag"] == "Tag"
    assert texts("pt")["ui.evaluate.groups.by.batch"] == "Batch de importação"
    build = read_static("js", "components", "data", "data-build.js")
    assert "...idsQuery(s.ids) }" in build  # a link with ids filters the first page of the grid too


def test_a_whole_project_is_exported_from_its_menu_and_imported_from_the_header_of_the_list():
    card = read_static("js", "components", "project-card.js")
    assert 'icon: "download", onSelect: () => actions.exportArchive(project)' in card
    page = read_static("js", "pages", "projects.js")
    assert (
        "mountArchive(root, refresh)" in page
        and "exportArchive: (project) => archive.exportProject(project)" in page
    )
    html = (STATIC_DIR.parent / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="import-archive"' in html and 'id="archive-slot"' in html
    panel = read_static("js", "components", "archive-panel.js")
    assert "openArchiveImportDialog((job) => follow(s, job))" in panel
    assert "await s.refresh(ended.result.project)" in panel  # the new project is highlighted in the list
    assert "readSetting(DISMISSED_KEY" in panel  # a hidden report does not come back


def test_the_export_dialog_leaves_images_and_weights_off_and_lists_the_licences_of_the_weights():
    dialogs = read_static("js", "components", "archive-dialogs.js")
    assert (
        "checked" not in dialogs.split("function checkField", 1)[1].split("}", 1)[0]
    )  # both boxes start off
    assert "body = { folder, images: s.images.input.checked, weights: s.weights.input.checked" in dialogs
    assert (
        "/archive/weights`" in dialogs and "licenceItem" in dialogs and "ui.archive.research_only" in dialogs
    )
    assert "list.hidden = !weights.input.checked" in dialogs  # the licences show once the box is ticked
    assert 'mode: "folder"' in dialogs and 'mode: "zip"' in dialogs  # the picker of the imports
    assert "s.warning.confirmed(folder)" in dialogs  # the same warning about a system folder


def test_the_archive_card_has_cancel_and_reports_what_was_restored_and_skipped():
    card = read_static("js", "components", "archive-card.js")
    assert "/api/jobs/${jobId}/cancel" in card and "ui.archive.card.cancel_import_note" in card
    assert "ui.archive.card.restored" in card and "ui.archive.card.skipped" in card
    assert "images_missing" in card and "ui.archive.card.no_images" in card  # a file without images says so
    assert 'code.startsWith("archive_") ? null : nothing' in card  # a refused file says why, once
    texts = json.loads((STATIC_DIR.parent.parent / "i18n" / "en.json").read_text(encoding="utf-8"))
    for code in (
        "archive_exists",
        "archive_folder_not_found",
        "archive_invalid",
        "archive_newer_format",
        "archive_damaged",
    ):
        assert f"error.{code}" in texts


def test_every_dialog_is_removed_without_waiting_for_the_close_event():
    helper = read_static("js", "shell", "dialog.js")
    assert "export function closeAndClean(dialog, onClosed)" in helper
    assert helper.count('addEventListener("close"') == 1 and 'dialog.addEventListener("cancel"' in helper
    for path in (
        ("shell", "dialog.js"),
        ("components", "lightbox.js"),
        ("components", "curation", "curation-gallery.js"),
    ):
        assert "closeAndClean(" in read_static("js", *path)
    for path in (("components", "lightbox.js"), ("components", "curation", "curation-gallery.js")):
        assert 'addEventListener("close"' not in read_static("js", *path)


@needs_node
def test_compare_by_group_notes_the_change_of_each_group_and_follows_the_pair():
    names = "changeNote, compareGroupsErrorText"
    expression = (
        "[changeNote({status: 'measured', change: 'better'}, 'macro_f1'),"
        " changeNote({status: 'measured', change: 'worse'}, 'map50'),"
        " changeNote({status: 'measured', change: 'no_clear_difference'}, 'auroc'),"
        " changeNote({status: 'not_enough_data', change: null}, 'auroc'),"
        " changeNote({status: 'none', change: null}, 'map50'),"
        " compareGroupsErrorText({code: 'groups_not_available', params: {reason: 'answers_not_kept'}}),"
        " compareGroupsErrorText({code: 'groups_not_available', params: {reason: 'output'}})]"
    )
    better, worse, same, short, nothing, answers, regions = node_json(
        ("components", "compare-groups.js"), names, expression
    )
    assert better == {"key": "ui.models.compare.groups.better", "tone": "group-better"}
    assert worse["tone"] == "group-worse" and same["key"] == "ui.models.compare.groups.same"
    assert short == {"key": "ui.evaluate.groups.short_side", "tone": "short-cell"}
    assert nothing["key"] == "ui.evaluate.groups.nothing"
    assert answers.endswith("compare.groups.unavailable_answers") and regions.endswith("unavailable.output")
    panel = read_static("js", "components", "compare-panel.js")
    assert (
        "hideCompareGroups(s.groups);" in panel and "showCompareGroups(s.groups, s.a, s.b, s.asked);" in panel
    )
    for language in ("en", "pt"):
        words = texts(language)
        assert "{version}" in words["ui.models.compare.groups.better"]
        assert "{version}" in words["ui.models.compare.groups.worse"]


def test_the_likely_card_reads_the_target_draws_the_curve_inside_its_box_and_lists_the_level_now():
    found = node_json(
        ("components", "evaluate-likely.js"),
        "readTarget, likelyErrorText, nowText, targetText, TARGET_DEFAULT",
        "[readTarget('95'), readTarget('99,5'), readTarget('40'), readTarget(''), readTarget('abc'),"
        " TARGET_DEFAULT,"
        " likelyErrorText({code: 'coverage_not_available', params: {reason: 'answers_not_kept'}}),"
        " nowText({n: 100, current: {n: 0}}, 'classification'),"
        " nowText({n: 100, current: {n: 4, coverage: 0.04, enough: false}}, 'classification'),"
        " nowText({n: 100, current: {n: 60, coverage: 0.6, enough: true,"
        " accuracy: {value: 0.9, low: 0.8, high: 0.95}}}, 'anomaly'),"
        " targetText({n: 100, target: {target: 0.995, reachable: false, level: null}}),"
        " targetText({n: 100, target: {target: 0.9, reachable: true,"
        " level: {n: 50, coverage: 0.5, accuracy: {value: 0.96, low: 0.91, high: 0.99}}}})]",
    )
    assert found[:6] == [0.95, 0.995, None, None, None, 95]
    assert found[6] == "ui.likely.unavailable.answers"
    assert found[7] == "ui.likely.now_none" and found[8] == "ui.likely.now_short"
    assert found[9] == "ui.likely.now_anomaly" and found[10] == "ui.likely.unreachable"
    assert found[11] == "ui.likely.reached"
    rows = (
        "[{level: 0.9, n: 10, coverage: 0.1, enough: true, accuracy: {value: 1, low: 0.72, high: 1}},"
        " {level: 0.5, n: 50, coverage: 0.5, enough: true, accuracy: {value: 0.9, low: 0.62, high: 0.97}},"
        " {level: 0.1, n: 90, coverage: 0.9, enough: true, accuracy: {value: 0.8, low: 0.7, high: 0.88}}]"
    )
    box = "{width: 560, height: 240, left: 44, right: 16, top: 18, bottom: 30}"
    found = node_json(
        ("components", "likely-chart.js"),
        "likelyLayout, axisFloor, tableRows, edgeAnchor",
        f"(() => {{ const rows = {rows}; const box = {box}; const layout = likelyLayout(rows, box, 0.95);"
        " return [layout.floor, layout.points.map((p) => [Math.round(p.px), Math.round(p.py)]),"
        " layout.band.split(' ').length, layout.yTicks.map((tick) => tick.value),"
        " axisFloor(rows, 0.5), tableRows(rows, {level: 0.3, n: 70, coverage: 0.7}).map((row) => row.level),"
        " tableRows(rows, rows[1]).length, edgeAnchor(540, box), edgeAnchor(50, box),"
        " edgeAnchor(300, box)]; })()",
    )
    floor, points, band, ticks, half, ordered, same, right, left, middle = found
    assert floor == 0.6 and ticks == [0.6, 0.8, 1]  # a tenth under the lowest interval, never cut
    assert points[0] == [94, 18] and points[-1][0] == 494 and all(18 <= y <= 210 for _, y in points)
    assert band == 6 and half == 0.4
    assert ordered == [0.9, 0.5, 0.3, 0.1] and same == 3
    assert (right, left, middle) == ("end", "start", "middle")


@needs_node
def test_the_chosen_likely_level_is_the_last_one_written_with_its_shares_rounded_down():
    cards = (
        "[{number: 1, likely_choice: {chosen_at: '2026-12-01T10:00:00+00:00'}}, {number: 2},"
        " {number: 3, likely_choice: {chosen_at: '2026-12-02T10:00:00+00:00'}}]"
    )
    found = node_json(
        ("components", "likely-choice.js"),
        "latestChoice, percentDown, targetPercent, choiceText",
        f"[latestChoice({cards}).model, latestChoice([{{number: 1}}]), latestChoice(undefined),"
        " percentDown(0.996),"
        " percentDown(0.5), targetPercent(0.995), targetPercent(0.95),"
        " choiceText(3, {accuracy: {value: 0.9, low: 0.8, high: 0.95}}, 'classification', true)]",
    )
    assert found[:3] == [3, None, None]
    assert found[3] == "99%" and found[4] == "50%"  # 99.6% right never reads as 100%
    assert found[5] == "99.5%" and found[6] == "95%" and found[7] == "ui.likely.chosen_short"


def test_the_likely_card_is_on_evaluate_and_its_choice_in_train_and_label_review():
    page = read_static("js", "pages", "evaluate.js")
    assert "objects ? null : createLikely(project, data.base)" in page and "showLikely(likely, card)" in page
    card = read_static("js", "components", "evaluate-likely.js")
    assert "/likely-level" in card and 'method: "PUT"' in card and 'method: "DELETE"' in card
    assert "/current" not in card  # the card never makes a version current
    assert "disabled: !reachable" in card and "drawShort" in card
    chart = read_static("js", "components", "likely-chart.js")
    assert 'class: "table-frame chart-table", hidden: true' in chart and 'role: "img"' in chart
    train = read_static("js", "components", "train-panel.js")
    assert "latestChoice(s.ctx.info().models)" in train and "s.likely.element" in train
    init = read_static("js", "components", "label", "label-init.js")
    assert "createLikelyNote(s.project.id, s.project.type, true)" in init
    assert "showChosenLevel(s);" in read_static("js", "components", "label", "label-review.js")
    css = read_static("css", "models.css")
    assert ".likely-actions .btn { min-block-size: 44px; }" in css
    for language in ("en", "pt"):
        words = texts(language)
        assert "{target}" in words["ui.likely.unreachable"] and "{model}" in words["ui.likely.use_help"]
        assert "{right}" in words["ui.likely.chosen_short"]
    assert texts("en")["ui.likely.use"] == "Use this level for the next round"
    assert "not reachable with the images kept to measure" in texts("en")["ui.likely.unreachable"]


def test_a_version_says_which_likely_level_it_used_and_why_it_kept_its_own():
    accuracy = "{value: 0.97, low: 0.92, high: 0.99}"
    used = (
        "{source: 'target', target: 0.95, from_model: 3, n: 40, coverage: 0.5, measured: 80,"
        f" accuracy: {accuracy}}}"
    )
    found = node_json(
        ("components", "likely-choice.js"),
        "usedText",
        f"[usedText(4, {used}, 'classification'), usedText(4, {used}, 'anomaly'),"
        " usedText(4, {source: 'own', target: 0.95, from_model: 3, reason: 'unreachable'}, 'classification'),"
        " usedText(4, {source: 'own', target: 0.95, from_model: 3, reason: 'not_enough_data'}, 'anomaly'),"
        " usedText(4, {source: 'own', target: null}, 'classification'), usedText(4, undefined, 'anomaly')]",
    )
    assert found == [
        "ui.likely.used_target",
        "ui.likely.used_target_anomaly",
        "ui.likely.used_unreachable",
        "ui.likely.used_short",
        "ui.likely.used_own",
        "",
    ]
    card = read_static("js", "components", "evaluate-likely.js")
    assert "drawUsed(s)" in card and "[drawUsed(s), ...drawShort(found, s.type)]" in card
    assert "likelyUsedNote(card)" in read_static("js", "components", "version-card.js")
    review = read_static("js", "components", "label", "label-review.js")
    assert "card.likely_level ?? null" in review
    for language in ("en", "pt"):
        words = texts(language)
        for key in ("used_target", "used_target_anomaly", "used_unreachable", "used_short"):
            assert "{target}" in words[f"ui.likely.{key}"] and "{from}" in words[f"ui.likely.{key}"]


def test_the_table_toggles_of_the_likely_card_and_the_learning_curve_are_44_px_on_a_phone():
    for name in ("likely-chart.js", "learning-curve.js"):
        assert "btn btn-secondary btn-sm chart-table-toggle" in read_static("js", "components", name)
    css = read_static("css", "models.css")
    assert ".chart-table-toggle { min-block-size: 44px; }" in css


def test_settings_lists_the_templates_with_a_confirmed_delete_that_keeps_the_projects_made_from_them():
    html = read_static("..", "templates", "index.html")
    assert 'id="templates-card"' in html and "data-templates-body" in html
    assert 'showTemplates(page.querySelector("#templates-card"))' in read_static("js", "main.js")
    listing = read_static("js", "components", "template-list.js")
    assert 'api("/api/templates"' in listing and 'method: "DELETE"' in listing
    assert "confirmDelete(template, reload)" in listing and 'kind: "danger"' in listing


def test_the_geometry_checks_show_a_strip_in_label_a_chip_in_data_and_thresholds_in_settings():
    strip = read_static("js", "components", "geometry-strip.js")
    assert 's.q("#label-work").after(g.element);' in strip  # under the editor
    assert "s.onGeometryFix?.(issue.object_id);" in strip and "/geometry-issues/${kind}" in strip
    assert 'actionLabel: t("ui.label.undo")' in strip  # Ignore this has Undo
    assert "PUT" not in strip and "/boxes" not in strip  # it never writes a label
    screen = read_static("js", "components", "boxes", "box-screen.js")
    assert "buildGeometryStrip(s);" in screen and "buildIssuesFilter(s);" in screen
    assert 'setTool(s, "select");' in screen and "s.editor.select(id);" in screen
    assert "readIssues(s, imageId);" in read_static("js", "components", "boxes", "box-marks.js")
    assert "state=all&geometry_issues=true" in read_static("js", "shell", "image-filter.js")
    assert '"ui.checks.filter"' in read_static("js", "components", "geometry-filter.js")
    flags = read_static("js", "components", "data", "data-flags.js")
    assert "isObjectType(s.project.type)" in flags and '"ui.checks.chip"' in flags
    assert '{ geometry_issues: "true" }' in read_static("js", "components", "image-flags.js")
    report = read_static("js", "components", "labeled-report.js")
    assert (
        'withQueryKey(window.location.hash, "issues", "1")' in report
        and "geometryFigure(labels.geometry)" in report
    )
    settings = read_static("js", "components", "check-settings.js")
    assert "/geometry-checks" in settings and "row.field.hint" in settings
    assert (
        "for: [BOX_TYPES]" in settings and "for: [SHAPE_TYPES]" in settings
    )  # each type shows its own fields
    assert "readCounts(s);" in read_static(
        "js", "components", "data", "data-import.js"
    )  # the chip counts an import
    assert 'mountCheckSettings(q("#project-checks"), project);' in read_static("js", "pages", "project.js")
    assert ".geo-strip {" in read_static("css", "checks.css")


def test_overview_shows_the_goal_card_with_a_goal_that_never_blocks_anything():
    # issue #1327
    html = read_static("..", "templates", "index.html")
    assert 'id="project-progress"' in html
    card = read_static("js", "components", "goal-card.js")
    assert "/goal" in card and 'method: "PUT"' in card
    assert 'sectionHref("label", null, null, { class: classId })' in card
    assert "drawGoalCard(progress" in read_static("js", "components", "project-summary.js")
    css = read_static("css", "projects.css")
    assert ".goal-note .btn-link { min-block-size: var(--hit-min); }" in css
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for key in re.findall(r't\("(ui\.goal\.[a-z_]+)"', card):
            assert key in words, (language, key)


def test_label_header_and_train_show_the_goal_as_a_quiet_line_and_the_pace_is_an_estimate():
    # issue #1327
    html = read_static("..", "templates", "index.html")
    assert 'id="label-goal"' in html
    status = read_static("js", "components", "goal-status.js")
    assert "pace.recent > 0" in status  # no pace sentence when nothing was labeled in the window (#1536)
    assert "/pace" in status and "class: `muted ${className}`" in status and "pace?.enough" in status
    assert "createGoalLine(s.project, { withPace: true" in read_static(
        "js", "components", "label", "label-init.js"
    )
    assert "createGoalLine(s.project, { withPace: true" in read_static(
        "js", "components", "boxes", "box-build.js"
    )
    train = read_static("js", "components", "train-panel.js")
    assert 'createGoalLine(project, { className: "train-goal" })' in train and "s.goal.element" in train
    assert "disabled" not in status  # the note never blocks a button
    for language in ("en", "pt"):
        words = json.loads(
            (STATIC_DIR.parent.parent / "i18n" / f"{language}.json").read_text(encoding="utf-8")
        )
        for key in ("ui.goal.pace", "ui.goal.met", "ui.goal.under.one", "ui.goal.under.other"):
            assert key in words, (language, key)
        for key in ("ui.goal.pace", "ui.goal.days_left.one", "ui.goal.days_left.other"):
            assert "estim" in words[key], (language, key)


# issue #1325, part 1: copy the boxes of the previous labeled image
COPY_KEYS = (
    "ui.boxes.copy.label",
    "ui.boxes.copy.hint.one",
    "ui.boxes.copy.hint.other",
    "ui.boxes.copy.none",
    "ui.boxes.copy.has_boxes",
    "ui.boxes.copy.failed",
    "ui.boxes.copy.note.one",
    "ui.boxes.copy.note.other",
    "ui.boxes.copy.keep",
    "ui.boxes.copy.kept",
    "ui.boxes.copy.info_term",
    "ui.boxes.copy.info.one",
    "ui.boxes.copy.info.other",
    "ui.boxes.copy.pending",
    "ui.boxes.keys.copy",
    "ui.boxes.copy.pick.label",
    "ui.boxes.copy.pick.hint",
    "ui.boxes.copy.pick.title",
    "ui.boxes.copy.pick.intro",
    "ui.boxes.copy.pick.class",
    "ui.boxes.copy.pick.all_classes",
    "ui.boxes.copy.pick.objects",
    "ui.boxes.copy.pick.count",
    "ui.boxes.copy.pick.go",
    "ui.boxes.copy.pick.none",
)


def node_run(module: tuple[str, ...], script: str) -> object:
    """Run a script that imports a module of the interface in Node.

    Args:
        module: the module to import as ``mod``.
        script: the body of an async function whose returned value is printed as JSON.

    Returns:
        The value the script returned.
    """
    code = (
        "globalThis.window = globalThis;\n"
        f'const mod = await import("{STATIC_DIR.joinpath("js", *module).as_uri()}");\n'
        f"const result = await (async () => {{ {script} }})();\n"
        "console.log(JSON.stringify(result));\nprocess.exit(0);"
    )
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    return json.loads(done.stdout)


@needs_node
def test_the_copy_comes_from_the_nearest_earlier_image_that_has_boxes_and_is_not_kept_to_measure():
    script = """
    const kept = { id: "b", boxes: 3, reference: { seen: false } };
    const items = [{ id: "a", boxes: 2 }, kept, { id: "c", boxes: 0 }];
    const at = (index) => ({ queue: { index: () => index, itemAt: (i) => items[i] ?? null } });
    const held = (reference) => mod.isHeldImage({ reference });
    return [mod.previousSource(at(3))?.id, mod.previousSource(at(1))?.id, mod.previousSource(at(0)) ?? null,
      held({ seen: false }), held({ seen: true }), held(undefined)];
    """
    assert node_run(("components", "boxes", "box-copy.js"), script) == ["a", "a", None, True, False, False]


@needs_node
def test_the_control_is_hidden_on_an_image_kept_to_measure_and_off_with_its_reason_otherwise():
    script = """
    const make = ({ shaped = false, image, earlier = [], state = { boxes: [] } }) => ({
      shaped,
      say: (key) => key,
      queue: { current: () => image, index: () => earlier.length, itemAt: (i) => earlier[i] ?? null },
      session: { state: () => state },
    });
    const one = { id: "i", name: "i.jpg" };
    const view = (s) => { const v = mod.copyView(s); return [v.hidden, v.reason]; };
    return [
      view(make({ image: { ...one, reference: { seen: false } }, earlier: [{ boxes: 2 }] })),
      view(make({ shaped: true, image: one, earlier: [{ boxes: 2 }] })),
      view(make({ image: null })),
      view(make({ image: one })),
      view(make({ image: one, earlier: [{ boxes: 0 }] })),
      view(make({ image: one, earlier: [{ boxes: 2 }], state: { boxes: [{ id: "o1" }] } })),
      view(make({ image: one, earlier: [{ boxes: 2 }] })),
    ];
    """
    assert node_run(("components", "boxes", "box-copy.js"), script) == [
        [True, None],  # kept to measure: never offered
        [False, None],  # polygons and masks are copied too
        [True, None],  # no image
        [False, "ui.boxes.copy.none"],
        [False, "ui.boxes.copy.none"],
        [False, "ui.boxes.copy.has_boxes"],
        [False, None],
    ]


@needs_node
def test_a_staged_copy_is_never_written_and_one_undo_takes_all_of_it_back():
    script = """
    const none = () => undefined;
    const session = mod.createBoxSession({
      projectId: "p", type: "detection", onSave: none, onSaved: none, onConflict: none, delay: 1e9,
    });
    const box = { id: "o1", kind: "box", class: "c1", bbox: [0.1, 0.1, 0.2, 0.2] };
    session.adopt("i1", { rev: 1, complete: false, absent: [], objects: [box] });
    const base = session.state("i1");
    const made = (id, at) => ({ id, class_id: "c1", bbox: [at, at, 0.2, 0.2], source: "human" });
    const copy = { ...base, boxes: [...base.boxes, made("o2", 0.3), made("o3", 0.5)] };
    const out = {};
    out.staged = session.stage("i1", copy);
    out.again = session.stage("i1", copy);
    out.isStaged = session.isStaged("i1");
    out.pending = session.pending();  // no timer, no write
    out.onScreen = session.state("i1").boxes.length;
    out.canUndo = session.canUndo("i1");
    out.discarded = session.discard("i1").boxes.length;  // one step takes the two boxes
    out.after = [session.isStaged("i1"), session.canUndo("i1"), session.pending(), session.discard("i1")];
    session.stage("i1", copy);
    const moved = copy.boxes.map((item) => (item.id === "o2" ? made("o2", 0.31) : item));
    session.change("i1", { ...copy, boxes: moved });
    out.edited = [session.isStaged("i1"), session.pending()];  // an edit lets the whole copy be saved
    session.stage("i1", copy);
    return out;
    """
    shown = node_run(("components", "box-session.js"), script)
    assert shown == {
        "staged": True,
        "again": False,
        "isStaged": True,
        "pending": False,
        "onScreen": 3,
        "canUndo": True,
        "discarded": 1,
        "after": [False, False, False, None],
        "edited": [False, True],
    }


def test_the_write_of_the_session_skips_an_image_whose_copy_waits():
    session = read_static("js", "components", "box-session.js")
    assert "if (item.held) {\n    return;" in session.replace("\r\n", "\n")
    assert "item.held = false;" in session
    assert "stage: (imageId, next) => stage(s, imageId, next)" in session


def test_every_edit_mark_and_undo_goes_through_the_copy_and_leaving_drops_it():
    marks = read_static("js", "components", "boxes", "box-marks.js")
    assert marks.count("keepCopy(s);") == 2  # editing a box and a mark on the image both keep the copy
    assert "if (back && undoCopy(s)) {" in marks
    nav = read_static("js", "components", "boxes", "box-nav.js")
    assert "dropPendingCopies(s, image ? image.id : null);" in nav


def test_the_copy_is_the_persons_never_a_models_and_its_shortcut_is_listed():
    copy = read_static("js", "components", "boxes", "box-copy.js")
    assert 'source: "human"' in copy
    assert "{ ...box," not in copy  # the original's source is never carried over
    catalog = read_static("js", "shell", "key-catalog.js")
    assert (
        'codes: ["KeyD"], shift: true, label: "Shift + D"' in catalog
        and 'keysOf("label.copy_previous")' in copy
    )
    keys = read_static("js", "components", "boxes", "box-shortcuts.js")
    assert "      copyKey(s),\n" in keys.replace("\r\n", "\n")  # boxes and shapes both list it
    assert "s.shaped ? [] : [copyKey(s)]" not in keys
    assert keys.index("copyKey(s)") < keys.index("flagKey(s),")
    assert '"KeyD"' not in keys  # a plain D belongs to no screen of boxes
    info = read_static("js", "components", "label-info.js")
    assert 'row(s, "ui.boxes.copy.info_term", facts.copied);' in info
    strip = read_static("js", "components", "boxes", "box-strip.js")
    assert "copied: copiedText(s, image)," in strip and "paintCopy(s);" in strip


def test_the_bar_button_has_a_touch_target_and_sits_with_undo_and_redo_on_a_phone():
    responsive = read_static("css", "label-responsive.css")
    assert ".label-toolbar > #label-copy" in read_static("css", "label.css")
    assert ".label-note .btn { min-block-size: var(--hit-min); }" in responsive
    build = read_static("js", "components", "boxes", "box-build.js")
    assert "s.redo.after(buildCopyButton(s), buildCopyPick(s));" in build


def test_the_copy_texts_exist_in_both_languages_with_the_same_placeholders_and_are_all_used():
    pt, en = texts("pt"), texts("en")
    sources = "\n".join(path.read_text(encoding="utf-8") for path in (STATIC_DIR / "js").rglob("*.js"))
    for key in COPY_KEYS:
        assert key in pt and key in en
        assert set(re.findall(r"\{(\w+)\}", pt[key])) == set(re.findall(r"\{(\w+)\}", en[key])), key
        base = key.removesuffix(".one").removesuffix(".other")
        assert f'"{base}"' in sources, key  # a text that no page uses is dead
        assert "exclu" not in pt[key].lower()


def test_settings_cards_wrap_long_text_instead_of_scrolling_sideways():
    css = read_static("css", "app.css")
    assert ".cards > .card { min-inline-size: 0; }" in css
    assert ".storage-row { grid-template-columns: minmax(0, 1fr); }" in css, (
        "1fr alone lets a long name widen the phone"
    )
    wrapped = re.search(r"([^{}]*\.storage-path[^{}]*)\{[^}]*overflow-wrap: anywhere", css)
    assert wrapped and ".cards code" in wrapped.group(1) and ".storage-row details p" in wrapped.group(1)
    assert re.search(r"\.env-facts dd \{[^}]*overflow-wrap: anywhere", css)


# issue #1325, part 2: polygons and masks, and copying only some of the objects
SHAPE_COPY_KEYS = (
    "ui.shapes.copy.hint.one",
    "ui.shapes.copy.hint.other",
    "ui.shapes.copy.none",
    "ui.shapes.copy.has_boxes",
    "ui.shapes.copy.failed",
    "ui.shapes.copy.note.one",
    "ui.shapes.copy.note.other",
    "ui.shapes.copy.info.one",
    "ui.shapes.copy.info.other",
    "ui.shapes.keys.copy",
    "ui.shapes.copy.pick.hint",
    "ui.shapes.copy.pick.intro",
    "ui.shapes.copy.pick.kind.polygon",
    "ui.shapes.copy.pick.kind.mask",
)


@needs_node
def test_a_copied_polygon_and_box_are_fresh_objects_of_the_person_and_a_mask_is_read_from_its_png():
    script = """
    const urls = [];
    const s = {
      base: "/api/p/seg",
      editor: {
        readMask: async (url) => {
          urls.push(url);
          return url.includes("bad") ? null : { bits: { key: 1 }, bbox: [0, 0, 1, 1], area: 0.5 };
        },
      },
    };
    const points = [[0.1, 0.1], [0.4, 0.1], [0.2, 0.5]];
    const holes = [[[0.15, 0.15], [0.2, 0.15], [0.17, 0.2]]];
    const bbox = [0.1, 0.1, 0.3, 0.4];
    const polygon = { id: "p1", kind: "polygon", class_id: "c1", points, holes, bbox, source: "model" };
    const box = { id: "b1", class_id: "c2", bbox: [0.1, 0.2, 0.3, 0.4], source: "accepted" };
    const mask = { id: "m1", kind: "mask", class_id: "c1", bbox: [0, 0, 1, 1], source: "model", png: "x" };
    const bad = { id: "bad", kind: "mask", class_id: "c1", bbox: [0, 0, 1, 1], source: "human" };
    const out = await mod.copiedItems(s, { id: "img 1" }, [polygon, box, mask, bad]);
    out[0].points[0][0] = 9;
    out[0].holes[0][0][0] = 9;
    return { out, urls, sourceKept: [polygon.points[0][0], polygon.holes[0][0][0]] };
    """
    shown = node_run(("components", "boxes", "box-copy-items.js"), script)
    polygon, box, mask = shown["out"]
    assert shown["out"][0]["points"][0][0] == 9 and shown["sourceKept"] == [
        0.1,
        0.15,
    ]  # the rings are not shared
    assert all(item["source"] == "human" and "id" not in item for item in (polygon, box, mask))
    assert (polygon["kind"], polygon["class_id"], polygon["bbox"]) == ("polygon", "c1", [0.1, 0.1, 0.3, 0.4])
    assert "kind" not in box and box["class_id"] == "c2"
    assert mask["kind"] == "mask" and mask["bits"] == {"key": 1} and "png" not in mask
    assert len(shown["out"]) == 3  # the mask that cannot be read is left out
    assert shown["urls"] == [
        "/api/p/seg/labels/img%201/masks/m1.png",
        "/api/p/seg/labels/img%201/masks/bad.png",
    ]


@needs_node
def test_the_editor_reads_a_stored_mask_onto_the_grid_of_the_image_on_screen():
    script = """
    const grid = { width: 100, height: 50 };
    const bits = { x: 10, y: 5, w: 20, h: 10, count: 100, grid };
    const api = mod.masksApi({ layer: { decode: async (url) => (url === "ok" ? bits : null) } });
    const found = await api.readMask("ok");
    return [found.bits === bits, found.bbox, found.area, await api.readMask("gone")];
    """
    assert node_run(("components", "shapes", "mask-api.js"), script) == [
        True,
        [0.1, 0.1, 0.2, 0.2],
        0.02,
        None,
    ]


def test_the_copy_works_on_polygons_and_masks_and_filters_by_the_ids_the_person_ticked():
    copy = read_static("js", "components", "boxes", "box-copy.js")
    assert "s.shaped ||" not in copy  # the segmentation types are offered the copy too
    assert "(ids === null || ids.has(item.id))" in copy
    assert "export async function copyPrevious(s, ids = null)" in copy
    editor = read_static("js", "components", "shapes", "polygon-editor.js")
    assert 'import { masksApi } from "./mask-api.js";' in editor
    assert "async readMask(url)" in read_static("js", "components", "shapes", "mask-api.js")


def test_copy_some_lists_the_objects_with_one_class_filter_and_never_copies_nothing():
    pick = read_static("js", "components", "boxes", "box-copy-pick.js")
    assert 'id: "label-copy-pick"' in pick and "copyPrevious(s, ids);" in pick
    assert "row.item.class_id === select.value" in pick  # one class ticks that class alone
    assert (
        "return false;" in pick and "if (ids.size === 0) {" in pick
    )  # the dialog stays open until something is ticked
    assert "view.reason === null" in pick  # offered only while the copy itself works
    assert "paintCopyPick(s);" in read_static("js", "components", "boxes", "box-strip.js")
    assert ".label-toolbar > #label-copy-pick" in read_static("css", "label.css")
    assert ".copy-pick-list .check { min-block-size: var(--hit-min); }" in read_static("css", "label.css")


def test_the_shape_copy_texts_mirror_the_box_ones_in_both_languages():
    pt, en = texts("pt"), texts("en")
    sources = "\n".join(path.read_text(encoding="utf-8") for path in (STATIC_DIR / "js").rglob("*.js"))
    for key in SHAPE_COPY_KEYS:
        assert key in pt and key in en, key
        assert set(re.findall(r"\{(\w+)\}", pt[key])) == set(re.findall(r"\{(\w+)\}", en[key])), key
        assert "exclu" not in pt[key].lower()
        base = key.removesuffix(".one").removesuffix(".other")
        if ".pick.kind." in base:
            assert "ui.shapes.copy.pick.kind.${item.kind}" in sources, key
        else:
            twin = base.replace(
                "ui.shapes.", "ui.boxes."
            )  # read through `s.say`, which asks for the shape text first
            assert f'"{twin}"' in sources, key


def test_every_dialog_button_is_44_px_high_on_phones():
    # issue #1492: the shared dialog style kept the 40 px desktop size on phones
    app = (STATIC_DIR / "css" / "app.css").read_text(encoding="utf-8")
    phone = app.split("@media (max-width: 767px) {", 1)[1].split("\n}", 1)[0]
    assert ".dialog .btn:not(.btn-link) { min-block-size: var(--hit-min); }" in phone


@needs_node
def test_commands_with_an_id_reach_the_palette_and_keyless_ones_stay_out_of_the_shortcuts():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
globalThis.HTMLElement = class {{}};
globalThis.document = {{ addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => null }};
const {{ initHotkeys, registerHotkey, registerScopedHotkeys, listHotkeys, listCommands }} = await import("{url}");
const seen = [];
registerHotkey({{ id: "palette.open", codes: ["KeyK"], mod: true, label: "Ctrl / K", description: () => "Palette", handler: () => seen.push("palette") }});
registerHotkey({{ id: "go.projects", label: "", description: () => "Go to Projects", handler: () => seen.push("projects") }});
registerHotkey({{ codes: ["KeyX"], label: "x", description: () => "plain", handler: () => seen.push("x") }});
registerScopedHotkeys([{{ id: "label.copy_previous", codes: ["KeyD"], shift: true, label: "Shift + D", description: () => "Copy", handler: () => seen.push("copy") }}], new AbortController().signal);
initHotkeys();
const press = (code, extra = {{}}) => listener({{ code, key: "", target: null, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{}}, ...extra }});
press("KeyK");                      // K alone is not the palette
press("KeyK", {{ ctrlKey: true }});   // Ctrl + K is
press("KeyK", {{ metaKey: true }});   // so is Command + K
const commands = listCommands();
commands.find((item) => item.id === "go.projects").run();
console.log(JSON.stringify({{ seen, ids: commands.map((item) => item.id), keys: commands.map((item) => item.keys), shortcuts: listHotkeys().map((item) => item.label) }}));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    result = json.loads(done.stdout)
    assert result["seen"] == ["palette", "palette", "projects"]
    assert result["ids"] == ["label.copy_previous", "palette.open", "go.projects"]
    assert result["keys"] == ["Shift + D", "Ctrl / K", ""]
    assert result["shortcuts"] == ["Shift + D", "Ctrl / K", "x"]


@needs_node
def test_the_palette_key_never_fires_in_a_text_field_or_with_a_dialog_open():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
globalThis.HTMLElement = class {{}};
class Field extends HTMLElement {{ closest() {{ return this; }} }}
let dialogOpen = false;
globalThis.document = {{ addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => (dialogOpen ? {{}} : null) }};
const {{ initHotkeys, registerHotkey }} = await import("{url}");
const seen = [];
registerHotkey({{ id: "palette.open", codes: ["KeyK"], mod: true, label: "Ctrl / K", description: () => "Palette", handler: () => seen.push("palette") }});
initHotkeys();
const press = (target) => listener({{ code: "KeyK", key: "k", target, shiftKey: false, ctrlKey: true, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{}} }});
press(new Field());      // in a text field: nothing
dialogOpen = true; press(null); dialogOpen = false;   // a dialog is open: nothing
press(null);             // on the page: the palette
console.log(JSON.stringify(seen));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    assert json.loads(done.stdout) == ["palette"]


def test_the_label_copy_commands_have_a_key_and_an_id_and_the_palette_has_a_button():
    copy = (STATIC_DIR / "js" / "components" / "boxes" / "box-copy.js").read_text(encoding="utf-8")
    pick = (STATIC_DIR / "js" / "components" / "boxes" / "box-copy-pick.js").read_text(encoding="utf-8")
    assert 'keysOf("label.copy_previous")' in copy and 'keysOf("label.copy_some")' in pick
    shortcuts = (STATIC_DIR / "js" / "components" / "boxes" / "box-shortcuts.js").read_text(encoding="utf-8")
    assert "copyPickKey(s)" in shortcuts
    base = (STATIC_DIR.parent / "templates" / "base.html").read_text(encoding="utf-8")
    assert 'id="palette-button"' in base and "ui.palette.title" in base


@needs_node
def test_a_key_is_remapped_by_physical_key_with_conflicts_refused_and_reset_restoring_it():
    url = STATIC_DIR.joinpath("js", "shell", "hotkeys.js").as_uri()
    script = f"""
let listener = null;
const saved = new Map();
globalThis.window = {{ localStorage: {{ getItem: (key) => saved.get(key) ?? null, setItem: (key, value) => saved.set(key, value) }} }};
globalThis.HTMLElement = class {{}};
globalThis.document = {{ addEventListener: (name, fn) => {{ listener = fn; }}, querySelector: () => null }};
const hot = await import("{url}");
const seen = [];
hot.registerHotkey({{ id: "go.data", after: "KeyG", codes: ["KeyD"], label: "g d", description: () => "Data", handler: () => seen.push("data") }});
hot.registerHotkey({{ id: "go.models", after: "KeyG", codes: ["KeyM"], label: "g m", description: () => "Models", handler: () => seen.push("models") }});
hot.registerScopedHotkeys([{{ id: "label.copy", codes: ["KeyD"], shift: true, label: "Shift + D", description: () => "Copy", handler: () => seen.push("copy") }}], new AbortController().signal);
hot.initHotkeys();
const press = (code, extra = {{}}) => listener({{ code, key: "", target: null, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, defaultPrevented: false, preventDefault() {{}}, ...extra }});
const out = {{}};
out.conflict = hot.setKey("go.data", "KeyM");            // g m is Models: refused
out.reserved = hot.setKey("go.data", "Escape");          // reserved: nothing changes
out.free = hot.setKey("go.data", "KeyJ");                // free: g j now goes to Data, at once
press("KeyG"); press("KeyJ"); press("KeyG"); press("KeyD");   // the old key does nothing now
out.shiftFree = hot.findConflict("label.copy", "KeyD");  // Shift + D and plain "g d" never clash
hot.setKey("label.copy", "Quote");
press("Quote", {{ shiftKey: true }});
out.labels = hot.listHotkeys().map((item) => item.label);
out.stored = saved.get("cl.keymap");
hot.resetKeys("go.data");
press("KeyG"); press("KeyD");
out.afterReset = [...seen];
hot.resetKeys();
out.all = hot.listRemappable().map((item) => [item.id, item.keys, item.changed]);
console.log(JSON.stringify(out));
"""  # noqa: E501 (JavaScript lines)
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True, timeout=60
    )
    out = json.loads(done.stdout)
    assert out["conflict"] == {"id": "go.models", "title": "Models", "page": False}
    assert out["reserved"] is None and out["free"] is None
    # a letter is refused, whatever Shift says, as the class search takes it
    assert out["shiftFree"]["id"] == "label.type"
    assert out["labels"] == ["Shift + '", "g j", "g m"]
    assert json.loads(out["stored"]) == {"go.data": "KeyJ", "label.copy": "Quote"}
    assert out["afterReset"] == ["data", "copy", "data"]
    assert out["all"] == [
        ["go.data", "g d", False],
        ["go.models", "g m", False],
        ["label.copy", "Shift + D", False],
    ]


CATALOG_FILE = STATIC_DIR / "js" / "shell" / "key-catalog.js"


def run_node(script: str):
    done = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    return json.loads(done.stdout)


@needs_node
def test_a_remap_to_a_key_of_the_label_page_is_refused_with_the_name_of_that_command():
    script = f"""
globalThis.HTMLElement = class {{}};
globalThis.document = {{ addEventListener() {{}}, querySelector: () => null }};
const {{ declareHotkeys, findConflict }} = await import("{(STATIC_DIR / "js" / "shell" / "hotkeys.js").as_uri()}");
const mine = (id, extra = {{}}) => ({{ id, codes: ["KeyQ"], label: "Q", description: () => id, ...extra }});
declareHotkeys([mine("go.seq", {{ after: "KeyG" }}), mine("go.a"), mine("go.shift", {{ shift: true }}), mine("go.mod", {{ mod: true }})]);
const named = (id, code) => findConflict(id, code)?.ids ?? null;
console.log(JSON.stringify({{
  sam: named("go.a", "KeyS"), digit: named("go.a", "Digit4"), pad: named("go.a", "Numpad4"), shift_digit: named("go.shift", "Digit1"),
  plain_digit_for_shift: named("go.shift", "Digit9"), undo: named("go.mod", "KeyZ"), letter: named("go.a", "KeyJ"), shift_letter: named("go.shift", "KeyJ"), mod_letter: named("go.mod", "KeyJ"), free: named("go.a", "Quote"), sequence: findConflict("go.seq", "KeyJ"), page: findConflict("go.a", "KeyS").page,
  shift_s_free: named("go.shift", "KeyS"),
}}));
"""  # noqa: E501 (JavaScript lines)
    assert run_node(script) == {
        "sam": ["label.type", "box.sam"],
        "digit": ["label.pick", "box.class"],
        "pad": ["label.pick", "box.class"],
        "shift_digit": ["label.recent", "box.flag_occluded"],
        "plain_digit_for_shift": ["label.recent"],
        "undo": ["label.undo", "box.undo_stroke"],
        "letter": ["label.type"],
        "shift_letter": ["label.type"],
        "mod_letter": None,
        "free": None,
        "sequence": None,
        "page": True,
        "shift_s_free": ["label.type"],
    }


def test_the_handlers_take_their_keys_from_the_catalog_and_every_key_is_used_and_named():
    catalog = CATALOG_FILE.read_text(encoding="utf-8")
    ids = re.findall(r'fixed\("([\w.]+)"', catalog)
    texts = re.findall(r'fixed\("[\w.]+", "[^"]*", "([\w.]+)"', catalog)
    assert len(ids) == len(set(ids)) and len(ids) == len(texts)
    sources = "".join(
        path.read_text(encoding="utf-8") for path in (STATIC_DIR / "js").rglob("*.js") if path != CATALOG_FILE
    )
    for name in ids:
        used = f'"{name}"' in sources or (name.startswith("box.flag_") and "`box.flag_${name}`" in sources)
        assert used, f"{name} is not used by any handler"
    for name in set(re.findall(r'(?:pageKey|keyMatch|keyIs)\("([\w.]+)"', sources)):
        assert name in ids, f"{name} is not in the catalog"
    for lang in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        assert all(key in words for key in texts), lang
    # no handler of the Label screens writes a key of the catalog again
    for name in ("boxes/box-shortcuts.js", "label/label-wire.js"):
        body = (STATIC_DIR / "js" / "components" / name).read_text(encoding="utf-8")
        assert not re.search(r'event\.code === "Key', body), name


@needs_node
def test_tab_leaves_the_image_after_the_last_box_and_before_the_first_one():
    # issue #1511: Tab went round the boxes for ever, so the controls after the image could not be reached
    expression = (
        "[[1, 1], [1, -1], [2, 1], [2, -1], [null, 1], [null, -1]]"
        ".map(([at, step]) => EDITOR_API.atEdge({boxes: [{id: 1}, {id: 2}], selectedId: at}, step))"
    )
    module = ("components", "boxes", "box-editor-api.js")
    assert node_json(module, "EDITOR_API", expression) == [False, True, True, False, False, False]
    keys = read_static("js", "components", "boxes", "box-shortcuts.js")
    assert 'event.code === "Tab" && canWalk(s, event)' in keys


def test_every_progress_bar_of_overview_label_and_search_has_an_accessible_name():
    # issue #1512: the bars had only a value text, so a screen reader said "24 of 24" with no subject
    base = ("js", "components")
    assert '"aria-label": name === null' in read_static(*base, "task-list.js")
    assert '"aria-label": `${t("ui.goal.title")}: ${name}`' in read_static(*base, "goal-card.js")
    assert 'bar.setAttribute("aria-label", t("ui.label.progress.title"))' in read_static(
        *base, "label-progress.js"
    )
    assert '"aria-labelledby": ts.text.id' in read_static(*base, "text-search.js")
    assert texts("pt")["ui.progress.named"] == "Progresso do rótulo: {name}"
    assert '"aria-labelledby": "import-title"' in read_static(*base, "import-card.js")


def test_on_touch_the_info_button_the_crumbs_and_the_link_buttons_are_at_least_24_px():
    # issue #1513: WCAG 2.5.8 (24 px) for a 16 px info button, 19 px crumbs and 18 px link buttons
    css = ("css",)
    assert "@media (pointer: coarse), (max-width: 767px) { .btn-link { min-block-size: 24px;" in read_static(
        *css, "app.css"
    )
    assert ".auto-info { inline-size: 24px; block-size: 24px; }" in read_static(*css, "label-learn.css")
    assert ".crumb a { display: inline-flex; align-items: center; min-block-size: 24px; }" in read_static(
        *css, "shell.css"
    )


def test_pt_learn_again_text_uses_the_feminine_article_for_a_version():
    # issue #1516: "cria o m{next}" while every other text says "a m{model}"
    assert "cria a m{next} e substitui" in texts("pt")["ui.learn.again.replaces"]


def test_the_status_line_by_train_follows_the_step_of_a_run_by_example():
    """Issue #1521: a run by example has no epoch, so its line names the step instead of "Preparing"."""
    panel = read_static("js", "components", "train-panel.js")
    assert 'typeof found.step === "string"' in panel and "stepStatus(found)" in panel
    assert "export function stepStatus" in read_static("js", "components", "run-detail.js")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{step}" in texts["ui.models.run.working_step"]


def test_the_advice_of_the_picker_names_the_verdict_once_and_in_lower_case():
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert (
            "{verdict}" not in texts["ui.models.advice.rule"] and "{verdict}" in texts["ui.models.advice.now"]
        )
        for key in ("ui.models.advice.rule", "ui.models.advice.met"):
            assert "No clear difference" not in texts[key] and "Sem diferença clara" not in texts[key]


def test_the_empty_data_hint_names_the_import_button_of_the_type():
    menus = read_static("js", "components", "data", "data-menus.js")
    assert "labeledHint(s)" in menus
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.boximport.entry"] in texts["ui.data.empty.labeled_boxes"]
        assert texts["ui.shapeimport.entry"] in texts["ui.data.empty.labeled_shapes"]


def test_the_favicon_path_serves_the_icon_of_the_page(client):
    # a browser asks /favicon.ico by itself; it gets the same icon the page declares, not a 404
    response = client.get("/favicon.ico")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/svg+xml")
    assert response.content == client.get("/static/favicon.svg").content


def test_the_data_header_says_how_many_images_are_kept_to_measure():
    # the progress leaves the reference images out, so the header names them to make the numbers add up
    paint = read_static("js", "components", "data", "data-paint.js")
    assert "ui.data.count.references" in paint and "ui.labeled.report.reference_hint" in paint
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{number}" in texts["ui.data.count.references"]


def test_a_run_names_its_network_by_its_label_and_a_manual_run_says_who_started_it():
    runs = read_static("js", "components", "run-list.js")
    assert "backboneText(card.extractor, family)" in runs
    assert "card.extractor.component, card.extractor.variant" not in runs
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert texts["ui.models.runs.origin.train"] != "Manual"


def test_data_opens_on_the_images_after_an_import():
    # the tab of the last visit (Tasks or Curation) would hide the images an import just added
    opened = read_static("js", "components", "data", "data-open.js")
    finished = read_static("js", "components", "data", "data-import.js")
    assert "landOnImages(s, last)" in opened and "LANDED_KEY" in opened
    assert 'showTab(s, "images")' in finished and "LANDED_KEY" in finished


@needs_node
def test_an_unreachable_target_says_why_next_to_the_message():
    # issue #1541: a perfect 20/20 said only "95% right is not reachable"; the interval was in a footnote
    curve = (
        "[{n: 20, right: 20, accuracy: {value: 1, low: 0.839, high: 1}},"
        " {n: 25, right: 24, accuracy: {value: 0.96, low: 0.8, high: 0.99}}, {n: 4, right: 4}]"
    )
    found = node_json(
        ("components", "evaluate-likely.js"),
        "surestRow, targetText",
        f"[surestRow({curve}).n, surestRow([{{n: 3}}]),"
        f" targetText({{n: 20, curve: {curve}, target: {{target: 0.95, reachable: false, level: null}}}})]",
    )
    assert found == [20, None, "ui.likely.unreachable_why"]


@needs_node
def test_a_second_press_while_an_action_runs_is_ignored():
    expression = (
        "await (async () => { let n = 0; const key = {};"
        " const slow = () => new Promise((done) => setTimeout(() => done(++n), 20));"
        " const [a, b] = await Promise.all([guarded(key, slow), guarded(key, slow)]);"
        " const c = await guarded(key, slow); return [a, b === SKIPPED, c, n, busy(key)]; })()"
    )
    found = node_json(("shell", "in-flight.js"), "busy, guarded, SKIPPED", expression)
    assert found == [1, True, 2, 2, False]


def test_dialogs_and_mark_complete_share_the_in_flight_guard():
    # the form check of a dialog turns its button on again, so the button alone cannot stop a double click
    dialog = read_static("js", "shell", "dialog.js")
    assert "await guarded(item, () => item.onClick?.())" in dialog
    assert "outcome !== false && outcome !== SKIPPED" in dialog
    marks = read_component("box-marks.js")
    assert "busy(COMPLETE_KEY)" in marks
    moving = marks[marks.index("if (s.autoAdvance) {") :]
    assert moving.index("hold(COMPLETE_KEY);") < moving.index("s.queue.move(1);")


@needs_node
def test_undo_while_a_polygon_is_drawn_removes_its_last_vertex():
    # the global undo took back the last saved polygon and dropped the vertices being placed
    expression = (
        "(() => { const done = [];"
        " const s = { shaped: true, queue: { current: () => { done.push('saved'); } },"
        " editor: { drawing: () => true, removeLastPoint: () => done.push('vertex') } };"
        " travel(s, true); travel(s, false); return done; })()"
    )
    found = node_json(("components", "boxes", "box-marks.js"), "travel", expression)
    assert found == ["vertex"]


def test_changing_image_keeps_a_polygon_being_drawn():
    queue = read_component("label-queue.js")
    assert queue.count("s.canLeave()") == 4
    nav = read_static("js", "components", "boxes", "box-nav.js")
    assert 'showToast(t("ui.shapes.draft_open")' in nav
    assert "canLeave: () => canLeave(s)" in read_static("js", "components", "boxes", "box-build.js")


def test_the_eraser_on_a_selected_polygon_offers_to_convert_it():
    # the eraser did nothing and said nothing on a selected polygon
    stroke = read_static("js", "components", "shapes", "brush-stroke.js")
    assert 'if (chosen?.kind === "polygon") {\n      s.host.offerConvert();' in stroke
    edit = read_static("js", "components", "shapes", "polygon-edit.js")
    assert 'actionLabel: t("ui.shapes.convert"), onAction: () => convertToMask(s)' in edit
    assert '"ui.brush.hud.eraser_polygon"' in read_static("js", "components", "shapes", "brush-api.js")


def test_the_zoom_follows_the_language_of_the_interface():
    # the zoom used the language of the browser: 2,5× in the English interface of a Portuguese browser
    assert node_json(("shell", "format.js"), "formatZoom", "formatZoom(2.5)") == "2.5×"
    for path in (("boxes", "box-paint.js"), ("label", "label-paint.js")):
        painted = read_static("js", "components", *path)
        assert "formatZoom(zoom)" in painted and "Intl.NumberFormat(undefined" not in painted
    assert 'name === "gamma" ? formatDecimal(value, 2)' in read_static("js", "components", "image-tune.js")


def test_the_anomaly_map_is_not_asked_for_before_the_first_version():
    # every image logged a 404 no_anomaly_map in the console of a project with no version
    where = read_component("anomaly-map.js")
    assert "if (imageId === null || !hasVersion()) {" in where
    assert where.index("!hasVersion()") < where.index("await api(`${base}/maps/${imageId}`")
    assert "hasVersion: () => s.loadedModel !== null," in read_static(
        "js", "components", "label", "label-init.js"
    )
