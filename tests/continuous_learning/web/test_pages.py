import json
import posixpath
import re
from pathlib import Path

import pytest
from tests.continuous_learning.web.page_helpers import (
    COPY_KEYS,
    GEOMETRY,
    SHAPE_COPY_KEYS,
    needs_node,
    node_json,
    read_static,
    scripts,
)

from continuous_learning.core.errors import texts
from continuous_learning.projects.image_records import EXTENSIONS
from continuous_learning.web import pages
from continuous_learning.web.pages import PROJECT_SECTIONS, STATIC_DIR


def test_the_shell_is_served_at_the_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    assert (
        '<main id="main"' in page and 'class="skip-link"' in page and 'aria-label="Main navigation"' in page
    )
    # the application items (Projects, Activity, Settings) and the six sections of a project
    assert 'href="#/projects"' in page and 'href="#/settings"' in page
    assert set(re.findall(r'data-nav="([\w-]+)"', page)) == {
        "projects",
        "activity",
        "app-settings",
        *PROJECT_SECTIONS,
    }


def test_the_page_is_written_in_the_language_of_the_request(client):
    assert 'lang="en"' in client.get("/").text
    page = client.get("/", headers={"Accept-Language": "pt-BR,pt;q=0.9"})
    assert 'lang="pt"' in page.text
    assert "Ir para o conteúdo" in page.text and "Navegação principal" in page.text


def test_the_language_the_user_chose_wins_over_the_header_for_the_first_paint(client):
    client.cookies.set("cl_lang", "en")
    page = client.get("/", headers={"Accept-Language": "pt-BR"})
    assert 'lang="en"' in page.text
    client.cookies.set("cl_lang", "fr")
    page = client.get("/", headers={"Accept-Language": "pt-BR"})
    assert 'lang="pt"' in page.text  # a value that is not a language is ignored


def test_every_module_imported_by_the_scripts_is_served(client):
    imported: dict[str, tuple[str, str]] = {}  # each path once, with the first script that imports it
    for script in sorted((STATIC_DIR / "js").rglob("*.js")):
        folder = script.parent.relative_to(STATIC_DIR).as_posix()
        for target in re.findall(r'from "(\.{1,2}/[^"]+)"', script.read_text(encoding="utf-8")):
            path = posixpath.normpath(posixpath.join("/static", folder, target))
            imported.setdefault(path, (script.name, target))
    for path, (name, target) in imported.items():
        assert client.get(path).status_code == 200, (name, target)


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


def test_the_texts_are_kept_by_the_browser_and_asked_again_with_their_tag(client):
    first = client.get("/api/i18n/en")
    tag = first.headers["etag"]
    assert first.headers["cache-control"] == "no-cache" and tag.startswith('"')
    again = client.get("/api/i18n/en", headers={"If-None-Match": tag})
    assert again.status_code == 304 and again.content == b"" and again.headers["etag"] == tag
    assert client.get("/api/i18n/en", headers={"If-None-Match": '"old"'}).status_code == 200
    assert client.get("/api/i18n/pt").headers["etag"] != tag  # one tag for each language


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
        'href="#/activity" data-nav="activity"',  # the Activity page, in the sidebar and the bottom bar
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


def test_the_views_of_the_routes_exist_and_the_pickers_of_the_old_pages_are_gone(client):
    page = client.get("/").text
    for view in (
        "view-projects",
        "view-project",
        "view-data",
        "view-label",
        "view-notfound",
        "view-settings",
        "view-activity",
    ):
        assert f'<template id="{view}">' in page, view
    assert 'id="notfound-text"' in page and 'href="#/projects"' in page
    assert (
        'id="data-picker"' not in page and 'id="label-picker"' not in page
    )  # every project page has its project
    # Overview and Settings share one template; each marks the panels that are its own
    assert page.count("only-overview") == 5 and page.count("only-settings") == 6


def test_the_scripts_build_every_address_with_the_route_helpers():
    old_address = re.compile(r"""["'`]#/(data|label|overview|models|evaluate|projects/)""")
    for path, text in scripts():
        code = [line for line in text.splitlines() if not line.lstrip().startswith(("*", "//", "/*"))]
        assert not [line for line in code if old_address.search(line)], path.name


def test_the_projects_view_is_written_in_the_language_of_the_request(client):
    page = client.get("/", headers={"Accept-Language": "pt-BR"}).text
    assert "Criar meu primeiro projeto" in page and "Todos os projetos" in page
    assert "Create my first project" not in page


def test_the_file_chooser_accepts_exactly_what_the_server_imports(client):
    page = client.get("/").text
    accept = re.search(r'id="file-input"[^>]*accept="([^"]+)"', page)
    assert accept is not None
    assert tuple(accept.group(1).split(",")) == EXTENSIONS


def test_the_data_view_is_written_in_the_language_of_the_request(client):
    page = client.get("/", headers={"Accept-Language": "pt-BR"}).text
    assert "Escolher arquivos para copiar" in page and "Importar uma pasta" in page
    assert "Choose files to copy in" not in page
    assert "Este projeto ainda não tem imagens" in page


def test_the_label_view_is_written_in_the_language_of_the_request(client):
    page = client.get("/", headers={"Accept-Language": "pt-BR"}).text
    assert "Imagens para rotular" in page and "Remover o rótulo" in page and "Desfazer" in page
    assert "Images to label" not in page


def test_the_label_workspace_has_the_strip_the_rail_the_work_area_and_the_tabs(client):
    page = client.get("/").text
    for marker in (
        'class="page-head page-head-actions label-head"',
        'id="label-progress"',
        'id="label-layout"',
        'id="label-queue-panel"',
        'id="label-rail"',
        'id="label-work"',
        'id="label-tabs"',
        'id="label-panel-classes"',
        'id="label-panel-info"',
    ):
        assert marker in page, marker
    # the toolbar list button is the one control that shows and hides the queue
    assert 'id="label-queue-close"' not in page
    # the queue is hidden until the script opens it (a collapsed panel takes no room)
    assert re.search(r'<aside class="label-queue" id="label-queue-panel"[^>]*\bhidden\b', page)
    # the progress is in the header strip, before the workspace
    assert page.index('id="label-progress"') < page.index('id="label-layout"')


def test_task_and_job_are_the_words_in_both_languages_and_the_type_is_tipo():
    en = json.loads((STATIC_DIR.parents[1] / "i18n" / "en.json").read_text(encoding="utf-8"))
    pt = json.loads((STATIC_DIR.parents[1] / "i18n" / "pt.json").read_text(encoding="utf-8"))
    assert en["ui.tasks.title"] == pt["ui.tasks.title"] == "Tasks"
    assert en["ui.tasks.job.name"] == pt["ui.tasks.job.name"] == "Job {n}"
    assert "Tipo" in pt["ui.type.switch"] and "type" in en["ui.type.switch"].lower()
    for key, text in pt.items():
        if key.startswith("ui.tasks."):
            assert "tarefa" not in text.lower() and "trabalho" not in text.lower(), key


def test_every_progress_bar_is_named_by_the_line_that_says_what_it_shows():
    """A `<progress>` needs a name (ARIA 1.2): each one points at its title or status line."""
    for name in ("learn-panel", "example-dialog", "job-card", "import-card"):
        source = read_static("js", "components", f"{name}.js")
        assert (
            "aria-labelledby" in source[source.index('el("progress"') :][:200]
            or 'bar.setAttribute("aria-labelledby"' in source
        ), name


def test_no_script_uses_the_deprecated_routes_or_the_deprecated_project_fields():
    for path, text in scripts():
        assert not re.search(r"/api/projects/\$\{[\w.]+\}/(labels|classes)\b", text), path.name
        assert not re.search(r"(?<![\w.])project\.tasks\b", text), (
            path.name
        )  # a text key may say project.tasks.x
        assert "ui.task." not in text, path.name


def test_the_curve_name_and_the_counted_sentences_have_a_singular_form():
    """One version is "1 version", not "1 versions"."""
    for lang in ("en", "pt"):
        texts_lang = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        for key in ("ui.evaluate.curve.summary", "ui.projects.tile_meta_split", "ui.label.progress.text"):
            assert key not in texts_lang and f"{key}.one" in texts_lang and f"{key}.other" in texts_lang, key
        assert "versions" not in texts_lang["ui.evaluate.curve.summary.one"].replace("{count}", "")
        assert "ões" not in texts_lang["ui.evaluate.curve.summary.one"]


def test_the_reasons_a_comparison_is_refused_have_a_sentence_in_both_languages():
    reasons = {"ui.reason.no_common_reference", "ui.reason.answers_not_kept"}
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert reasons <= set(texts)
        assert "_" not in texts["ui.reason.no_common_reference"]


def test_the_mask_and_click_strings_of_the_segmentation_label_are_in_one_language():
    """pt has no English mask or prompt, the undo text is one status."""
    pt, en = texts("pt"), texts("en")
    for key, text in pt.items():
        if key.startswith(("ui.sam.", "ui.shapes.describe.")):
            assert not re.search(r"\b(mask|masks|prompt|prompts)\b", text, re.IGNORECASE), key
    assert not en["ui.label.undo.done"].startswith("Undone")


def test_the_class_folders_export_report_agrees_in_pt_and_the_note_lists_the_columns_of_the_csv():
    """The pt report has no plural name before a singular verb; the note names the reference columns."""
    assert texts("pt")["ui.export.card.sum.done"] == "Exportação: {format}. {parts}."
    assert texts("en")["ui.export.card.sum.done"] == "{format} exported: {parts}."
    for lang in ("en", "pt"):
        note = texts(lang)["ui.export.never"]
        assert "reference_class_id" in note and "reference_class_name" in note


def test_no_text_names_the_machine_its_speed_or_a_local_path():
    for language in ("en", "pt"):
        words = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert "{python}" not in words["error.export_not_installed"]
        assert "CPU" not in words["ui.models.group.cnn.when"]
    for manifest in (STATIC_DIR.parents[1] / "ml" / "families").glob("cls-memory-*/manifest.json"):
        assert "Custa mais tempo" not in manifest.read_text(encoding="utf-8")


def test_delete_project_texts_say_the_project_goes_to_the_trash_where_it_can_be_restored():
    """The danger zone and the delete dialog name the trash of App settings and the way back."""
    for language in ("en", "pt"):
        data = texts(language)
        for key in ("ui.project.danger.body", "ui.project.delete_recover"):
            assert re.search(r"trash|lixeira", data[key], re.IGNORECASE), (language, key)
            assert re.search(r"restor|restaur", data[key], re.IGNORECASE), (language, key)
        for key in ("ui.project.menu.delete", "ui.project.delete_confirm", "ui.project.deleted"):
            assert not re.search(r"trash|lixeira", data[key], re.IGNORECASE), (language, key)


def test_the_portuguese_texts_call_a_tag_a_tag():
    words = texts("pt")
    tagged = {key: text for key, text in words.items() if key.startswith(("ui.tags.", "error.tag"))}
    assert tagged and not [key for key, text in tagged.items() if "etiqueta" in text.lower()]
    assert words["ui.tags.title"] == "Tags"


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


def test_the_copy_texts_exist_in_both_languages_with_the_same_placeholders_and_are_all_used():
    pt, en = texts("pt"), texts("en")
    sources = "\n".join(path.read_text(encoding="utf-8") for path in (STATIC_DIR / "js").rglob("*.js"))
    for key in COPY_KEYS:
        assert key in pt and key in en
        assert set(re.findall(r"\{(\w+)\}", pt[key])) == set(re.findall(r"\{(\w+)\}", en[key])), key
        base = key.removesuffix(".one").removesuffix(".other")
        assert f'"{base}"' in sources, key  # a text that no page uses is dead
        assert "exclu" not in pt[key].lower()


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


def test_pt_learn_again_text_uses_the_feminine_article_for_a_version():
    # "cria o m{next}" while every other text says "a m{model}"
    assert "cria a m{next} e substitui" in texts("pt")["ui.learn.again.replaces"]
    assert "cria a m{next}." in texts("pt")["ui.learn.again.creates"]


def test_the_advice_of_the_picker_names_the_verdict_once_and_in_lower_case():
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert (
            "{verdict}" not in texts["ui.models.advice.rule"] and "{verdict}" in texts["ui.models.advice.now"]
        )
        for key in ("ui.models.advice.rule", "ui.models.advice.met"):
            assert "No clear difference" not in texts[key] and "Sem diferença clara" not in texts[key]


def test_the_favicon_path_serves_the_icon_of_the_page(client):
    # a browser asks /favicon.ico by itself; it gets the same icon the page declares, not a 404
    response = client.get("/favicon.ico")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/svg+xml")
    assert response.content == client.get("/static/favicon.svg").content


def test_the_modules_load_from_a_build_address_kept_for_a_year(client):
    page = client.get("/")
    assert page.headers["cache-control"] == "no-cache"
    entry = re.search(r'src="(/static/v/([0-9a-f]{12})/js/main\.js)"', page.text)
    assert entry is not None
    module = client.get(entry.group(1))
    assert module.status_code == 200
    assert module.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert module.content == client.get("/static/js/main.js").content
    imported = client.get(f"/static/v/{entry.group(2)}/js/shell/api.js")  # a relative import of a module
    assert imported.headers["cache-control"].endswith("immutable")
    assert client.get(f"/static/v/{entry.group(2)}/js/nothing.js").status_code == 404


def test_a_stylesheet_with_its_build_is_kept_and_without_it_is_checked_again(client):
    build = re.search(r"/static/css/app\.css\?v=([0-9a-f]{12})", client.get("/").text).group(1)
    assert client.get(f"/static/css/app.css?v={build}").headers["cache-control"].endswith("immutable")
    assert client.get("/static/css/app.css").headers["cache-control"] == "no-cache"
    assert client.get(f"/static/css/app.css?x=1&v={build}").headers["cache-control"].endswith("immutable")
    for query in ("nov=1", "v=", "a=v%3D1"):  # not the v parameter
        assert client.get(f"/static/css/app.css?{query}").headers["cache-control"] == "no-cache"


def test_the_build_changes_when_a_static_file_changes(monkeypatch, tmp_path):
    (tmp_path / "a.js").write_text("one", encoding="utf-8")
    monkeypatch.setattr(pages, "STATIC_DIR", tmp_path)
    first = pages.static_build()
    assert pages.static_build() == first
    (tmp_path / "a.js").write_text("three", encoding="utf-8")
    assert pages.static_build() != first


def test_the_page_reads_the_static_files_once_per_run(monkeypatch, tmp_path):
    (tmp_path / "a.js").write_text("one", encoding="utf-8")
    monkeypatch.setattr(pages, "STATIC_DIR", tmp_path)
    pages.current_build.cache_clear()
    try:
        first = pages.current_build()
        (tmp_path / "a.js").write_text("three", encoding="utf-8")
        assert pages.current_build() == first
    finally:
        pages.current_build.cache_clear()


def test_the_first_page_finds_its_template_and_both_dictionaries_ready(monkeypatch, tmp_path):
    monkeypatch.setattr(pages, "STATIC_DIR", tmp_path)
    (tmp_path / "js").mkdir()
    (tmp_path / pages.MAIN_MODULE).write_text("", encoding="utf-8")
    cached = (
        pages.current_build,
        pages.dictionary,
        pages.first_modules,
        pages.page_modules,
        pages.direct_imports,
        pages.static_files,
    )
    for function in cached:
        function.cache_clear()
    try:
        pages.warm()
        assert pages.dictionary.cache_info().currsize == len(pages.LANGUAGES)
        assert pages.current_build.cache_info().currsize == 1
        assert all(function.cache_info().currsize == 1 for function in cached[2:])
    finally:
        for function in cached:
            function.cache_clear()


def test_each_module_is_read_once_for_the_shell_and_every_page(monkeypatch, tmp_path):
    js = tmp_path / "js"
    (js / "pages").mkdir(parents=True)
    (js / "shared.js").write_text("", encoding="utf-8")
    (js / "main.js").write_text('import "./shared.js";\n', encoding="utf-8")
    for name in ("a", "b"):
        (js / "pages" / f"{name}.js").write_text(
            'import { x } from "../shared.js";\nimport "./lib.js";\nimport "./gone.js";\n', encoding="utf-8"
        )
    (js / "pages" / "lib.js").write_text("", encoding="utf-8")
    reads = []
    original = Path.read_text
    monkeypatch.setattr(
        Path, "read_text", lambda self, *a, **k: reads.append(self.name) or original(self, *a, **k)
    )
    monkeypatch.setattr(pages, "STATIC_DIR", tmp_path)
    cached = (pages.direct_imports, pages.first_modules, pages.static_files)
    for function in cached:
        function.cache_clear()
    try:
        found = pages.page_modules.__wrapped__()
    finally:
        for function in cached:
            function.cache_clear()
    assert found == {"js/pages/a.js": ("js/pages/lib.js",), "js/pages/b.js": ("js/pages/lib.js",)}
    assert sorted(reads) == sorted(set(reads))


def test_the_imports_of_every_module_are_checked_against_one_walk_not_one_stat_each(monkeypatch, tmp_path):
    js = tmp_path / "js"
    js.mkdir()
    (js / "lib.js").write_text("", encoding="utf-8")
    for name in ("a", "b", "c"):
        (js / f"{name}.js").write_text('import "./lib.js";\nimport "./gone.js";\n', encoding="utf-8")
    monkeypatch.setattr(pages, "STATIC_DIR", tmp_path)
    stats = []
    original = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda self: stats.append(self.name) or original(self))
    cached = (pages.direct_imports, pages.static_files)
    for function in cached:
        function.cache_clear()
    try:
        found = [pages.direct_imports((js / f"{name}.js").resolve()) for name in ("a", "b", "c")]
    finally:
        for function in cached:
            function.cache_clear()
    assert all(names == ((js / "lib.js").resolve(),) for names in found)
    assert stats == []


def test_every_link_of_the_side_menu_and_the_phone_bar_is_named_by_its_text_and_not_by_a_value(client):
    page = client.get("/").text
    bottom = page[
        page.index('<nav class="bottombar"') : page.index("</nav>", page.index('<nav class="bottombar"'))
    ]
    links = re.findall(r"<a [^>]*>", bottom)
    assert links and all("aria-label=" in link and "data-i18n-aria-label=" in link for link in links)
    assert 'id="label-advance" aria-label=' in page


def test_the_first_screen_says_loading_in_the_language_of_the_request_until_the_script_draws_the_page(client):
    for language, word in (("en", "Loading…"), ("pt-BR", "Carregando…")):
        page = client.get("/", headers={"Accept-Language": language}).text
        view = page[page.index('<div id="view">') : page.index('<template id="view-projects">')]
        assert 'class="models-skeleton boot-loading"' in view and word in view
        assert 'class="skeleton skeleton-block"' in view


def test_the_page_lists_the_modules_of_each_section_page_past_the_shell(client):
    # Label read its 180 modules one level of imports at a time after the page module arrived
    page = client.get("/").text
    found = re.search(r'<script type="application/json" id="page-modules">(.*?)</script>', page)
    assert found is not None
    listed = json.loads(found[1])
    assert listed == {name: list(modules) for name, modules in pages.page_modules().items()}
    shell = set(pages.first_modules())
    label = set(listed["js/pages/label.js"])
    assert "js/components/label/label-screen.js" in label and not label & shell
    assert "js/pages/projects.js" not in listed  # its modules all come with the shell
