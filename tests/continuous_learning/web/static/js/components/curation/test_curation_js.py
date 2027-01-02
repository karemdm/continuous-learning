# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "curation", "curation.js")
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())

SETUP = """
window.addEventListener = () => {};
globalThis.getComputedStyle = () => ({ gridTemplateColumns: "1fr 1fr", rowGap: "0px" });
const answers = { map: { ready: false, reason: "not_embedded" }, images: { items: [], total: 0 } };
globalThis.fetch = async (url) => {
  const key = Object.keys(answers).find((name) => url.includes(`/${name}`));
  const ok = key !== undefined;
  return {
    status: ok ? 200 : 404,
    ok,
    headers: { get: () => null },
    json: async () => (ok ? answers[key] : {}),
  };
};
const make = async (tasks = [], mode = "checks") => {
  const controller = new AbortController();
  const tab = mod.createCuration({
    project: { id: "p", type: "detection" },
    classes: [],
    getTasks: () => tasks,
    getTotal: () => 0,
    signal: controller.signal,
  });
  document.body.append(tab.element);
  tab.show(true, mode);
  await tick(); await tick(); await tick();
  return tab;
};
const part = (tab, name) => tab.element.querySelector(name);
"""


@needs_node
def test_before_the_images_are_embedded_the_tab_shows_only_the_map_empty_state():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const tab = await make();
        return {
          side: part(tab, ".cur-side").hidden,
          search: part(tab, ".cur-head").children[1].hidden,
          empty: part(tab, ".cur-embed-block") !== null,
          tools: part(tab, ".cur-map-tools").hidden,
          shown: tab.element.hidden,
        };
        """,
    )
    assert shown["side"] is True and shown["search"] is True and shown["empty"] is True
    assert shown["tools"] is True
    assert shown["shown"] is False


@needs_node
def test_the_scope_is_not_offered_on_a_map_that_does_not_exist_yet_but_stays_for_the_checks():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const tab = await make([{ id: 1, name: "Task 1" }, { id: 2, name: "Task 2" }], "map");
        const onMap = part(tab, ".cur-head").hidden;
        tab.show(true, "checks");
        return { onMap, onChecks: part(tab, ".cur-head").hidden };
        """,
    )
    assert shown == {"onMap": True, "onChecks": False}


@needs_node
def test_once_the_map_is_there_the_side_panel_and_search_come_back():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const tab = await make([], "map");
        tab.element.querySelector(".cur-side").hidden = true;
        answers.map = { ready: false, reason: "too_few" };
        await tab.reload();
        await tick(); await tick();
        return {
          side: part(tab, ".cur-side").hidden,
          search: part(tab, ".cur-head").children[1].hidden,
          empty: part(tab, ".cur-embed-block"),
        };
        """,
    )
    assert shown == {"side": False, "search": False, "empty": None}


@needs_node
def test_curation_shows_the_checks_and_map_shows_the_map_with_the_selection_under_each():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        answers.map = { ready: false, reason: "too_few" };
        const tab = await make([{ id: 1, name: "Task 1" }, { id: 2, name: "Task 2" }]);
        const shownParts = () => [...tab.element.children].filter((child) => !child.hidden).map((child) => child.className.split(" ")[0]);
        const checks = shownParts();
        const summaryInChecks = part(tab, ".cur-summary").parentElement.className;
        tab.show(true, "map");
        const map = shownParts();
        const summaryOnMap = part(tab, ".cur-summary").parentElement.className;
        tab.show(true, "checks");
        return { checks, map, summaryInChecks, summaryOnMap, search: part(tab, ".cur-head").children[1].hidden, mode: tab.element.dataset.mode };
        """,
    )
    assert shown["checks"] == ["cur-head", "cur-tiles", "cur-panel", "cur-summary", "cur-bar-host"]
    assert shown["map"] == ["cur-head", "cur-maprow", "cur-bar-host"]
    assert shown["summaryInChecks"] == "curation" and shown["summaryOnMap"] == "cur-side"
    assert shown["search"] is True and shown["mode"] == "checks"  # the search by text belongs to the map


@needs_node
def test_the_scope_is_offered_only_when_the_project_has_several_tasks():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const one = await make([{ id: 1, name: "Task 1" }]);
        const two = await make([{ id: 1, name: "Task 1" }, { id: 2, name: "Task 2" }]);
        return [part(one, ".cur-scope").hidden, part(two, ".cur-scope").hidden, part(two, "#cur-scope").children.length];
        """,
    )
    assert shown == [True, False, 3]


def test_the_gallery_texts_are_translated():
    assert texts("pt")["ui.curation.gallery.back"] == "Voltar"
    assert texts("en")["ui.curation.gallery.title.other"] == "{source} · {count} images"


@needs_node
def test_coming_back_from_label_opens_the_tab_on_the_check_and_the_scope_it_was_left_at():
    shown = dom_run(
        MODULE,
        SETUP
        + f"""
        const back = await import("{STATIC_DIR.joinpath("js", "components", "curation").as_uri()}/curation-return.js");
        const pressed = (tab, key) => [...tab.element.querySelectorAll("[aria-pressed=true]")].some((node) => node.textContent.includes(key));
        const fresh = pressed(await make(), "ui.curation.check.blurry");
        back.keepCurationPlace({{ project: {{ id: "p" }}, check: "blurry", task: null, limits: {{ min_sharpness: 40 }}, ids: [], source: "", gallery: null }}, {{ indexOf: () => -1 }}, {{ id: "x" }});
        const tab = await make();
        return {{ fresh, restored: pressed(tab, "ui.curation.check.blurry"), kept: back.takeCurationPlace("p") }};
        """,
    )
    assert shown["fresh"] is False and shown["restored"] is True
    assert shown["kept"] is None  # the tab took it


@needs_node
def test_the_selection_line_names_only_the_parts_above_zero_each_with_its_plural():
    # "2 selecionadas: 0 ensinam, 1 reservadas para medir, 1 sem rótulo; 0 classes entre as que ensinam"
    words = {
        key: text
        for key, text in texts("pt").items()
        if key.startswith(("ui.curation.selected_", "ui.curation.class_count"))
    }
    shown = dom_run(
        MODULE,
        f"globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => ({json.dumps(words)}) }});\n"
        f"await (await import({I18N_URL})).setLanguage('pt', false);\n"
        + """
        const none = { count: 2, taught: 0, measure: 1, unlabeled: 1, classes: [] };
        const some = { count: 3, taught: 2, measure: 1, unlabeled: 0, classes: ["c1"] };
        return [mod.selectedText(none), mod.selectedText(some)];
        """,
    )
    assert shown == [
        "2 selecionadas: 1 reservada para medir, 1 sem rótulo",
        "3 selecionadas: 2 ensinam, 1 reservada para medir; 1 classe entre as que ensinam",
    ]
