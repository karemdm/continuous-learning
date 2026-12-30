# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "data", "data-paint.js")
DATA = STATIC_DIR.joinpath("js", "components", "data").as_uri()
I18N_URL = json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())

PAGE = """
const { createState } = await import("DATA_URL/data-state.js");
const calls = [];
const requests = [];
globalThis.CSS = { escape: (v) => String(v) };
globalThis.location = { hash: "#/p/p1/data" };
globalThis.history = { replaceState: (_a, _b, hash) => { location.hash = hash; } };
let jobs = [];
globalThis.fetch = async (url, init = {}) => {
  requests.push({ url: String(url), method: init.method ?? "GET" });
  const data = String(url).startsWith("/api/jobs") ? { jobs } : {};
  return { ok: true, status: 200, json: async () => data, headers: new Headers() };
};
const root = document.createElement("div");
for (const id of ["data-report", "data-busy", "data-search-input", "filters-chips", "filters-toggle",
  "filters-count",
  "data-loading", "data-empty", "data-empty-trash",
  "data-tabs", "data-library", "data-tasks", "data-curation", "data-map", "data-actions",
  "data-tab-tasks-count", "data-tab-images-count", "library-nomatch", "library-nomatch-text",
  "library-nomatch-action", "library-count", "select-all", "selection-count", "selection-bar",
    "selection-view", "selection-open",
  "selection-clear", "selection-remove", "selection-export", "selection-label",
  "selection-reserve", "selection-reserve-text", "selection-promote",
  "selection-promote-text", "data-project", "drop-project", "data-type-hint"]) {
  const node = document.createElement(id === "filters-chips" ? "ul" : "div");
  node.id = id;
  root.append(node);
}
const log = (name) => (...args) => { calls.push([name, ...args]); };
const project = { id: "p1", name: "Flowers", type: "classification", classes: [] };
const s = createState({ root, project, signal: new AbortController().signal });
s.info = { total: 4, loaded: 4, selected: 0, hasMore: false, loading: false, failed: false };
s.grid = { setScope: log("grid.setScope"), reload: async (...a) => { calls.push(["grid.reload", ...a]); },
  selectedImages: () => [], markNew: async (...a) => { calls.push(["grid.markNew", ...a]); },
  setClasses: log("grid.setClasses") };
s.filters = { set: log("filters.set"), announce: log("filters.announce"),
  setClasses: log("filters.setClasses") };
s.taskPanel = { setViewing: log("taskPanel.setViewing"),
  reload: async () => { calls.push(["taskPanel.reload"]); } };
s.scopeBar = { element: document.createElement("div"), set: log("scopeBar.set"), setTasks: () => false };
s.reviewFilter = { setCounts: log("reviewFilter.setCounts"), set: log("reviewFilter.set"),
  state: () => ({}) };
s.referenceBar = { reload: log("referenceBar.reload"), setActive: log("referenceBar.setActive"),
  setReviewing: () => {} };
s.progress = { hide: log("progress.hide"), update: log("progress.update") };
s.learn = { refresh: log("learn.refresh") };
s.inLabel = document.createElement("span");
const settle = async () => { for (let i = 0; i < 8; i++) { await tick(); } };
const asked = (part) => requests.some((r) => r.url.includes(part));
const text = (id) => root.querySelector(`#${id}`).textContent;
const hidden = (id) => root.querySelector(`#${id}`).hidden;
"""
PAGE = PAGE.replace("DATA_URL", DATA)


@needs_node
def test_select_all_shown_becomes_clear_selection_when_every_shown_image_is_selected():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const out = [];
        for (const [loaded, selected] of [[5, 5], [5, 2], [0, 0]]) {
          s.info = { ...s.info, total: loaded, loaded, selected };
          mod.paint(s);
          const button = root.querySelector("#select-all");
          out.push([mod.allShownSelected(s), button.hidden, button.disabled]);
          out.at(-1).push(button.dataset.mode, button.textContent, hidden("selection-clear"));
        }
        return out;
        """,
    )
    assert shown == [
        [True, False, False, "clear", "ui.data.selection.clear", True],  # the one Clear is the top button
        [False, False, False, "shown", "ui.data.selection.select_all", False],
        [False, False, True, "shown", "ui.data.selection.select_all", True],
    ]


@needs_node
def test_the_buttons_of_the_references_name_no_number_while_part_of_the_selection_is_not_read():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const labeled = { id: "i1", label: { class_id: "c1" }, boxes: 0, reference: null };
        s.grid.selectedImages = () => [labeled];
        s.info = { ...s.info, selected: 1 };
        mod.paint(s);
        const read = [text("selection-reserve-text"), hidden("selection-promote")];
        s.info = { ...s.info, selected: 2000 };  // after "Select all": one image read, the rest not
        mod.paint(s);
        return [read, text("selection-reserve-text"), text("selection-promote-text"), hidden("selection-reserve"), hidden("selection-promote")];
        """,
    )
    assert shown[0] == ["ui.reference.reserve.selection", True]
    assert shown[1:] == [
        "ui.reference.reserve.selection_any",
        "ui.reference.promote.button_any",
        False,
        False,
    ]


@needs_node
def test_use_as_examples_hides_after_select_all_when_no_task_keeps_an_image_to_measure():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.info = { ...s.info, selected: 2000 };  // after "Select all": nothing read
        s.tasksKnown = true;
        s.tasks = [{ id: 1, labeled: 2, references: 0 }, { id: 2, labeled: 1 }];
        mod.paint(s);
        const none = hidden("selection-promote");
        s.tasks = [{ id: 1, labeled: 2, references: 0 }, { id: 2, labeled: 1, references: 3 }];
        mod.paint(s);
        return [none, hidden("selection-promote"), hidden("selection-reserve")];
        """,
    )
    assert shown == [True, False, False]


@needs_node
def test_the_data_header_says_how_many_images_are_kept_to_measure():
    words = json.dumps(
        {
            key: value
            for key, value in texts("en").items()
            if key.startswith(("ui.data.", "ui.label.progress"))
        }
    )
    shown = dom_run(
        MODULE,
        PAGE
        + "const pageFetch = globalThis.fetch;\n"
        + f"globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => ({words}) }});\n"
        + f"await (await import({I18N_URL})).setLanguage('en', false);\n"
        + """
        globalThis.fetch = pageFetch;
        s.settled = true;
        s.tasksKnown = true;
        s.info = { ...s.info, total: 240 };
        s.tasks = [{ id: 1, labeled: 70, references: 130 }];
        mod.paint(s);
        const withReferences = [text("data-project"), root.querySelector("#data-project").title];
        s.tasks = [{ id: 1, labeled: 70, references: 0 }];
        mod.paint(s);
        const plain = [text("data-project"), root.querySelector("#data-project").title];
        s.info = { ...s.info, total: 3 };
        s.tasks = [{ id: 1, labeled: 0, references: 3 }];
        mod.paint(s);
        return [withReferences, ...plain, text("data-project")];
        """,
    )
    kept, plain, plain_title, all_kept = shown
    assert kept[0] == "240 images · 1 task · 70 labeled of 110 images to teach (64%) · 130 kept to measure"
    assert kept[1] == "ui.labeled.report.reference_hint"
    assert plain == "240 images · 1 task · 70 of 240 labeled (29%)" and plain_title == ""
    assert all_kept == "3 images · 1 task · 3 kept to measure"


@needs_node
def test_the_data_header_leaves_the_progress_out_while_the_tasks_are_read_again_after_a_removal():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.settled = true;
        s.tasksKnown = true;
        s.projectImages = 10;
        s.tasks = [{ id: 1, labeled: 12, references: 0 }];
        s.tasksStale = true;
        mod.paint(s);
        const stale = text("data-project");
        s.tasksStale = false;
        mod.paint(s);
        return [stale, text("data-project")];
        """,
    )
    assert "ui.data.context" not in shown[0] and "ui.data.count.images" in shown[0]
    assert "ui.data.context" in shown[1] or "progress" in shown[1].lower()


@needs_node
def test_the_data_header_of_an_empty_project_has_no_line_of_zeros():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.settled = true;
        s.tasksKnown = true;
        s.info = { ...s.info, total: 0, loaded: 0 };
        s.tasks = [];
        mod.paint(s);
        return text("data-project");
        """,
    )
    assert shown == ""


@needs_node
def test_a_page_opened_with_a_filter_reads_the_project_from_its_tasks_and_counts_the_images_shown():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.settled = true;
        s.tasksKnown = true;
        s.filter = { kind: "class", classIds: ["c001"] };
        s.info.total = 3;
        s.tasks = [{ id: 1, images: 24, labeled: 9, references: 15 }];
        mod.paint(s);
        const filtered = [s.projectImages, text("data-tab-images-count"), text("data-project")];
        s.filter = { kind: "all" };
        s.info.total = 24;
        mod.paint(s);
        return [filtered, text("data-tab-images-count"), text("data-project")];
        """,
    )
    assert shown[0][:2] == [24, "3"] and shown[1] == "24"
    assert (
        "ui.data.count.images_shown" in shown[0][2] and "ui.data.context" not in shown[0][2]
    )  # no labeled count beside a filtered count
    assert "ui.data.context" in shown[2]


@needs_node
def test_the_tab_the_page_shows_is_the_one_a_reload_opens():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        localStorage.setItem("cl.data_tab_p1", "tasks");
        s.tab = "images";  // a link or an ended import moved the page to Images
        mod.paint(s);
        const images = localStorage.getItem("cl.data_tab_p1");
        s.tab = "curation";
        mod.paint(s);
        return [images, localStorage.getItem("cl.data_tab_p1"), location.hash];
        """,
    )
    assert shown == ["images", "curation", "#/p/p1/data?tab=curation"]


@needs_node
def test_curation_and_map_share_one_part_moved_into_the_panel_of_the_open_tab():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const shows = [];
        const element = document.createElement("div");
        s.curation = { element, show: (on, mode) => shows.push([on, mode]) };
        root.querySelector("#data-curation").append(element);
        s.tab = "map";
        mod.paint(s);
        const onMap = [element.parentElement.id, hidden("data-map"), hidden("data-curation"), location.hash];
        s.tab = "curation";
        mod.paint(s);
        return [onMap, element.parentElement.id, shows];
        """,
    )
    assert shown[0] == ["data-map", False, True, "#/p/p1/data?tab=map"]
    assert shown[1] == "data-curation"
    assert shown[2] == [[True, "map"], [True, "checks"]]


@needs_node
def test_an_empty_list_says_why_and_offers_the_way_out_of_each_filter():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.settled = true;
        s.info = { ...s.info, total: 0, loaded: 0, selected: 0 };
        const out = {};
        s.tags = { names: ["night"], mode: "any" };
        mod.paint(s);
        out.tags = [text("library-nomatch-text"), text("library-nomatch-action"), hidden("library-nomatch")];
        s.tags = { names: [], mode: "any" };
        s.marks = { flagged: true, checked: null, issues: false, notes: false };
        mod.paint(s);
        out.flags = [text("library-nomatch-text"), text("library-nomatch-action")];
        s.marks = { flagged: false, checked: null, issues: true, notes: false };
        mod.paint(s);
        out.checks = text("library-nomatch-text");
        s.marks = { flagged: false, checked: null, issues: false, notes: false };
        s.nameText = "rose";
        mod.paint(s);
        out.search = [text("library-nomatch-text"), text("library-nomatch-action")];
        s.nameText = "";
        s.filter = { kind: "all", classIds: [] };
        s.info = { ...s.info, total: 3, loaded: 3 };
        mod.paint(s);
        out.shown = hidden("library-nomatch");
        return out;
        """,
    )
    assert shown["tags"] == ["ui.tags.nomatch", "ui.tags.nomatch_clear", False]
    assert shown["flags"] == ["ui.flags.nomatch", "ui.flags.nomatch_clear"]
    assert shown["checks"] == "ui.checks.nomatch"
    assert shown["search"] == ["ui.data.search_empty", "ui.data.search_clear"]
    assert shown["shown"] is True


@needs_node
def test_a_long_list_offers_every_image_of_the_list_not_only_the_page_read():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const out = [];
        const cases = [[1344, 120, 0], [1344, 120, 120], [1344, 120, 1344], [120, 120, 120]];
        for (const [total, loaded, selected] of cases) {
          s.info = { ...s.info, total, loaded, selected, hasMore: loaded < total };
          mod.paint(s);
          const button = root.querySelector("#select-all");
          out.push([button.dataset.mode, button.hidden, button.textContent, hidden("selection-clear")]);
        }
        return out;
        """,
    )
    assert shown == [
        [
            "matching",
            False,
            "ui.data.selection.select_all",
            True,
        ],  # the count of the list, not of the page read
        ["matching", False, "ui.data.selection.select_all", False],  # a part: the bar clears
        ["clear", False, "ui.data.selection.clear", True],  # every match is selected: the button clears
        ["clear", False, "ui.data.selection.clear", True],  # a short list has no more to take
    ]


@needs_node
def test_the_count_stays_empty_while_the_first_page_is_loading():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.settled = true;
        s.info = { ...s.info, total: 0, loaded: 0, loading: true };
        mod.paint(s);
        const loading = text("library-count");
        s.info = { ...s.info, loading: false };
        mod.paint(s);
        return [loading, text("library-count")];
        """,
    )
    assert shown[0] == ""
    assert shown[1] != ""


@needs_node
def test_the_tasks_tab_shows_no_count_before_the_tasks_are_read():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.settled = true;
        mod.paint(s);
        const before = text("data-tab-tasks-count");
        s.tasksKnown = true;
        mod.paint(s);
        return [before, text("data-tab-tasks-count")];
        """,
    )
    assert shown == ["", "0"]
