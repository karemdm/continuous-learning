import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json

from continuous_learning.core.errors import texts

MODULE = ("components", "data", "data-views.js")
DATA = STATIC_DIR.joinpath("js", "components", "data").as_uri()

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
for (const id of ["data-report", "data-search-input", "filters-chips", "filters-toggle",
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
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
let saved = [{ id: "v1", name: "Night cats", filter: { kind: "class", class_ids: ["c1"], level: null,
  include_reference: false, tags: ["night"], tag_mode: "any", search: "", marks: { flagged: true } } }];
const sent = [];
globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(init.body) : null;
  requests.push({ url: String(url), method: init.method ?? "GET", body });
  const method = init.method ?? "GET";
  let data = {};
  if (String(url).endsWith("/views") && method === "GET") {
    data = { views: saved };
  } else if (method === "PATCH") {
    Object.assign(saved.find((view) => url.endsWith(view.id)), body);
    data = saved[0];
  } else if (method === "POST") {
    sent.push(body);
    saved.push({ id: "v2", name: body.name, filter: body.filter });
    data = { id: "v2", name: body.name };
  }
  return { ok: true, status: 200, json: async () => data, headers: new Headers() };
};
const classes = [{ id: "c1", name: "cat" }, { id: "c2", name: "dog" }];
s.classes = classes;
s.project = { ...s.project, classes };
s.tagFilter = { element: document.createElement("div"), set: (chosen) => calls.push(["tagFilter.set",
  chosen]) };
s.imageSearch = { set: (text) => calls.push(["imageSearch.set", text]) };
s.search = { showName: () => calls.push(["search.showName"]) };
root.append(s.tagFilter.element);
mod.buildViews(s);
await mod.restoreView(s);
const button = () => root.querySelector(".data-views-button");
const panel = () => root.querySelector(".data-views-panel");
const dialog = () => document.querySelector("dialog");
""".replace("DATA_URL", DATA)


@needs_node
def test_a_view_keeps_the_filters_of_the_data_page_and_matches_them_again():
    # a view keeps the segment, the classes, the tags, the search and the marks; another filter leaves it,
    # and a view saved before the marks matches a page without any
    expression = """(() => {
        const marks = {flagged: true, checked: null, issues: false, notes: false};
        const s = {filter: {kind: "status", classIds: ["c2", "c1"], status: ["complete"]},
            tags: {names: ["Night"], mode: "any"}, nameText: "train", marks};
        const kept = filterOfPage(s);
        const again = {...kept, class_ids: ["c1", "c2"], tags: ["night"]};
        const unmarked = {...kept, marks: {flagged: false, checked: null, issues: false, notes: false}};
        const { marks: _, ...older } = kept;
        return [kept, sameViewFilter(kept, again), sameViewFilter(kept, {...kept, search: "other"}),
            sameViewFilter(kept, older), sameViewFilter(unmarked, older)];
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
            "marks": {"flagged": True, "checked": None, "issues": False, "notes": False},
        },
        True,
        False,
        False,
        True,
    ]


@needs_node
def test_the_views_button_opens_a_panel_that_explains_saved_filters_and_lists_them():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const label = [root.querySelector(".data-views-label").textContent, button().title];
        button().click();
        const help = panel().querySelector(".data-views-help").textContent;
        const rows = panel().querySelectorAll(".data-views-name").map((n) => n.textContent);
        const hint = panel().querySelector(".data-views-hint")?.textContent;
        const save = panel().querySelector(".data-views-save").disabled;
        s.filter = { kind: "class", classIds: ["c2"] };
        button().click();
        button().click();
        return { label, help, rows, hint, save, enabled: panel().querySelector(".data-views-save").disabled,
                 requested: asked("/api/projects/p1/views") };
        """,
    )
    assert shown["label"] == ["ui.views.button", "ui.views.tooltip"]
    assert shown["help"] == "ui.views.help" and shown["rows"] == ["Night cats"]
    assert shown["hint"] == "ui.views.save_hint" and shown["save"] is True
    assert shown["enabled"] is False and shown["requested"] is True


@needs_node
def test_choosing_a_view_puts_its_filters_on_the_page_and_changing_a_filter_leaves_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        button().click();
        panel().querySelector(".data-views-apply").click();
        const applied = { filter: s.filter, tags: s.tags, marks: s.marks, viewId: s.viewId,
          hash: location.hash,
          label: root.querySelector(".data-views-label").textContent,
            pressed: button().getAttribute("aria-pressed"),
          names: calls.map((c) => c[0]) };
        s.tags = { names: [], mode: "any" };
        mod.paintViews(s);
        return { applied, left: [s.viewId, location.hash.includes("view="),
          button().getAttribute("aria-pressed")] };
        """,
    )
    applied = shown["applied"]
    assert applied["filter"] == {"kind": "class", "classIds": ["c1"]}
    assert applied["tags"] == {"names": ["night"], "mode": "any"}
    assert applied["marks"] == {"flagged": True, "checked": None, "issues": False, "notes": False}
    assert applied["viewId"] == "v1" and "view=v1" in applied["hash"]
    assert applied["label"] == "ui.views.applied" and applied["pressed"] == "true"
    assert "tagFilter.set" in applied["names"] and "filters.set" in applied["names"]
    assert shown["left"] == [None, False, "false"]


@needs_node
def test_a_view_with_a_deleted_class_drops_it_once_keeps_the_mark_and_says_so_once():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        saved[0].filter.class_ids = ["c1", "c9"];
        await mod.restoreView(s);
        button().click();
        panel().querySelector(".data-views-apply").click();
        await settle();
        const patch = requests.filter((r) => r.method === "PATCH");
        button().click();
        panel().querySelector(".data-views-apply").click();
        await settle();
        return { patch, filter: s.filter, viewId: s.viewId, stored: saved[0].filter.class_ids,
          toasts: toasts.textContent, patches: requests.filter((r) => r.method === "PATCH").length };
        """,
    )
    assert [p["body"] for p in shown["patch"]] == [{"filter": shown["patch"][0]["body"]["filter"]}]
    assert shown["stored"] == ["c1"] and shown["filter"] == {"kind": "class", "classIds": ["c1"]}
    assert shown["viewId"] == "v1" and shown["patches"] == 1
    assert shown["toasts"].count("ui.views.gone") == 1


@needs_node
def test_save_is_off_while_the_filters_are_those_of_the_view_applied():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        button().click();
        panel().querySelector(".data-views-apply").click();
        button().click();
        const same = { off: panel().querySelector(".data-views-save").disabled,
          hint: panel().querySelector(".data-views-hint").textContent };
        s.nameText = "x";
        mod.paintViews(s);
        button().click();
        button().click();
        return { same, changed: panel().querySelector(".data-views-save").disabled };
        """,
    )
    assert shown["same"] == {"off": True, "hint": "ui.views.save_same"} and shown["changed"] is False


@needs_node
def test_a_renamed_tag_reads_the_views_again_so_the_view_applied_stays():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        button().click();
        panel().querySelector(".data-views-apply").click();
        saved[0].filter.tags = ["evening"];   // what the server did
        s.tags = { names: ["evening"], mode: "any" };
        await s.followTagRename();
        return [s.viewId, root.querySelector(".data-views-label").textContent];
        """,
    )
    assert shown == ["v1", "ui.views.applied"]


@needs_node
def test_a_view_the_address_asks_for_is_applied_when_the_views_are_read_and_a_missing_one_says_so():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.viewWanted = "v1";
        await mod.restoreView(s);
        const found = [s.viewId, s.tags.names];
        s.viewWanted = "v9";
        await mod.restoreView(s);
        return { found, toast: toasts.textContent };
        """,
    )
    assert shown["found"] == ["v1", ["night"]]
    assert "error.view_not_found" in shown["toast"]


@needs_node
def test_the_current_filters_are_saved_with_a_name_and_become_the_view_applied():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.filter = { kind: "class", classIds: ["c2"] };
        s.nameText = "dog";
        s.marks = { flagged: false, checked: false, issues: false, notes: true };
        button().click();
        panel().querySelector(".data-views-save").click();
        dialog().querySelector("input").value = "Dogs";
        dialog().querySelector(".btn-primary").click();
        await settle();
        return { sent, viewId: s.viewId, toast: toasts.textContent };
        """,
    )
    assert shown["sent"] == [
        {
            "name": "Dogs",
            "filter": {
                "kind": "class",
                "class_ids": ["c2"],
                "level": None,
                "include_reference": False,
                "tags": [],
                "tag_mode": "any",
                "search": "dog",
                "marks": {"flagged": False, "checked": False, "issues": False, "notes": True},
            },
        }
    ]
    assert shown["viewId"] == "v2" and "ui.views.saved" in shown["toast"]


def test_tags_and_saved_filters_explain_themselves_and_pt_says_filtros_salvos():
    # "Views" read as a screen in pt; neither control said what it does
    pt, en = texts("pt"), texts("en")
    assert (pt["ui.views.button"], en["ui.views.button"]) == ("Filtros salvos", "Saved filters")
    assert pt["ui.views.tooltip"] == "Guarde os filtros atuais com um nome e volte a eles com um clique."
    assert en["ui.tags.tooltip"].startswith("Mark images with your own words (e.g. night, batch 3)")
    assert pt["ui.views.empty"].startswith(
        "Nenhum filtro salvo. Escolha estado, classe, tags, busca ou sinalização"
    )
    assert pt["ui.tags.no_selection"] == "Selecione imagens para dar uma tag."
    assert pt["ui.curation.region.tag_hint"] == "Transforme uma região em tag para usá-la nos filtros."
    for lang in (pt, en):
        views = [key for key in lang if key.startswith(("ui.views.", "error.view_"))]
        assert not [key for key in views if re.search(r"\bviews?\b", lang[key], re.IGNORECASE)]


@needs_node
def test_enter_in_the_name_dialog_saves_the_view_like_the_button():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.filter = { kind: "class", classIds: ["c2"] };
        button().click();
        panel().querySelector(".data-views-save").click();
        const input = dialog().querySelector("input");
        input.value = "Cats";
        dialog().setAttribute("open", "");  // the stub keeps open as a property only
        input.dispatchEvent(Object.assign(new Event("keydown", { cancelable: true }), { key: "Enter" }));
        await settle();
        return { names: sent.map((item) => item.name), viewId: s.viewId };
        """,
    )
    assert shown["names"] == ["Cats"] and shown["viewId"] == "v2"
