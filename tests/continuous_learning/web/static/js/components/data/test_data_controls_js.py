from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "data", "data-controls.js")
DATA = STATIC_DIR.joinpath("js", "components", "data").as_uri()

PAGE = """
const { createState } = await import("DATA_URL/data-state.js");
const calls = [];
const urls = [];
const log = (name) => (...args) => { calls.push([name, ...args]); };
globalThis.CSS = { escape: (v) => String(v) };
globalThis.location = { hash: "#/p/p1/data" };
globalThis.history = {
  replaceState: (_a, _b, hash) => { location.hash = hash; },
  pushState: (_a, _b, hash) => { location.hash = hash; },
};
globalThis.fetch = async (url) => {
  urls.push(String(url));
  return { ok: true, status: 200, json: async () => ({ suggestions: null }), headers: new Headers() };
};
const root = document.createElement("div");
for (const id of ["data-loading", "data-empty", "data-empty-trash", "data-trash",
"data-library", "data-tasks", "data-curation", "data-map",
  "data-actions", "data-tab-tasks-count", "data-tab-images-count", "library-nomatch", "library-count",
  "select-all", "selection-count", "selection-bar", "selection-view", "selection-open",
  "selection-clear", "selection-remove",
  "selection-export", "selection-label", "selection-reserve",
  "selection-reserve-text", "selection-promote", "selection-promote-text",   "data-project",
  "drop-project", "data-type-hint", "filters-count", "filters-chips"]) {
  const node = document.createElement("div");
  node.id = id;
  root.append(node);
}
const sizes = document.createElement("div");
sizes.id = "thumb-size";
for (const size of [6, 8, 12]) {
  const button = document.createElement("button");
  button.setAttribute("data-size", String(size));
  sizes.append(button);
}
root.append(sizes);
const bar = document.createElement("div");
bar.className = "library-bar";
root.append(bar);
const toggle = document.createElement("button");
toggle.id = "filters-toggle";
root.append(toggle);
const tabs = document.createElement("div");
tabs.id = "data-tabs";
root.append(tabs);
for (const tab of ["images", "tasks"]) {
  const button = document.createElement("button");
  button.setAttribute("data-tab", tab);
  root.append(button);
}
const project = { id: "p1", name: "Flowers", type: "classification", classes: [] };
const s = createState({ root, project, signal: new AbortController().signal });
s.info = { total: 4, loaded: 4, selected: 0, hasMore: false, loading: false, failed: false };
s.grid = { setScope: log("grid.setScope"), selectedImages: () => [] };
s.idsChip = { set: log("idsChip.set") };
s.textSearch = { reset: log("textSearch.reset") };
s.taskPanel = { setViewing: log("taskPanel.setViewing") };
s.scopeBar = { element: document.createElement("div"), set: log("scopeBar.set"), setTasks: () => false };
s.reviewFilter = { setCounts: log("reviewFilter.setCounts") };
const refreshed = [];
const widget = (name, extra = {}) => ({ refresh: () => refreshed.push(name), ...extra });
s.grid.setSize = log("grid.setSize");
s.grid.refresh = () => refreshed.push("grid");
s.curation = { element: document.createElement("div"), show: () => {},
  repaint: () => refreshed.push("curation") };
s.taskPanel = widget("taskPanel", { setViewing: () => {} });
s.scopeBar = widget("scopeBar", { element: document.createElement("div") });
s.imageSearch = widget("imageSearch");
s.idsChip = widget("idsChip");
s.textSearch = widget("textSearch");
s.search = widget("search");
s.filters = widget("filters", { announce: () => {} });
s.reviewFilter = widget("reviewFilter");
s.legend = widget("legend");
s.learn = { refreshTexts: () => refreshed.push("learn") };
s.referenceBar = widget("referenceBar", { setActive: () => {}, setReviewing: () => {} });
s.progress = widget("progress");
s.exportCard = widget("exportCard");
s.outlines = widget("outlines");
s.inLabel = document.createElement("span");
const lastScope = () => calls.filter((c) => c[0] === "grid.setScope").at(-1)[1];
""".replace("DATA_URL", DATA)


@needs_node
def test_the_size_control_starts_on_the_size_nearest_to_the_saved_one_and_shows_it_pressed():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        localStorage.setItem("cl.thumb_size", "11");
        mod.wireControls(s);
        return { sizes: calls.filter((c) => c[0] === "grid.setSize").map((c) => c[1]),
                 pressed: s.sizeButtons.map((b) => b.getAttribute("aria-pressed")) };
        """,
    )
    assert shown["sizes"] == [12]
    assert shown["pressed"] == ["false", "false", "true"]


@needs_node
def test_picking_a_size_remembers_it_and_gives_it_to_the_grid():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.wireControls(s);
        s.sizeButtons[0].click();
        return { saved: localStorage.getItem("cl.thumb_size"),
          size: calls.filter((c) => c[0] === "grid.setSize").at(-1)[1],
                 pressed: s.sizeButtons.map((b) => b.getAttribute("aria-pressed")) };
        """,
    )
    assert shown["saved"] == "6" and shown["size"] == 6
    assert shown["pressed"] == ["true", "false", "false"]


@needs_node
def test_the_filters_button_opens_and_folds_the_filters_of_a_narrow_screen():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.wireControls(s);
        const button = root.querySelector("#filters-toggle");
        const folded = root.querySelector(".library-bar");
        button.click();
        const open = { data: folded.hasAttribute("data-open"),
          expanded: button.getAttribute("aria-expanded") };
        button.click();
        return { open, closed: { data: folded.hasAttribute("data-open"),
          expanded: button.getAttribute("aria-expanded") } };
        """,
    )
    assert shown["open"] == {"data": True, "expanded": "true"}
    assert shown["closed"] == {"data": False, "expanded": "false"}


@needs_node
def test_a_tab_button_shows_its_tab_and_the_arrow_home_and_end_keys_walk_the_tabs():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.wireControls(s);
        const buttons = root.querySelectorAll("[data-tab]");
        const press = (key) => {
          const event = new Event("keydown", { bubbles: true, cancelable: true });
          event.key = key;
          root.querySelector("#data-tabs").dispatchEvent(event);
          return event.defaultPrevented;
        };
        buttons[1].click();
        const clicked = { tab: s.tab, saved: localStorage.getItem("cl.data_tab_p1") };
        const right = { stopped: press("ArrowRight"), tab: s.tab,
          focus: document.activeElement === buttons[0] };
        const left = { stopped: press("ArrowLeft"), tab: s.tab,
          focus: document.activeElement === buttons[1] };
        const home = { stopped: press("Home"), tab: s.tab, focus: document.activeElement === buttons[0] };
        const end = { stopped: press("End"), tab: s.tab, focus: document.activeElement === buttons[1] };
        const other = { stopped: press("x"), tab: s.tab };
        return { clicked, right, left, end, home, other };
        """,
    )
    assert shown["clicked"] == {"tab": "tasks", "saved": "tasks"}
    assert shown["right"] == {"stopped": True, "tab": "images", "focus": True}
    assert shown["left"] == {"stopped": True, "tab": "tasks", "focus": True}
    assert shown["home"] == {"stopped": True, "tab": "images", "focus": True}
    assert shown["end"] == {"stopped": True, "tab": "tasks", "focus": True}
    assert shown["other"] == {"stopped": False, "tab": "tasks"}


@needs_node
def test_a_change_of_language_writes_the_texts_and_asks_every_part_of_the_page_to_refresh():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.paintLanguage(s);
        return { refreshed, label: s.inLabel.textContent,
          count: root.querySelector("#library-count").textContent };
        """,
    )
    assert shown["label"] == "ui.review.in_label"
    assert shown["count"] == "ui.data.count"
    assert shown["refreshed"] == [
        "curation",
        "taskPanel",
        "scopeBar",
        "imageSearch",
        "idsChip",
        "textSearch",
        "search",
        "filters",
        "reviewFilter",
        "legend",
        "learn",
        "referenceBar",
        "progress",
        "exportCard",
        "grid",
        "outlines",
    ]
