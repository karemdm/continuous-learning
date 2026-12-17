from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "data", "data-chips.js")
DATA = STATIC_DIR.joinpath("js", "components", "data").as_uri()

PAGE = """
const { createState } = await import("DATA_URL/data-state.js");
const calls = [];
globalThis.CSS = { escape: (v) => String(v) };
globalThis.location = { hash: "#/p/p1/data" };
globalThis.history = { replaceState: (_a, _b, hash) => { location.hash = hash; } };
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({}), headers: new Headers() });
const root = document.createElement("div");
for (const id of ["filters-chips", "filters-toggle", "filters-count", "data-loading", "data-empty",
  "data-empty-trash",
  "data-tabs",
  "data-library", "data-tasks", "data-curation", "data-actions", "data-tab-tasks-count",
    "data-tab-images-count",
  "library-nomatch", "library-count", "select-all", "selection-count", "selection-bar", "selection-open",
  "selection-clear", "selection-remove", "selection-export", "selection-export-text", "selection-label",
  "selection-label-text", "selection-reserve", "selection-reserve-text", "selection-promote",
  "selection-promote-text", "selection-remove-text", "data-project", "drop-project", "data-type-hint"]) {
  const node = document.createElement(id === "filters-chips" ? "ul" : "div");
  node.id = id;
  root.append(node);
}
const classes = [{ id: "c1", name: "cat" }, { id: "c2", name: "dog" }];
const s = createState({ root, project: { id: "p1", name: "P", type: "classification", classes },
  signal: { aborted: false } });
s.classes = classes;
s.grid = { setScope: (q) => calls.push(["setScope", q]), reload: (f) => calls.push(["reload", f]),
  selectedImages: () => [] };
s.filters = { set: () => {}, announce: () => {} };
s.taskPanel = { setViewing: () => {} };
s.scopeBar = { element: document.createElement("div"), set: () => {}, setTasks: () => false };
s.reviewFilter = { setCounts: () => {}, set: () => {}, state: () => ({ segment: null, level: null }) };
s.tagFilter = { set: (chosen) => calls.push(["tagFilter", chosen]) };
s.tasks = [{ id: 7, name: "Task 7" }];
const chipsList = () => root.querySelector("#filters-chips");
const texts = () => chipsList().querySelectorAll(".class-chip-text").map((n) => n.textContent);
const removeButtons = () => root.querySelector("#filters-chips").querySelectorAll(".class-chip-remove");
""".replace("DATA_URL", DATA)


@needs_node
def test_each_filter_in_use_is_a_chip_beside_the_filters_button():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const none = mod.activeFilters(s).length;
        s.scope = { task: 7, job: null };
        s.filter = { kind: "class", classIds: ["c1", "c2"] };
        s.tags = { names: ["night"], mode: "any" };
        s.marks = { flagged: true, checked: null, issues: true, notes: false };
        const all = mod.activeFilters(s).map((chip) => chip.text);
        s.filter = { kind: "reference", classIds: [] };
        const reference = mod.activeFilters(s).map((chip) => chip.text);
        mod.paintActiveFilters(s);
        const list = root.querySelector("#filters-chips");
        return { none, all, reference, hidden: list.hidden, painted: texts(),
          label: list.getAttribute("aria-label") };
        """,
    )
    assert shown["none"] == 0
    assert shown["all"] == [
        "Task 7",
        "cat",
        "dog",
        "night",
        "ui.flags.filter_flagged",
        "ui.checks.chip",
    ]
    assert "ui.data.filter.reference" in shown["reference"]
    assert shown["hidden"] is False
    assert shown["painted"] == shown["reference"]
    assert shown["label"] == "ui.data.filters_active"


@needs_node
def test_the_segment_is_a_chip_only_on_a_phone():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.filter = { kind: "to_label", classIds: [] };
        const wide = mod.activeFilters(s).length;
        globalThis.matchMedia = () => ({ matches: true, addEventListener() {}, removeEventListener() {} });
        return [wide, mod.activeFilters(s).map((chip) => chip.text)];
        """,
    )
    assert shown == [0, ["ui.review.segment.to_label"]]


@needs_node
def test_the_x_of_a_chip_takes_only_that_filter_away_and_focus_returns_to_filters():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.filter = { kind: "class", classIds: ["c1", "c2"] };
        s.tags = { names: ["night", "day"], mode: "all" };
        mod.paintActiveFilters(s);
        const before = texts();
        removeButtons()[0].click();
        const afterClass = s.filter.classIds;
        const focused = document.activeElement.id;
        s.q("#filters-chips");
        const tagChip = mod.activeFilters(s).find((chip) => chip.text === "night");
        tagChip.remove();
        return { before, afterClass, focused, tags: s.tags,
          pushed: calls.find((c) => c[0] === "tagFilter")[1],
                 label: removeButtons()[0].getAttribute("aria-label") };
        """,
    )
    assert shown["before"] == ["cat", "dog", "night", "day"]
    assert shown["afterClass"] == ["c2"]
    assert shown["focused"] == "filters-toggle"
    assert shown["tags"] == {"names": ["day"], "mode": "all"}
    assert shown["pushed"] == shown["tags"]
    assert shown["label"] == "ui.filter.remove_class"
