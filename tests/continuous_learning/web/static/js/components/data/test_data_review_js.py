from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "data", "data-review.js")
DATA = STATIC_DIR.joinpath("js", "components", "data").as_uri()
SHELL = STATIC_DIR.joinpath("js", "shell").as_uri()

PAGE = """
const { createState } = await import("DATA_URL/data-state.js");
const filters = await import("SHELL_URL/image-filter.js");
const calls = [];
const urls = [];
const log = (name) => (...args) => { calls.push([name, ...args]); };
globalThis.CSS = { escape: (v) => String(v) };
globalThis.location = { hash: "#/p/p1/data" };
globalThis.history = {
  replaceState: (_a, _b, hash) => { location.hash = hash; },
  pushState: (_a, _b, hash) => { location.hash = hash; },
};
let summary = { suggestions: { likely: 2, uncertain: 1 }, status: { labeled: 3 } };
globalThis.fetch = async (url) => {
  urls.push(String(url));
  return { ok: summary !== null, status: summary ? 200 : 500, json: async () => summary ?? {},
    headers: new Headers() };
};
localStorage.setItem("cl.project", "p1");
const root = document.createElement("div");
for (const id of ["data-loading", "data-empty", "data-empty-trash", "data-trash",
"data-tabs", "data-library", "data-tasks", "data-curation", "data-map",
  "data-actions", "data-tab-tasks-count", "data-tab-images-count", "library-nomatch", "library-count",
  "select-all", "selection-count", "selection-bar", "selection-view", "selection-open",
  "selection-clear", "selection-remove",
  "selection-export", "selection-label", "selection-reserve",
  "selection-reserve-text", "selection-promote", "selection-promote-text",   "data-project",
  "drop-project", "data-type-hint", "filters-count", "filters-chips", "filters-toggle"]) {
  const node = document.createElement("div");
  node.id = id;
  root.append(node);
}
for (const tab of ["images", "tasks"]) {
  const button = document.createElement("button");
  button.setAttribute("data-tab", tab);
  root.append(button);
}
const project = { id: "p1", name: "Flowers", type: "classification", classes: [] };
const s = createState({ root, project, signal: liveSignal() });
s.info = { total: 4, loaded: 4, selected: 0, hasMore: false, loading: false, failed: false };
s.grid = { setScope: log("grid.setScope"), selectedImages: () => [] };
s.idsChip = { set: log("idsChip.set") };
s.textSearch = { reset: log("textSearch.reset") };
s.taskPanel = { setViewing: log("taskPanel.setViewing") };
s.scopeBar = { element: document.createElement("div"), set: log("scopeBar.set"), setTasks: () => false };
s.classes = [{ id: "c1" }, { id: "c2" }];
s.reviewFilter = {
  setCounts: log("reviewFilter.setCounts"),
  setModel: log("reviewFilter.setModel"),
  set: log("reviewFilter.set"),
  state: () => ({ segment: "review", level: "likely", includeReference: false }),
};
s.grid.reload = log("grid.reload");
s.filters = { set: log("filters.set"), announce: log("filters.announce") };
s.learn = { button: document.createElement("div") };
const lastScope = () => calls.filter((c) => c[0] === "grid.setScope").at(-1)[1];
""".replace("DATA_URL", DATA).replace("SHELL_URL", SHELL)


@needs_node
def test_reading_the_review_shows_the_counts_of_the_scope_and_keeps_them_when_it_fails():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.scope = { task: 3, job: null };
        s.currentModel = 2;
        await mod.readReview(s);
        const first = { review: s.review, url: urls[0],
          counts: calls.find((c) => c[0] === "reviewFilter.setCounts") };
        summary = null;
        document.dispatchEvent(new CustomEvent("cl:queue"));  // the API forgets the summary it kept
        await mod.readReview(s);
        return { first, kept: s.review,
          counts: calls.filter((c) => c[0] === "reviewFilter.setCounts").length };
        """,
    )
    first = shown["first"]
    assert "/labels/summary" in first["url"] and "task=3" in first["url"]
    assert first["review"] == {"likely": 2, "uncertain": 1, "status": {"labeled": 3}}
    assert first["counts"][2] == 2
    assert shown["kept"] == first["review"] and shown["counts"] == 1


@needs_node
def test_a_segment_of_the_review_filters_the_grid_and_keeps_the_classes_chosen():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.filter = { kind: "class", classIds: ["c2"] };
        mod.applyReview(s, { segment: "review", level: "likely", includeReference: true });
        const review = { filter: s.filter, hash: location.hash,
          reload: calls.find((c) => c[0] === "grid.reload") };
        mod.applyReview(s, { segment: "labeled", status: "accepted", level: null });
        const status = s.filter;
        mod.applyReview(s, { segment: null, level: null });
        return { review, status, all: s.filter };
        """,
    )
    review = shown["review"]
    assert review["filter"] == {
        "kind": "review",
        "classIds": ["c2"],
        "level": "likely",
        "includeReference": True,
    }
    assert "segment=review" in review["hash"] and "class=c2" in review["hash"]
    assert review["reload"][1] == review["filter"]
    assert shown["status"] == {"kind": "status", "classIds": ["c2"], "status": ["accepted"]}
    assert shown["all"] == {"kind": "class", "classIds": ["c2"]}


@needs_node
def test_showing_all_classes_keeps_the_segment_and_empties_the_class_list():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.filter = { kind: "review", classIds: ["c1"], level: null, includeReference: false };
        mod.showAllClasses(s);
        const kept = { kind: s.filter.kind, ids: s.filter.classIds, hash: location.hash };
        s.filter = { kind: "class", classIds: ["c1"] };
        mod.showAllClasses(s);
        return { kept, plain: s.filter };
        """,
    )
    assert shown["kept"]["kind"] == "review" and shown["kept"]["ids"] == []
    assert "class=" not in shown["kept"]["hash"]
    assert shown["plain"] == {"kind": "all", "classIds": []}


@needs_node
def test_a_filter_that_is_not_a_segment_clears_the_review_filter_and_a_segment_keeps_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.onFilterChange(s, { kind: "review", classIds: [] });
        const kept = calls.filter((c) => c[0] === "reviewFilter.set").length;
        mod.onFilterChange(s, { kind: "class", classIds: ["c1"] });
        const cleared = calls.filter((c) => c[0] === "reviewFilter.set").map((c) => c[1]);
        return { kept, cleared, filter: s.filter,
          reloads: calls.filter((c) => c[0] === "grid.reload").length };
        """,
    )
    assert shown["kept"] == 0
    assert shown["cleared"] == [{"segment": None, "level": None}]
    assert shown["filter"] == {"kind": "class", "classIds": ["c1"]}
    assert shown["reloads"] == 2


@needs_node
def test_the_model_state_picks_the_current_model_or_the_first_and_tells_the_filter_if_one_exists():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.onModelState(s, { current: 4, models: [{ number: 1 }] });
        const current = s.currentModel;
        mod.onModelState(s, { current: null, models: [{ number: 7 }, { number: 8 }] });
        const first = s.currentModel;
        mod.onModelState(s, { current: null, models: [] });
        return { current, first, none: s.currentModel,
                 flags: calls.filter((c) => c[0] === "reviewFilter.setModel").map((c) => c[1]) };
        """,
    )
    assert (shown["current"], shown["first"], shown["none"]) == (4, 7, None)
    assert shown["flags"] == [True, True, False]


@needs_node
def test_opening_the_same_view_in_label_asks_for_the_segment_and_goes_there_with_the_classes():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.scope = { task: 3, job: 5 };
        s.filter = { kind: "review", classIds: ["c2"], level: "likely", includeReference: false };
        mod.openInLabel(s);
        const asked = filters.takeRequestedReview("p1");
        const again = filters.takeRequestedReview("p1");
        s.reviewFilter.state = () => ({ segment: null, level: null, includeReference: false });
        mod.openInLabel(s);
        return { hash: location.hash, asked, again, everything: filters.takeRequestedReview("p1") };
        """,
    )
    assert shown["hash"].startswith("#/p/p1/label/3/5") and "class=c2" in shown["hash"]
    assert shown["asked"] == {"segment": "review", "level": "likely", "includeReference": False}
    assert shown["again"] is None
    # Show everything opens every image in Label, not an empty list of suggestions
    assert shown["everything"] == {"segment": None, "level": None, "includeReference": False}


@needs_node
def test_choosing_a_class_counts_the_flag_and_check_chips_for_that_class_only():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.onFilterChange(s, { kind: "class", classIds: ["c1", "c 2"] });
        await tick();
        mod.showFilter(s);
        await tick();
        return urls.filter((url) => url.includes("/marks"));
        """,
    )
    assert shown == [
        "/api/projects/p1/types/classification/marks?class_id=c1&class_id=c%202",
        "/api/projects/p1/types/classification/marks?class_id=c1&class_id=c%202",
    ]


@needs_node
def test_refreshing_after_an_action_reads_the_tasks_the_chips_and_the_counts_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.taskPanel.reload = log("taskPanel.reload");
        s.referenceBar = { reload: log("referenceBar.reload") };
        s.learn.refresh = log("learn.refresh");
        s.outlines = { forget: log("outlines.forget") };
        mod.refreshData(s);
        await tick();
        const full = calls.map((c) => c[0]);
        calls.length = 0;
        mod.refreshData(s, false);
        await tick();
        const kept = calls.map((c) => c[0]);
        calls.length = 0;
        mod.onLearned(s);
        return { full, kept, learned: calls.map((c) => c[0]), urls };
        """,
    )
    steps = (
        "grid.reload",
        "taskPanel.reload",
        "reviewFilter.setCounts",
        "referenceBar.reload",
        "learn.refresh",
    )
    for step in steps:
        assert step in shown["full"]
    assert "outlines.forget" in shown["full"]  # suggestions written by a job keep the counts of the image
    assert "grid.reload" not in shown["kept"] and "outlines.forget" not in shown["kept"]
    assert shown["learned"][:2] == ["outlines.forget", "grid.reload"]
    assert "taskPanel.reload" in shown["kept"]
    assert any("/marks" in url for url in shown["urls"])
