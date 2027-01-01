from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "data", "data-import.js")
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
  "data-loading", "data-empty", "data-empty-trash", "data-trash",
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
const report = (extra = {}) => ({ jobId: "j9", state: "done", counts: { added: 3, duplicates: 0, refused: 0,
  ignored: 0 },
  known: true, refused: [], duplicates: [], ignored: [], labels: null, source: "upload", ...extra });
const run = (value) => ({ finished: Promise.resolve(value), cancel() {} });
""".replace("DATA_URL", DATA)


@needs_node
def test_the_data_page_reads_the_counts_of_the_segments_again_when_an_import_ends():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.follow(s, run(report()));
        const busy = root.querySelector("#data-project").textContent;
        await settle();
        return { busy, after: root.querySelector("#data-project").textContent,
                 summary: asked("/labels/summary"),
                 marks: asked("/marks"), names: calls.map((c) => c[0]), session: s.session };
        """,
    )
    # one line says an import runs (the progress card has its Cancel), and it goes when the import ends
    assert shown["busy"] == "ui.data.context.importing" and shown["after"] != shown["busy"]
    assert shown["summary"] is True
    assert shown["session"] is None
    for step in ("progress.hide", "taskPanel.reload", "grid.reload", "referenceBar.reload", "learn.refresh"):
        assert step in shown["names"]
    # the progress card stays until the numbers and the Learn button are read again
    assert shown["names"].index("progress.hide") > shown["names"].index("learn.refresh")


@needs_node
def test_an_import_that_adds_images_moves_to_the_images_tab_and_remembers_it_landed_there():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.tab = "tasks";
        mod.follow(s, run(report()));
        await settle();
        return { tab: s.tab, landed: localStorage.getItem("cl.landed_import_p1"),
                 shown: s.shownReport.report.jobId };
        """,
    )
    assert shown["tab"] == "images"
    assert shown["landed"] == "j9" and shown["shown"] == "j9"


@needs_node
def test_an_import_that_ended_after_the_person_left_changes_nothing():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.follow(s, run(null));
        await settle();
        return { busy: root.querySelector("#data-project").textContent, session: s.session !== null,
          names: calls.map((c) => c[0]) };
        """,
    )
    assert shown["busy"] == "ui.data.context.importing" and shown["session"] is True
    assert "grid.reload" not in shown["names"]


@needs_node
def test_starting_a_learning_closes_the_report_of_the_last_import_for_good():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.follow(s, run(report()));
        await settle();
        const before = root.querySelector("#data-report").children.length;
        mod.closeImportReport(s);
        mod.closeImportReport(s);  // nothing left to close: nothing happens
        return { before, after: root.querySelector("#data-report").children.length, shown: s.shownReport,
                 dismissed: localStorage.getItem("cl.dismissed_import_p1") };
        """,
    )
    assert shown["before"] == 1 and shown["after"] == 0 and shown["shown"] is None
    assert shown["dismissed"] == "j9"  # the next visit does not show it again
