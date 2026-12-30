from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import JOB_LISTS_LAPSE, STATIC_DIR, needs_node

MODULE = ("components", "data", "data-open.js")
DATA = STATIC_DIR.joinpath("js", "components", "data").as_uri()

PAGE = (
    JOB_LISTS_LAPSE
    + """
const { createState } = await import("DATA_URL/data-state.js");
const calls = [];
const requests = [];
globalThis.CSS = { escape: (v) => String(v) };
globalThis.location = { hash: "#/p/p1/data" };
globalThis.history = { replaceState: (_a, _b, hash) => { location.hash = hash; } };
let jobs = [];
globalThis.fetch = async (url, init = {}) => {
  requests.push({ url: String(url), method: init.method ?? "GET" });
  const one = String(url).startsWith("/api/jobs/") ? String(url).slice("/api/jobs/".length) : null;
  const data = one ? jobs.find((job) => job.id === one) ?? {}
    : String(url).startsWith("/api/jobs") ? { jobs } : {};
  return { ok: true, status: 200, json: async () => data, headers: new Headers() };
};
const root = document.createElement("div");
for (const id of ["data-report", "data-busy", "data-search-input", "filters-chips", "filters-toggle",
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
globalThis.addEventListener = () => {};
const ended = (id, finished = new Date().toISOString()) => ({ id, kind: "import_images", state: "done",
  params: { source: "folder" }, result: { counts: { added: 2 } }, finished });
s.tasks = [];
s.tab = "tasks";
"""
)
PAGE = PAGE.replace("DATA_URL", DATA)


@needs_node
def test_data_opens_on_the_images_after_an_import():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        jobs = [ended("j1")];
        await mod.openPage(s);
        const first = s.tab;
        s.tab = "curation";
        await mod.openPage(s);
        return { first, again: s.tab, landed: localStorage.getItem("cl.landed_import_p1"),
                 report: s.shownReport?.report.jobId };
        """,
    )
    assert shown == {"first": "images", "again": "curation", "landed": "j1", "report": "j1"}


@needs_node
def test_a_tab_a_link_named_or_a_task_in_view_is_kept_after_an_import():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        jobs = [ended("j1")];
        s.tabRouted = true;
        await mod.openPage(s);
        const routed = s.tab;
        s.tabRouted = false;
        s.scope = { task: 3, job: null };
        s.tab = "tasks";
        jobs = [ended("j2")];
        await mod.openPage(s);
        return { routed, withTask: s.tab, landed: localStorage.getItem("cl.landed_import_p1") };
        """,
    )
    assert shown == {"routed": "tasks", "withTask": "tasks", "landed": "j2"}


@needs_node
def test_a_dismissed_import_shows_no_report_and_does_not_move_the_tab():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        localStorage.setItem("cl.dismissed_import_p1", "j1");
        jobs = [ended("j1")];
        await mod.openPage(s);
        return { tab: s.tab, report: s.shownReport, reads: asked("/labels/summary") };
        """,
    )
    assert shown == {"tab": "tasks", "report": None, "reads": True}


@needs_node
def test_an_import_of_days_ago_shows_no_report_when_the_page_opens():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        jobs = [ended("j1", "2026-01-01T00:00:00Z")];
        await mod.openPage(s);
        return { tab: s.tab, report: s.shownReport };
        """,
    )
    assert shown == {"tab": "tasks", "report": None}


@needs_node
def test_a_report_dismissed_in_another_project_does_not_hide_this_one_and_not_the_other_way_round():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        localStorage.setItem("cl.dismissed_import_p2", "j1");
        jobs = [ended("j1")];
        await mod.openPage(s);
        return { shown: s.shownReport !== null };
        """,
    )
    assert shown == {"shown": True}


@needs_node
def test_a_task_and_job_in_the_address_open_the_page_on_their_images_and_stay_in_it():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.scope = { task: 2, job: 3 };  // what the address named when the state was made
        globalThis.location = { hash: "#/p/p1/data" };
        globalThis.history = { replaceState: (_a, _b, hash) => { location.hash = hash; } };
        await mod.openPage(s);
        const setScope = calls.find((c) => c[0] === "grid.setScope");
        return { scope: setScope[1], viewing: calls.find((c) => c[0] === "taskPanel.setViewing")[1],
                 hash: location.hash, reloaded: calls.some((c) => c[0] === "grid.reload") };
        """,
    )
    assert shown["scope"]["task"] == "2" and shown["scope"]["job"] == "3"
    assert shown["viewing"] == {"task": 2, "job": 3}
    assert "task=2" in shown["hash"] and "job=3" in shown["hash"]
    assert shown["reloaded"] is False  # the scoped list is read once, not the whole project first


@needs_node
def test_data_shows_an_import_that_another_tab_finished():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        jobs = [ended("j1")];
        await mod.openPage(s);
        const reads = () => calls.filter((c) => c[0] === "taskPanel.reload").length;
        const before = reads();
        document.dispatchEvent(new CustomEvent("cl:queue"));
        await settle();
        const unchanged = reads();
        jobs = [ended("j2"), ended("j1")];
        document.dispatchEvent(new CustomEvent("cl:queue"));
        await settle();
        const after = reads();
        document.dispatchEvent(new CustomEvent("cl:queue"));
        await settle();
        return { unchanged: unchanged - before, after: after - before, again: reads() - after,
                 report: s.shownReport?.report.jobId };
        """,
    )
    assert shown == {"unchanged": 0, "after": 1, "again": 0, "report": "j2"}


@needs_node
def test_the_counts_are_read_once_more_only_when_a_write_was_made_after_the_page_opened():
    shown = dom_run(
        MODULE,
        PAGE.replace(
            "const settle =",
            "const timers = [];\nglobalThis.setTimeout = (fn) => timers.push(fn);\nconst settle =",
        )
        + """
        const { api } = await import("DATA_URL/../../shell/api.js");
        const reads = () => calls.filter((c) => c[0] === "taskPanel.reload").length;
        await mod.openPage(s);
        timers.splice(0).forEach((fn) => fn());
        const quiet = reads();
        await mod.openPage(s);
        await api("/api/projects/p1/labels", { method: "POST", body: {} });  // a save that lands late
        timers.splice(0).forEach((fn) => fn());
        return { quiet, written: reads() - quiet };
        """.replace("DATA_URL", DATA),
    )
    assert shown == {"quiet": 1, "written": 2}
