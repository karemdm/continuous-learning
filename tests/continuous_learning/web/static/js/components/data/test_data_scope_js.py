from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("components", "data", "data-scope.js")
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
s.reviewFilter = { setCounts: log("reviewFilter.setCounts") };
const lastScope = () => calls.filter((c) => c[0] === "grid.setScope").at(-1)[1];
""".replace("DATA_URL", DATA)


@needs_node
def test_cutting_the_list_to_ids_keeps_them_in_the_address_and_asks_the_grid():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.setIds(s, ["i1", "i2"], "red flower");
        return { ids: s.ids, text: s.idsText, hash: decodeURIComponent(location.hash), scope: lastScope(),
                 chip: calls.find((c) => c[0] === "idsChip.set"),
                   reset: calls.some((c) => c[0] === "textSearch.reset") };
        """,
    )
    assert shown["ids"] == ["i1", "i2"]
    assert shown["text"] == "red flower"
    assert "ids=i1,i2" in shown["hash"] and "text=red flower" in shown["hash"]
    assert shown["scope"]["ids"] == "i1,i2"
    assert shown["chip"] == ["idsChip.set", ["i1", "i2"], "red flower"]
    assert shown["reset"] is False


@needs_node
def test_a_region_of_a_link_shows_its_active_images_on_the_chip_and_a_deleted_one_clears_the_filter():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const regions = [{ id: "r1", name: "Garden", ids: ["i1", "i2", "i3"], excluded: ["i2"] }];
        globalThis.fetch = async () => ({ ok: true, status: 200, headers: new Headers(),
          json: async () => ({ layout: null, next: 2, regions }) });
        s.region = "r1";
        await mod.readRegionIds(s);
        const read = { ids: s.ids, region: s.region, chip: calls.find((c) => c[0] === "idsChip.set") };
        globalThis.fetch = async () => ({ ok: true, status: 200, headers: new Headers(),
          json: async () => ({ layout: null, next: 2, regions,
            selection: { id: "selection", ids: ["i4"], excluded: [] } }) });
        s.region = "selection";
        await mod.readRegionIds(s);
        const kept = calls.filter((c) => c[0] === "idsChip.set").at(-1);
        s.region = "r9";
        location.hash = "#/p/p1/data?region=r9";
        await mod.readRegionIds(s);
        const gone = { ids: s.ids, region: s.region, hash: location.hash, scope: lastScope() };
        return { read, kept, gone };
        """,
    )
    assert shown["read"] == {
        "ids": ["i1", "i3"],
        "region": "r1",
        "chip": ["idsChip.set", ["i1", "i3"], "", {"name": "Garden"}],
    }
    assert shown["kept"] == ["idsChip.set", ["i4"], "", {"name": None}]
    assert shown["gone"]["ids"] == [] and shown["gone"]["region"] == ""
    assert "region" not in shown["gone"]["hash"] and "region" not in shown["gone"]["scope"]


@needs_node
def test_clearing_the_ids_empties_the_search_box_and_takes_them_out_of_the_address():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.setIds(s, ["i1"], "red flower");
        mod.setIds(s, []);
        return { ids: s.ids, text: s.idsText, hash: location.hash, scope: lastScope(),
                 reset: calls.some((c) => c[0] === "textSearch.reset") };
        """,
    )
    assert shown["ids"] == [] and shown["text"] == ""
    assert "ids=" not in shown["hash"] and "text=" not in shown["hash"]
    assert "ids" not in shown["scope"]
    assert shown["reset"] is True


@needs_node
def test_the_file_name_search_goes_to_the_grid_and_a_blank_one_is_no_search():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.onSearch(s, "  rose ");
        const searched = { name: s.nameText, q: lastScope().q, hash: location.hash };
        mod.onSearch(s, "");
        return { searched, cleared: { name: s.nameText, q: lastScope().q ?? null, hash: location.hash } };
        """,
    )
    assert shown["searched"] == {"name": "  rose ", "q": "rose", "hash": "#/p/p1/data?q=rose"}
    assert shown["cleared"] == {"name": "", "q": None, "hash": "#/p/p1/data"}


@needs_node
def test_the_reference_toggle_is_remembered_and_asks_the_grid_for_the_reference_labels():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.onReferenceToggle(s, true);
        const on = { saved: localStorage.getItem("cl.show_reference"), flag: lastScope().show_reference };
        mod.onReferenceToggle(s, false);
        return { on, off: { saved: localStorage.getItem("cl.show_reference"),
          flag: lastScope().show_reference ?? null } };
        """,
    )
    assert shown["on"] == {"saved": "on", "flag": "true"}
    assert shown["off"] == {"saved": "off", "flag": None}


@needs_node
def test_choosing_a_tab_remembers_it_for_the_project_and_marks_its_button():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        mod.showTab(s, "tasks");
        const buttons = root.querySelectorAll("[data-tab]");
        return { tab: s.tab, saved: localStorage.getItem("cl.data_tab_p1"),
                 selected: buttons.map((b) => b.getAttribute("aria-selected")),
                 images: root.querySelector("#data-library").hidden,
                   tasks: root.querySelector("#data-tasks").hidden };
        """,
    )
    assert shown["tab"] == "tasks" and shown["saved"] == "tasks"
    assert shown["selected"] == ["false", "true"]


@needs_node
def test_showing_a_job_narrows_the_grid_and_the_selects_and_opens_the_images_tab_when_asked():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.tab = "tasks";
        mod.showScope(s, { task: 3, job: 5 }, true);
        await tick();
        const first = { scope: lastScope(), tab: s.tab, names: calls.map((c) => c[0]), urls: urls.slice() };
        const before = calls.length;
        mod.showScope(s, { task: 3, job: null }, false, false);
        const later = calls.slice(before).map((c) => c[0]);
        return { first, later, tab: s.tab };
        """,
    )
    first = shown["first"]
    assert first["scope"]["task"] == "3" and first["scope"]["job"] == "5"
    assert first["tab"] == "images"
    assert "taskPanel.setViewing" in first["names"] and "scopeBar.set" in first["names"]
    assert first["urls"] and "task=3" in first["urls"][0] and "job=5" in first["urls"][0]
    assert "scopeBar.set" not in shown["later"] and "grid.setScope" in shown["later"]


@needs_node
def test_a_deleted_task_leaves_the_scope_when_the_tasks_are_read_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        s.scope = { task: 3, job: null };
        s.scopeBar.setTasks = () => true;
        mod.onTasks(s, [{ id: 4, name: "T", labeled: 0 }]);
        await tick();
        return { scope: s.scope, tasks: s.tasks.length, known: s.tasksKnown, tab: s.tab };
        """,
    )
    assert shown["scope"] == {"task": None, "job": None}
    assert shown["tasks"] == 1 and shown["known"] is True
    assert shown["tab"] == "images"


@needs_node
def test_the_jobs_of_a_task_are_read_once_while_the_page_opens_and_anew_after():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const first = await mod.readJobsOnce(s, 2);  // the scope bar asks first
        const taken = await mod.readJobsOnce(s, 2);  // the Tasks panel takes the same answer
        const opening = urls.length;
        mod.onTasks(s, [{ id: 2, name: "T", labeled: 0 }]);
        await mod.readJobsOnce(s, 2);
        await mod.readJobsOnce(s, 2);
        return { same: first === taken, opening, after: urls.length - opening, url: urls[0] };
        """,
    )
    assert shown["same"] is True and shown["opening"] == 1
    assert shown["after"] == 2  # once the tasks are known, each read is new
    assert shown["url"].endswith("/api/projects/p1/tasks/2/jobs?type=classification")
