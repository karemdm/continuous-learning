# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run, template_script
from tests.continuous_learning.web.page_helpers import needs_node, node_json
from tests.continuous_learning.web.project_dialogs_stub import PROJECT_DIALOGS_STUB

MODULE = ("pages", "projects.js")

PAGE = (
    PROJECT_DIALOGS_STUB
    + template_script("view-projects")
    + """
const store = new Map();
globalThis.sessionStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
};
window.location = { hash: "#/" };
window.history = { state: null, replaceState() {} };
window.scrollTo = () => {};
window.addEventListener = () => {};
window.removeEventListener = () => {};
const card = (id, name, types, updated) => ({ id, name, description: "", updated, images: 10, references: 0,
  type_list: types.map((type) => ({ id: type, classes: [], labeled: 0 })) });
answers["/api/project-cards"] = { damaged: [], projects: [
  card("p0001", "Cracks", ["classification"], "2026-12-01"),
  card("p0002", "Boards", ["detection", "segmentation"], "2026-12-02"),
  card("p0003", "Chips", ["detection"], "2026-12-03")] };
answers["/api/trash"] = { projects: [] };
answers["/api/jobs"] = { jobs: [] };
const page = async () => {
  const root = fromTemplate();
  document.body.append(root);
  await mod.showProjects(root);
  return root;
};
const ids = (root) => root.querySelectorAll("#project-rows tr").map((row) => row.dataset.project);
const find = (root, text) => {
  const search = root.querySelector("#projects-search");
  search.value = text;
  search.dispatchEvent(new Event("input"));
};
"""
)


def run(body: str) -> object:
    return dom_run(MODULE, PAGE + body)


@needs_node
def test_the_list_is_a_table_newest_first_that_sorts_by_each_column_both_ways():
    shown = run("""
    const root = await page();
    const heads = root.querySelectorAll("th[data-sort]");
    const sorts = () => heads.map((th) => th.getAttribute("aria-sort"));
    const first = [ids(root), heads.map((th) => th.dataset.sort), sorts()];
    heads[0].querySelector("button").click();
    const byName = [ids(root), sorts()[0]];
    heads[0].querySelector("button").click();
    return { first, byName, reversed: [ids(root), sorts()[0]], count: root.querySelector("#projects-count").textContent };
    """)
    assert shown["first"] == [
        ["p0003", "p0002", "p0001"],
        ["name", "type", "classes", "images", "labeled", "updated"],
        ["none", "none", "none", "none", "none", "descending"],
    ]
    assert shown["byName"] == [["p0002", "p0003", "p0001"], "ascending"]
    assert shown["reversed"] == [["p0001", "p0003", "p0002"], "descending"]
    assert shown["count"] == "ui.projects.count"


@needs_node
def test_the_view_and_the_type_chosen_are_remembered_for_the_next_visit():
    shown = run("""
    const root = await page();
    const chips = root.querySelectorAll("#projects-types .chip").map((chip) => chip.dataset.type ?? "");
    root.querySelector("#projects-types [data-type=detection]").click();
    const detection = ids(root);
    root.querySelector("#projects-view [data-view=tiles]").click();
    const again = await page();
    const pressed = again.querySelectorAll("#projects-view button").map((b) => [b.dataset.view, b.getAttribute("aria-pressed")]);
    return { chips, detection, tiles: again.querySelector("#project-grid").children.map((c) => c.dataset.project),
      table: again.querySelector("#project-table-frame").hidden, pressed };
    """)
    assert shown["chips"] == ["", "classification", "detection", "segmentation"]
    assert shown["detection"] == ["p0003", "p0002"]
    assert shown["tiles"] == ["p0003", "p0002"] and shown["table"] is True
    assert shown["pressed"] == [["list", "false"], ["tiles", "true"]]


@needs_node
def test_the_search_finds_a_project_by_its_id_and_the_type_chips_count_and_keep_one_type():
    names = "visibleProjects, typeCounts"
    expression = """(() => {
  const project = (id, name, types) => ({ id, name, description: "", updated: "2026-12-0" + id.slice(-1), typeList: types.map((type) => ({ id: type })) });
  const all = [project("p0001", "Cracks", ["classification"]), project("p0002", "Boards", ["detection", "segmentation"]), project("p0003", "Chips", ["detection"])];
  const accented = [project("p0004", "Classificação", ["classification"])];
  const ids = (list) => list.map((item) => item.id);
  return {
    counts: typeCounts(all),
    detection: ids(visibleProjects(all, "", "name", "detection")),
    every: ids(visibleProjects(all, "", "name", "")),
    byId: ids(visibleProjects(all, "p0003", "name")),
    newest: ids(visibleProjects(all, "", "updated")),
    oldest: ids(visibleProjects(all, "", "updated", "", false)),
    zToA: ids(visibleProjects(all, "", "name", "", true)),
    byType: ids(visibleProjects(all, "", "type")),
    both: ids(visibleProjects(all, "boa", "name", "segmentation")),
    accents: [ids(visibleProjects(accented, "CLASSIFICACAO", "name")), ids(visibleProjects(accented, "  Ação ", "name"))],
  };
})()"""  # noqa: E501 (JavaScript lines)
    result = node_json(("pages", "projects.js"), names, expression)
    assert result["counts"] == [["classification", 1], ["detection", 2], ["segmentation", 1]]
    assert result["detection"] == ["p0002", "p0003"] and result["every"] == ["p0002", "p0003", "p0001"]
    assert result["byId"] == ["p0003"] and result["both"] == ["p0002"]
    assert result["accents"] == [["p0004"], ["p0004"]]  # an accent typed or not finds the same project
    assert result["newest"] == ["p0003", "p0002", "p0001"] and result["oldest"] == ["p0001", "p0002", "p0003"]
    assert result["zToA"] == ["p0001", "p0003", "p0002"] and result["byType"] == ["p0001", "p0003", "p0002"]


@needs_node
def test_the_buttons_of_the_head_wait_for_the_list_or_its_error_so_a_click_never_lands_on_one_that_moves():
    shown = run("""
    let release = () => {};
    const holds = new Promise((done) => { release = done; });
    const slow = globalThis.fetch;
    globalThis.fetch = async (url, init) => (String(url) === "/api/project-cards" ? holds.then(() => slow(url, init)) : slow(url, init));
    const root = fromTemplate();
    document.body.append(root);
    const done = mod.showProjects(root);
    await tick();
    const early = root.querySelector("#projects-buttons").hidden;
    release();
    await done;
    const listed = root.querySelector("#projects-buttons").hidden;
    answers["/api/project-cards"] = undefined;
    globalThis.fetch = async () => ({ ok: false, status: 500, json: async () => ({ code: "unknown", detail: "It broke" }), headers: new Headers() });
    const failed = fromTemplate();
    document.body.append(failed);
    await mod.showProjects(failed);
    return [early, listed, failed.querySelector("#projects-buttons").hidden, failed.querySelector("#projects-error").hidden,
      failed.querySelector("#projects-error-text").textContent];
    """)
    assert shown == [True, False, False, False, "It broke"]


@needs_node
def test_back_to_the_list_finds_its_scroll_and_a_new_visit_starts_on_top():
    seen = dom_run(
        ("pages", "projects.js"),
        """
const entries = [{ state: null }];
let at = 0;
globalThis.history = {
  get state() { return entries[at].state; },
  replaceState: (state) => { entries[at].state = state; },
};
const scrolled = [];
globalThis.scrollY = 0;
globalThis.scrollTo = (x, y) => scrolled.push(y);
const listeners = {};
globalThis.addEventListener = (name, fn) => { listeners[name] = fn; };
globalThis.removeEventListener = (name) => { delete listeners[name]; };
const page = () => { const root = document.createElement("div"); document.body.append(root); return root; };
const first = page();
mod.restoreScroll(first);
const freshScroll = scrolled.length;
globalThis.scrollY = 759;
first.click();  // a row opens a project: the place is kept at once
entries.push({ state: null }); at = 1;  // the project page
first.remove();
listeners.scroll();
const until = Date.now() + 5000;
while (listeners.scroll && Date.now() < until) await tick();  // the save runs once the list is gone
const projectState = entries[1].state;
at = 0;  // Back
mod.restoreScroll(page());
return { freshScroll, kept: entries[0].state, projectState, restored: scrolled };
""",
    )
    assert seen["freshScroll"] == 0 and seen["restored"] == [759]  # a new visit starts on top
    assert seen["kept"] == {"projectsScroll": 759} and seen["projectState"] is None


@needs_node
def test_the_search_and_the_sort_of_the_list_are_kept_for_the_tab_and_a_new_visit_starts_newest_first():
    shown = run("""
    const root = await page();
    find(root, "chips");
    const select = root.querySelector("#projects-sort");
    select.value = "name";
    select.dispatchEvent(new Event("change"));
    const again = await page();
    const heads = (node) => node.querySelectorAll("th[data-sort]").map((th) => th.getAttribute("aria-sort"));
    const kept = [again.querySelector("#projects-search").value, ids(again), heads(again)[0]];
    const saved = [localStorage.getItem("cl.projects_sort"), localStorage.getItem("cl.projects_dir")];
    store.clear();  // a new tab
    const fresh = await page();
    return { kept, saved, fresh: [fresh.querySelector("#projects-search").value, ids(fresh), heads(fresh)[5]] };
    """)
    assert shown["kept"] == ["chips", ["p0003"], "ascending"]
    assert shown["saved"] == [None, None]  # a sort chosen once never stays marked on later visits
    assert shown["fresh"] == ["", ["p0003", "p0002", "p0001"], "descending"]


@needs_node
def test_a_search_shows_how_many_projects_match_and_the_empty_result_can_be_cleared():
    shown = run("""
    const root = await page();
    find(root, "boa");
    const some = [root.querySelector("#projects-count").textContent, ids(root), root.querySelector("#projects-no-match").hidden];
    find(root, "nothing like it");
    const none = [root.querySelector("#projects-no-match").hidden, root.querySelector("#projects-no-match-text").textContent,
      root.querySelector("#project-table-frame").hidden];
    root.querySelector("#projects-clear-search").click();
    return { some, none, cleared: [root.querySelector("#projects-search").value, ids(root).length,
      document.activeElement === root.querySelector("#projects-search"), store.get("cl.projects_query") ?? ""] };
    """)
    assert shown["some"] == ["ui.projects.count_found", ["p0002"], True]
    assert shown["none"] == [False, "ui.projects.no_match", True]
    assert shown["cleared"] == ["", 3, True, ""]


@needs_node
def test_a_new_project_opens_after_it_is_created_without_reading_the_list_again():
    shown = run("""
    const root = await page();
    const reads = () => requests.filter(([method, url]) => method === "GET" && url === "/api/project-cards").length;
    const before = reads();
    root.querySelector("#new-project").click();
    await tick();
    const dialog = document.querySelector("dialog");
    const name = dialog.querySelector("#np-name");
    name.value = "Fresh";
    name.dispatchEvent(new Event("input"));
    const box = dialog.querySelector('input[name="np-type"]');
    box.checked = true;
    box.dispatchEvent(new Event("change", { bubbles: true }));
    dialog.querySelector(".dialog-foot .btn-primary").click();
    for (let i = 0; i < 20; i += 1) await tick();
    return { hash: window.location.hash, reads: reads() - before, posted: requests.filter(([method]) => method === "POST").length };
    """)
    assert shown == {"hash": "#/p/p2/overview", "reads": 0, "posted": 1}


EDIT = """
const root = await page();
const reads = () => requests.filter(([method, url]) => method === "GET" && url === "/api/project-cards").length;
const before = reads();
const row = () => root.querySelector('[data-project="p0001"]');
row().querySelectorAll('[role="menuitem"]').find((item) => item.textContent === "ui.project.edit").click();
await tick();
const name = document.querySelector("dialog #ep-name");
name.value = "Renamed";
name.dispatchEvent(new Event("input"));
const fetched = globalThis.fetch;
globalThis.fetch = async (url, init = {}) => (init.method === "PATCH" ? PATCHED : fetched(url, init));
document.querySelector("dialog .dialog-foot .btn-primary").click();
for (let i = 0; i < 20; i += 1) await tick();
"""


@needs_node
def test_a_renamed_project_is_read_again_and_shown_as_new_in_the_list():
    shown = run(
        'const PATCHED = { ok: true, status: 200, headers: new Headers(), json: async () => ({ id: "p0001" }) };'
        + EDIT
        + 'return [reads() - before, row().className.includes("is-new")];'
    )
    assert shown == [1, True]


@needs_node
def test_a_project_deleted_in_another_tab_is_gone_from_the_list_once_its_edit_dialog_says_so():
    shown = run(
        "const PATCHED = { ok: false, status: 404, headers: new Headers(), json: async () => ({ code: 'project_not_found' }) };"
        + EDIT
        + "return reads() - before;"
    )
    assert shown == 1
