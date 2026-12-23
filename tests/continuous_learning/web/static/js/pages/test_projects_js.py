import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


def test_the_projects_list_is_a_table_with_search_sort_and_a_remembered_view(client):
    page = client.get("/").text
    assert 'id="project-rows"' in page and 'id="projects-search"' in page and 'id="projects-sort"' in page
    sortable = re.findall(r'<th scope="col"[^>]* data-sort="(\w+)" aria-sort="none"><button', page)
    assert sortable == ["name", "type", "classes", "images", "labeled", "updated"]
    assert re.findall(r'data-view="(\w+)"', page) == ["list", "tiles"]
    headers = re.findall(r'<span data-i18n="ui\.projects\.col\.(\w+)"', page)
    assert headers == ["name", "type", "classes", "images", "labeled", "updated"]
    script = read_static("js", "pages", "projects.js")
    assert 'readSetting("projects_view"' in script and 'writeSetting("projects_view"' in script
    assert all(f"{key}:" in script for key in ("name", "type", "classes", "images", "labeled", "updated"))


def test_a_new_project_opens_after_it_is_created():
    # the dialog closed on the list, so the person had to find and open the new project
    script = read_static("js", "pages", "projects.js")
    create = script[script.index("const create = () =>") : script.index('root.querySelector("#new-project")')]
    assert "openProject(project.id);" in create and "refresh(project.id)" not in create
    edit = 'editProjectDialog(project, "name", (saved) => refresh(saved.id), () => refresh(null))'
    assert f"edit: (project) => {edit}" in script  # a project gone meanwhile: the list is read again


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
    script = read_static("js", "pages", "projects.js")
    assert 'readSetting("projects_type"' in script and 'writeSetting("projects_type"' in script


def test_the_buttons_of_the_head_wait_for_the_list_so_a_click_never_lands_on_one_that_moves(client):
    page = client.get("/").text
    assert re.search(r'class="page-head-buttons" id="projects-buttons" hidden', page)
    script = read_static("js", "pages", "projects.js")
    assert script.count('#projects-buttons").hidden = false') == 2  # with the list and with the error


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
await new Promise((done) => setTimeout(done, 200));
const projectState = entries[1].state;
at = 0;  // Back
mod.restoreScroll(page());
return { freshScroll, kept: entries[0].state, projectState, restored: scrolled };
""",
    )
    assert seen["freshScroll"] == 0 and seen["restored"] == [759]  # a new visit starts on top
    assert seen["kept"] == {"projectsScroll": 759} and seen["projectState"] is None


def test_the_search_and_the_sort_of_the_list_are_kept_for_the_tab():
    script = read_static("js", "pages", "projects.js")
    assert 'search.value = readSessionValue("projects_query")' in script
    assert 'writeSessionValue("projects_query", search.value)' in script
    # a new visit starts with the newest first: a sort chosen once never stays marked on later visits
    assert (
        'readSessionValue("projects_sort", "updated")' in script
        and 'readSessionValue("projects_dir")' in script
    )
    assert 'Setting("projects_sort"' not in script and 'Setting("projects_dir"' not in script


def test_a_search_shows_how_many_projects_match_and_the_empty_result_can_be_cleared(client):
    page = client.get("/").text
    assert 'id="projects-clear-search"' in page and 'id="projects-no-match-text"' in page
    script = read_static("js", "pages", "projects.js")
    assert 't("ui.projects.count_found", { count: projects.length, shown: shown.length })' in script
    clear = script[script.index('"#projects-clear-search"') :]
    assert 'writeSessionValue("projects_query", "")' in clear and "search.focus()" in clear
