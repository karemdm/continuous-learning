from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "current-project.js")

PAGE = """
const events = [];
document.addEventListener("cl:project", () => events.push("project"));
const urls = [];
let answer = () => ({ status: 200, body: { id: "p7", name: "Seven" } });
globalThis.fetch = async (url) => {
  urls.push(String(url));
  const { status, body } = answer();
  return { ok: status < 300, status, json: async () => body, headers: new Headers() };
};
"""


@needs_node
def test_choosing_a_project_remembers_only_its_id_and_tells_the_page():
    seen = dom_run(
        MODULE,
        PAGE
        + """
mod.setCurrentProject({ id: "p3", name: "Three", extra: "ignored" });
return {
  current: mod.currentProject(), stored: localStorage.getItem("cl.project"),
  last: mod.lastProjectId(), events,
};
""",
    )
    assert seen["current"] == {"id": "p3", "name": "Three"}
    assert seen["stored"] == "p3"
    assert seen["last"] == "p3"
    assert seen["events"] == ["project"]


@needs_node
def test_clearing_the_project_forgets_it():
    seen = dom_run(
        MODULE,
        PAGE
        + """
mod.setCurrentProject({ id: "p3", name: "Three" });
mod.setCurrentProject(null);
const kept2 = localStorage.getItem("cl.project");
return { current: mod.currentProject(), stored: kept2, last: mod.lastProjectId(), events };
""",
    )
    assert seen == {"current": None, "stored": "", "last": None, "events": ["project", "project"]}


@needs_node
def test_the_last_project_comes_from_the_browser_only_when_it_looks_like_an_id():
    seen = dom_run(
        MODULE,
        PAGE
        + """
localStorage.setItem("cl.project", "p0042");
const good = mod.lastProjectId();
localStorage.setItem("cl.project", "../etc");
const bad = mod.lastProjectId();
return { good, bad, current: mod.currentProject() };
""",
    )
    assert seen == {"good": "p0042", "bad": None, "current": None}


@needs_node
def test_a_section_address_follows_the_current_project_or_falls_back_to_projects():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const none = mod.sectionHref("data");
mod.setCurrentProject({ id: "p0001", name: "One" });
return {
  none, data: mod.sectionHref("data"), task: mod.sectionHref("label", 4),
  job: mod.sectionHref("label", 4, 9, { reserve: "1" }),
};
""",
    )
    assert seen["none"] == "#/projects"
    assert seen["data"] == "#/p/p0001/data"
    assert seen["task"] == "#/p/p0001/label/4"
    assert seen["job"] == "#/p/p0001/label/4/9?reserve=1"


@needs_node
def test_opening_a_project_reads_it_once_and_skips_the_request_when_it_is_current():
    seen = dom_run(
        MODULE,
        PAGE
        + """
const first = await mod.openProject("p7");
const again = await mod.openProject("p7");
return { first, again, urls, current: mod.currentProject(), events };
""",
    )
    assert seen["first"] == {"found": True, "error": None, "project": {"id": "p7", "name": "Seven"}}
    assert seen["again"] == {"found": True, "error": None, "project": None}  # the page reads it when needed
    assert seen["urls"] == ["/api/projects/p7"]
    assert seen["current"] == {"id": "p7", "name": "Seven"}
    assert seen["events"] == ["project"]


@needs_node
def test_a_missing_project_is_not_found_and_the_remembered_id_is_forgotten():
    seen = dom_run(
        MODULE,
        PAGE
        + """
localStorage.setItem("cl.project", "p9");
answer = () => ({ status: 404, body: { code: "project_not_found", params: {}, detail: "gone" } });
const gone = await mod.openProject("p9");
const kept1 = localStorage.getItem("cl.project");
localStorage.setItem("cl.project", "p1");
const other = await mod.openProject("p9");
return { gone, stored: kept1, other, kept: localStorage.getItem("cl.project") };
""",
    )
    assert seen["gone"] == {"found": False, "error": None, "project": None}
    assert seen["stored"] == ""
    assert seen["other"] == {"found": False, "error": None, "project": None}
    assert seen["kept"] == "p1"


@needs_node
def test_another_failure_keeps_the_choice_and_hands_back_the_error():
    seen = dom_run(
        MODULE,
        PAGE
        + """
answer = () => ({ status: 503, body: { code: "busy", params: {}, detail: "busy" } });
const result = await mod.openProject("p7");
return { found: result.found, status: result.error.status, current: mod.currentProject() };
""",
    )
    assert seen == {"found": False, "status": 503, "current": None}
