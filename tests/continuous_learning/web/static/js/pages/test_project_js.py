import json
import re

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

from continuous_learning.core.errors import texts

MODULE = ("pages", "project.js")
CURRENT = json.dumps(STATIC_DIR.joinpath("js", "shell", "current-project.js").as_uri())
IDS = json.dumps(
    [
        "project-title", "project-context", "project-loading", "project-main", "next-step", "curation-link",
        "project-metrics", "project-tasks", "project-progress", "project-labels", "project-classes",
        "project-general", "project-edit", "project-facts", "project-types", "class-panel",
        "project-instructions", "project-checks", "project-danger", "project-delete", "project-error",
        "project-error-text",
    ]
)  # fmt: skip

SETUP = (
    "const CURRENT = "
    + CURRENT
    + ";\nconst IDS = "
    + IDS
    + """;
process.on("unhandledRejection", () => {});
globalThis.CSS = { escape: (text) => String(text) };
const { setCurrentProject } = await import(CURRENT);
const calls = [];
const answers = {};
const holds = {};
globalThis.fetch = async (path) => {
  calls.push(path);
  if (holds[path]) await holds[path];
  const answer = answers[path] ?? { status: 200, body: {} };
  return { ok: answer.status < 400, status: answer.status, headers: { get: () => null },
    json: async () => answer.body };
};
window.location = { hash: "#/p/p1/settings" };
window.history = { replaceState: (state, title, hash) => { window.location.hash = hash; } };
const TYPES = "/api/projects/p1/types";
const PROJECT = { id: "p1", name: "Demo", description: "", created: "2026-01-01T00:00:00Z",
  updated: "2026-01-02T00:00:00Z" };
answers["/api/projects/p1"] = { status: 200, body: PROJECT };
answers[TYPES] = { status: 200, body: { types: [{ id: "classification",
  classes: [{ id: "c1", name: "cat", color: "#ff0000" }] }] } };
const TYPE = TYPES + "/classification";
answers["/api/projects/p1/tasks?type=classification"] = { status: 200, body: { tasks: [] } };
answers["/api/types"] = { status: 200, body: { types: [] } };
answers[TYPE + "/labels/summary"] = {
  status: 200, body: { per_class: {}, teaching_per_class: {}, reference: { total: 0 } },
};
answers[TYPE + "/models"] = { status: 200, body: { models: [], current: null } };
answers["/api/jobs?project=p1"] = { status: 200, body: { jobs: [] } };
const make = () => {
  const root = document.createElement("div");
  for (const name of IDS) {
    const node = document.createElement("div");
    node.setAttribute("id", name);
    root.append(node);
  }
  for (const name of ["project-error", "project-general", "class-panel"]) {
    root.querySelector(`#${name}`).hidden = true;
  }
  document.body.append(root);
  return root;
};
const settle = async () => { for (let i = 0; i < 12; i += 1) await tick(); };
const q = (root, name) => root.querySelector(`#${name}`);
"""
)


def run(body: str) -> object:
    return dom_run(MODULE, SETUP + body)


@needs_node
def test_the_title_shows_the_known_name_at_once_and_a_failure_shows_its_text_instead():
    found = run("""
    setCurrentProject({ id: "p1", name: "Demo" });
    let release = () => {};
    holds["/api/projects/p1"] = new Promise((done) => { release = done; });
    const root = make();
    const shown = mod.showProject(root, "p1", "overview");
    await tick();
    const early = [q(root, "project-title").textContent, q(root, "project-error").hidden];
    release();
    await shown;
    answers["/api/projects/p9"] = { status: 404, body: { code: "project_not_found" } };
    const gone = make();
    await mod.showProject(gone, "p9", "overview");
    return [early, q(gone, "project-error").hidden, q(gone, "project-error-text").textContent.length > 0];
    """)
    assert found == [["Demo", True], False, True]


@needs_node
def test_settings_draws_the_classes_and_the_danger_zone_only_after_the_types():
    found = run("""
    const summary = TYPE + "/labels/summary";
    let release = () => {};
    holds[summary] = new Promise((done) => { release = done; });
    const root = make();
    mod.showProject(root, "p1", "settings");
    await settle();
    const waiting = [q(root, "project-danger").hidden, q(root, "class-panel").hidden];
    release();
    await settle();
    const context = q(root, "project-context").hidden;
    return [waiting, [q(root, "project-danger").hidden, q(root, "class-panel").hidden], context];
    """)
    assert found == [[True, True], [False, False], True]  # the breadcrumb names the project: no subtitle


@needs_node
def test_the_overview_has_no_classes_panel_and_keeps_the_page_in_place():
    found = run("""
    const root = make();
    await mod.showProject(root, "p1", "overview");
    await settle();
    return [q(root, "class-panel").hidden, q(root, "project-danger").hidden, root.dataset.section,
      q(root, "project-title").textContent, q(root, "project-context").hidden,
      q(root, "project-context").textContent.includes("ui.project.no_description")];
    """)
    assert found == [True, False, "overview", "Demo", False, False]  # no placeholder for no description


@needs_node
def test_the_overview_reads_the_types_once_and_the_project_only_when_it_was_not_just_read():
    found = run("""
    const root = make();
    await mod.showProject(root, "p1", "overview", PROJECT);
    await settle();
    const given = calls.filter((path) => path === TYPES || path === "/api/projects/p1");
    calls.length = 0;
    await mod.showProject(make(), "p1", "overview", null);
    await settle();
    return [given, calls.filter((path) => path === "/api/projects/p1")];
    """)
    assert found == [["/api/projects/p1/types"], ["/api/projects/p1"]]


@needs_node
def test_the_overview_has_the_line_that_points_to_curation_only_when_a_leak_is_found():
    found = run("""
    const findings = "/api/projects/p1/curation/findings";
    const lines = [];
    for (const leaks of [0, 3]) {
      answers[findings] = { status: 200, body: { ready: true, counts: { leaks } } };
      const root = make();
      await mod.showProject(root, "p1", "overview");
      await settle();
      lines.push([q(root, "curation-link").hidden, q(root, "curation-link").querySelectorAll("a").length]);
    }
    return lines;
    """)
    assert found == [[True, 0], [False, 1]]


@needs_node
def test_add_classes_of_the_overview_opens_settings_on_the_field_once():
    found = run("""
    window.location.hash = "#/p/p1/settings?focus=classes";
    const root = make();
    await mod.showProject(root, "p1", "settings");
    await settle();
    return [document.activeElement?.getAttribute("id") ?? null,
      window.location.hash.includes("focus=classes")];
    """)
    assert found == ["class-name", False]


def test_deleting_speaks_plainly_without_the_words_of_the_file_system():
    for language in ("en", "pt"):
        for key in ("ui.project.danger.body", "ui.project.delete_recover"):
            assert not re.search(r"folder|pasta|workspace", texts(language)[key], re.IGNORECASE), (
                language,
                key,
            )


@needs_node
def test_adding_a_type_tells_the_top_bar_so_its_switcher_lists_it():
    found = run("""
    answers["/api/types"] = { status: 200, body: { types: [{ id: "anomaly" }] } };
    answers["/api/projects/p1/types"].body.types.push({ id: "detection", classes: [] });
    const heard = [];
    document.addEventListener("cl:types", (event) => heard.push(event.detail.projectId));
    const root = make();
    await mod.showProject(root, "p1", "settings");
    await settle();
    root.querySelector(".type-offer .btn").click();
    await settle();
    return heard;
    """)
    assert found == ["p1"]
