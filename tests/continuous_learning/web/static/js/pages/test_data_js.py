import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("pages", "data.js")
CURRENT = json.dumps(STATIC_DIR.joinpath("js", "shell", "current-project.js").as_uri())

SETUP = (
    "const CURRENT = "
    + CURRENT
    + """;
process.on("unhandledRejection", () => {});
const { currentProject, setCurrentProject } = await import(CURRENT);
const addListener = document.addEventListener.bind(document);
document.addEventListener = (type, fn, options) => {
  addListener(type, fn);
  options?.signal?.addEventListener("abort", () => document.removeEventListener(type, fn));
};
const calls = [];
const answers = {};
globalThis.fetch = async (path) => {
  calls.push(path);
  const answer = answers[path] ?? { status: 200, body: {} };
  return { ok: answer.status < 400, status: answer.status, headers: { get: () => null },
    json: async () => answer.body };
};
const make = (id) => {
  const root = document.createElement("div");
  for (const name of ["data-loading", "data-error-text", "data-error", "data-damaged"]) {
    const node = document.createElement("div");
    node.setAttribute("id", name);
    root.append(node);
  }
  root.querySelector("#data-error").hidden = true;
  setCurrentProject({ id, name: "Demo" });
  return root;
};
const settle = async () => { for (let i = 0; i < 6; i += 1) await tick(); };
"""
)


def run(body: str) -> object:
    return dom_run(MODULE, SETUP + body)


@needs_node
def test_the_page_reads_the_project_and_then_its_types_from_the_type_route():
    found = run("""
    answers["/api/projects/p1"] = { status: 200, body: { id: "p1", name: "Demo" } };
    answers["/api/projects/p1/types"] = { status: 200, body: { types: [{ id: "detection", classes: [] }] } };
    const stop = mod.showData(make("p1"), () => {});
    await settle();
    stop();
    return calls;
    """)
    assert found == ["/api/projects/p1", "/api/projects/p1/types", "/api/projects/p1/tasks?type=detection"]


@needs_node
def test_a_project_the_router_just_read_is_not_read_again():
    found = run("""
    answers["/api/projects/p1/types"] = { status: 200, body: { types: [{ id: "detection", classes: [] }] } };
    const stop = mod.showData(make("p1"), () => {}, { id: "p1", name: "Demo" });
    await settle();
    stop();
    return calls;
    """)
    assert found == ["/api/projects/p1/types", "/api/projects/p1/tasks?type=detection"]


@needs_node
def test_a_project_that_is_gone_is_forgotten_so_the_page_starts_again():
    found = run("""
    answers["/api/projects/p1"] = { status: 404, body: { code: "project_not_found" } };
    const restarts = [];
    const root = make("p1");
    mod.showData(root, () => restarts.push(currentProject()?.id ?? null));
    await settle();
    return [currentProject(), restarts, root.querySelector("#data-error").hidden];
    """)
    assert found == [None, [None], True]


@needs_node
def test_another_failure_shows_its_text_in_place_of_the_loading_shape():
    found = run("""
    answers["/api/projects/p1"] = { status: 500, body: { code: "unknown", detail: "It broke" } };
    const root = make("p1");
    mod.showData(root, () => {});
    await settle();
    return [root.querySelector("#data-loading").hidden, root.querySelector("#data-error").hidden,
      root.querySelector("#data-error-text").textContent];
    """)
    assert found == [True, False, "It broke"]


@needs_node
def test_the_page_starts_again_when_another_project_becomes_the_current_one_until_it_is_left():
    found = run("""
    answers["/api/projects/p1"] = { status: 500, body: {} };
    const restarts = [];
    const stop = mod.showData(make("p1"), () => restarts.push(1));
    setCurrentProject({ id: "p1", name: "Renamed" });
    const same = restarts.length;
    setCurrentProject({ id: "p2", name: "Other" });
    const other = restarts.length;
    stop();
    setCurrentProject({ id: "p3", name: "Later" });
    return [same, other, restarts.length];
    """)
    assert found == [0, 1, 1]


@needs_node
def test_a_damaged_tasks_file_is_named_instead_of_opening_the_library():
    found = run("""
    answers["/api/projects/p1"] = { status: 200, body: { id: "p1", name: "Demo" } };
    answers["/api/projects/p1/types"] = { status: 200, body: { types: [{ id: "detection", classes: [] }] } };
    answers["/api/projects/p1/tasks?type=detection"] = { status: 409,
      body: { code: "damaged_file", params: { file: "tasks.json" } } };
    const root = make("p1");
    const stop = mod.showData(root, () => {});
    await settle();
    stop();
    return {
      title: root.querySelector("#data-damaged h2")?.textContent ?? null,
      loading: root.querySelector("#data-loading").hidden,
      error: root.querySelector("#data-error").hidden,
    };
    """)
    assert found == {"title": "ui.damaged.title", "loading": True, "error": True}
