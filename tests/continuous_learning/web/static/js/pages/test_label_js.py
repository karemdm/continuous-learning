import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node

MODULE = ("pages", "label.js")
CURRENT = json.dumps(STATIC_DIR.joinpath("js", "shell", "current-project.js").as_uri())

SETUP = (
    "const CURRENT = "
    + CURRENT
    + """;
process.on("unhandledRejection", () => {});
globalThis.CSS = { escape: (text) => String(text) };
globalThis.location = { hash: "#/p/p1/label" };  // the screens read their place in the address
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
  const add = (parent, tag, name, className = "") => {
    const node = document.createElement(tag);
    if (name) node.setAttribute("id", name);
    if (className) node.className = className;
    parent.append(node);
    return node;
  };
  for (const name of ["label-splitter", "label-layout", "label-loading", "label-error-text",
    "label-instructions"]) add(root, "div", name);
  add(root, "button", "label-head-more").setAttribute("aria-expanded", "false");
  add(root, "div", "", "label-head");
  add(root, "div", "label-app");
  add(root, "div", "label-error").hidden = true;
  setCurrentProject({ id, name: "Demo" });
  return root;
};
const settle = async () => { for (let i = 0; i < 8; i += 1) await tick(); };
"""
)


def run(body: str) -> object:
    return dom_run(MODULE, SETUP + body)


@needs_node
def test_the_more_button_of_the_header_folds_and_unfolds_its_rows():
    found = run("""
    const root = make("p1");
    answers["/api/projects/p1"] = { status: 500, body: {} };
    mod.showLabel(root, () => {});
    const button = root.querySelector("#label-head-more");
    const parts = () => [root.querySelector(".label-head").dataset.head,
      root.querySelector("#label-app").dataset.head];
    button.click();
    const open = [button.getAttribute("aria-expanded"), parts()];
    button.click();
    return [open, [button.getAttribute("aria-expanded"), parts()]];
    """)
    assert found == [["true", ["open", "open"]], ["false", ["closed", "closed"]]]


@needs_node
def test_a_project_that_is_gone_is_forgotten_and_another_failure_is_shown_in_the_page():
    found = run("""
    answers["/api/projects/p1"] = { status: 404, body: { code: "project_not_found" } };
    const restarts = [];
    const stop = mod.showLabel(make("p1"), () => restarts.push(currentProject()?.id ?? null));
    await settle();
    stop();
    answers["/api/projects/p2"] = { status: 500, body: { code: "unknown", detail: "It broke" } };
    const root = make("p2");
    mod.showLabel(root, () => {});
    await settle();
    return [restarts, root.querySelector("#label-loading").hidden, root.querySelector("#label-error").hidden,
      root.querySelector("#label-error-text").textContent];
    """)
    assert found == [[None], True, False, "It broke"]


@needs_node
def test_the_placeholder_stays_while_the_project_is_read_and_goes_with_the_page():
    found = run("""
    let release = () => {};
    globalThis.fetch = () => new Promise((done) => { release = done; });
    const root = make("p1");
    const stop = mod.showLabel(root, () => {});
    await settle();
    const waiting = [root.querySelector("#label-loading").hidden, root.querySelector("#label-error").hidden];
    stop();
    release({ ok: false, status: 500, headers: { get: () => null }, json: async () => ({ detail: "late" }) });
    await settle();
    return [waiting, root.querySelector("#label-error").hidden];
    """)
    assert found == [[False, True], True]  # an answer that comes after the page was left draws nothing


@needs_node
def test_each_type_opens_its_own_workspace_after_the_project_and_its_types_are_read():
    found = run("""
    const opened = {};
    for (const type of ["classification", "detection", "segmentation"]) {
      calls.length = 0;
      answers["/api/projects/p1"] = { status: 200, body: { id: "p1", name: "Demo" } };
      answers["/api/projects/p1/types"] = { status: 200, body: { types: [{ id: type, classes: [] }] } };
      const stop = mod.showLabel(make("p1"), () => {});
      await settle();
      stop();
      opened[type] = calls.slice(0, 2).concat(calls.slice(2).map((path) => path.split("?")[0]));
    }
    return opened;
    """)
    assert all(list(found[kind][:2]) == ["/api/projects/p1", "/api/projects/p1/types"] for kind in found)
    assert found["detection"][-1] == "/api/projects/p1/types/detection/labels/summary"
    assert found["segmentation"][-1] == "/api/projects/p1/types/segmentation/labels/summary"
    # classification opens its own workspace: it reads nothing of the boxes or the masks
    assert not any(
        "/types/detection" in path or "/types/segmentation" in path for path in found["classification"]
    )
