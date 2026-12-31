from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "damaged-project.js")

SETUP = """
const calls = [];
let respond = () => ({ status: 200, body: {} });
globalThis.fetch = async (path, init = {}) => {
  calls.push(path);
  const out = respond(path, init);
  const headers = { get: () => null };
  return { status: out.status, ok: out.status < 400, headers, json: async () => out.body };
};
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const damaged = { status: 409, body: { code: "damaged_file", params: { file: "tasks.json" } } };
const draw = (onTrashed = () => undefined) => {
  const host = document.createElement("section");
  document.body.append(host);
  mod.drawDamagedProject(host, { project: { id: "p1", name: "Demo" }, file: "tasks.json", onTrashed });
  return host;
};
"""


@needs_node
def test_only_a_damaged_file_the_api_names_is_a_damaged_project():
    script = (
        SETUP
        + """
    const error = (code, params) => ({ code, params });
    return [
      mod.damagedFile(error("damaged_file", { file: "tasks.json" })),
      mod.damagedFile(error("damaged_file", { path: "x" })),
      mod.damagedFile(error("project_not_found", { file: "tasks.json" })),
      mod.damagedFile(null),
    ];
    """
    )
    assert dom_run(MODULE, script) == ["tasks.json", None, None, None]


@needs_node
def test_the_tasks_of_the_type_are_read_and_given_or_a_damaged_file_is_named():
    script = (
        SETUP
        + """
    const project = { id: "p1", type: "detection" };
    respond = () => ({ status: 200, body: { tasks: [{ id: 1 }] } });
    const good = await mod.readTasksOrDamage(project);
    respond = () => damaged;
    const bad = await mod.readTasksOrDamage(project);
    respond = () => ({ status: 500, body: { code: "unexpected" } });
    const other = await mod.readTasksOrDamage(project);
    return { good, bad, other, call: calls[0] };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "good": {"tasks": {"tasks": [{"id": 1}]}, "file": None},
        "bad": {"tasks": None, "file": "tasks.json"},
        "other": {"tasks": None, "file": None},
        "call": "/api/projects/p1/tasks?type=detection",
    }


@needs_node
def test_the_notice_names_the_file_and_offers_to_export_or_trash_the_project():
    script = (
        SETUP
        + """
    const host = draw();
    return {
      hidden: host.hidden,
      title: host.querySelector("h2").textContent,
      buttons: [...host.querySelectorAll("button")].map((button) => button.textContent),
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found["hidden"] is False and found["title"] == "ui.damaged.title"
    assert found["buttons"] == ["ui.damaged.export", "ui.damaged.trash"]


@needs_node
def test_trashing_the_project_asks_first_and_then_leaves_the_page():
    script = (
        SETUP
        + """
    const left = [];
    const host = draw(() => left.push(true));
    host.querySelectorAll("button")[1].click();
    const asked = document.body.querySelector("dialog .dialog-title").textContent;
    document.body.querySelector("dialog .btn-danger").click();
    await tick();
    await new Promise((resolve) => setTimeout(resolve, 10));
    return { asked, left, delete: calls };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "asked": "ui.projects.damaged.trash_title",
        "left": [True],
        "delete": ["/api/projects/p1"],
    }


@needs_node
def test_a_change_of_language_draws_the_notice_again_while_it_is_on_the_page():
    script = (
        SETUP
        + """
    const host = draw();
    const first = host.querySelector("h2");
    document.dispatchEvent(new CustomEvent("cl:language"));
    const again = host.querySelector("h2");
    host.remove();
    document.dispatchEvent(new CustomEvent("cl:language"));
    return { redrawn: first !== again, gone: host.querySelector("h2") === again };
    """
    )
    assert dom_run(MODULE, script) == {"redrawn": True, "gone": True}
