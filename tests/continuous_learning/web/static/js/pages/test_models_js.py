import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import JOB_LISTS_LAPSE, STATIC_DIR, needs_node

MODULE = ("pages", "models.js")
CURRENT = json.dumps(STATIC_DIR.joinpath("js", "shell", "current-project.js").as_uri())

SETUP = (
    JOB_LISTS_LAPSE
    + "const CURRENT = "
    + CURRENT
    + """;
process.on("unhandledRejection", (error) => console.error("REJECTED", String(error?.stack ?? error)));
globalThis.CSS = { escape: (text) => String(text) };
const { setCurrentProject } = await import(CURRENT);
const addListener = document.addEventListener.bind(document);
document.addEventListener = (type, fn, options) => {
  addListener(type, fn);
  options?.signal?.addEventListener("abort", () => document.removeEventListener(type, fn));
};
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
Object.defineProperty(Element.prototype, "options", {
  get() { return this.children.filter((child) => child.localName === "option"); },
});
const history = [];
window.location = { hash: "#/p/p1/models" };
window.history = {
  state: null,
  replaceState: (state, title, hash) => { history.push(["replace", hash]); window.location.hash = hash; },
  pushState: (state, title, hash) => { history.push(["push", hash]); window.location.hash = hash; },
};
const BASE = "/api/projects/p1/types/classification";
const reply = (path, body, status = 200) => { answers[path] = { status, body }; };
const FAMILY = { id: "memory", functionality: "classification", approach: "memory", label: "Memory",
  variants: [{ id: "s", label: "Small" }],
  operations: {} };
reply("/api/projects/p1", { id: "p1", name: "Demo" });
reply("/api/projects/p1/types", { types: [{ id: "classification",
  classes: [{ id: "c1", name: "cat", color: "#f00" }] }] });
reply("/api/families", { families: [FAMILY] });
reply("/api/devices", { auto: "cpu", ml_python: { ok: true }, devices: [] });
reply(BASE + "/models", { models: [], current: null,
  state: { per_class: { c1: 3 }, support: 3, unit: "images" } });
reply(BASE + "/models/current", { current: null });
reply(BASE + "/labels/summary", { per_class: {}, reference: { total: 0 }, status: { in_progress: 4 } });
// the jobs of the project: those that wait or run, then the last ones that ended (``projectJobs``)
const replyJobs = (jobs) => {
  const live = jobs.filter((job) => ["queued", "running"].includes(job.state));
  reply("/api/jobs?project=p1&state=queued&state=running", { jobs: live });
  const ended = jobs.filter((job) => !live.includes(job));
  reply("/api/jobs?project=p1&state=done&state=failed&state=cancelled&limit=50", { jobs: ended });
};
replyJobs([]);
const make = () => {
  const root = document.createElement("div");
  for (const name of ["models-body", "models-error-text", "models-error"]) {
    const node = document.createElement("div");
    node.setAttribute("id", name);
    root.append(node);
  }
  root.querySelector("#models-error").hidden = true;
  setCurrentProject({ id: "p1", name: "Demo" });
  document.body.append(root);
  return root;
};
const settle = async () => { for (let i = 0; i < 16; i += 1) await tick(); };
const body = (root) => root.querySelector("#models-body");
const classes = (node) => node.descendants().map((child) => child.className);
"""
)


def run(body: str) -> object:
    return dom_run(MODULE, SETUP + body)


@needs_node
def test_models_is_drawn_at_once_with_a_skeleton_and_reads_the_project_and_its_types_together():
    found = run("""
    let release = () => {};
    holds["/api/projects/p1"] = new Promise((done) => { release = done; });
    const root = make();
    const stop = mod.showModels(root, () => {});
    await tick();
    const early = [classes(body(root)).includes("models-skeleton"),
      body(root).firstElementChild.getAttribute("role"), calls.slice()];
    release();
    await settle();
    stop();
    return [early, classes(body(root)).includes("models-skeleton")];
    """)
    early, skeleton = found
    assert early[0] is True and early[1] == "status"
    assert (
        "/api/projects/p1" in early[2] and "/api/projects/p1/types" in early[2]
    )  # no chain of two round trips
    assert skeleton is False


@needs_node
def test_the_models_page_reads_the_versions_and_the_devices_and_no_label():
    called = run("""
    const root = make();
    const stop = mod.showModels(root, () => {});
    await settle();
    stop();
    return calls;
    """)
    assert "/api/devices" in called and "/api/projects/p1/types/classification/models" in called
    assert not [path for path in called if "/labels" in path.replace("/labels/summary", "")]


@needs_node
def test_models_loading_has_the_shape_of_the_tab_that_opens():
    found = run("""
    const shapes = [];
    for (const hash of ["#/p/p1/models", "#/p/p1/models/runs", "#/p/p1/models/versions"]) {
      window.location.hash = hash;
      holds["/api/projects/p1"] = new Promise(() => {});
      const root = make();
      const stop = mod.showModels(root, () => {});
      await tick();
      const names = classes(body(root));
      shapes.push(names.includes("skeleton-rows") ? "rows" : "train");
      stop();
    }
    return shapes;
    """)
    assert found == ["train", "rows", "rows"]


@needs_node
def test_models_and_evaluate_check_the_families_before_they_call_the_models_route_of_a_type():
    found = run("""
    reply("/api/families", { families: [] });
    const root = make();
    mod.showModels(root, () => {});
    await settle();
    const soon = classes(body(root)).includes("empty type-soon-state");
    return [soon, calls.filter((path) => path.includes("/models")),
      root.querySelector("#models-error").hidden];
    """)
    assert found == [True, [], True]


@needs_node
def test_a_models_route_that_says_the_type_is_not_available_shows_the_calm_notice_and_no_error():
    found = run("""
    reply(BASE + "/models", { code: "type_not_available" }, 404);
    const root = make();
    mod.showModels(root, () => {});
    await settle();
    return [classes(body(root)).includes("empty type-soon-state"),
      root.querySelector("#models-error").hidden];
    """)
    assert found == [True, True]


@needs_node
def test_the_tabs_replace_the_skeleton_and_the_first_tab_replaces_the_address_but_a_click_adds_a_step():
    found = run("""
    const root = make();
    mod.showModels(root, () => {});
    await settle();
    const tabs = body(root).querySelectorAll(".tab");
    const first = [tabs.map((tab) => tab.getAttribute("aria-selected")), history.slice()];
    tabs[1].click();
    const pushed = history.slice();
    const key = (name) => {
      const event = new Event("keydown", { bubbles: true, cancelable: true });
      event.key = name;
      tabs[1].dispatchEvent(event);
      return [event.defaultPrevented, tabs.map((tab) => tab.getAttribute("aria-selected"))];
    };
    const edges = [key("End"), key("Home"), key("x")];
    return [first, pushed, tabs.length, body(root).querySelector(".skeleton-layout") === null, edges];
    """)
    first, after, count, gone, edges = found
    assert count == 3 and gone is True
    assert edges[0] == [True, ["false", "false", "true"]]
    assert edges[1] == [True, ["true", "false", "false"]]
    assert edges[2][0] is False
    assert first[0] == ["true", "false", "false"]
    assert first[1] == [["replace", "#/p/p1/models/train"]]
    assert after[-1] == ["push", "#/p/p1/models/runs"]


@needs_node
def test_a_tab_named_in_the_address_opens_first_and_an_old_tab_query_becomes_a_path():
    found = run("""
    window.location.hash = "#/p/p1/models?tab=versions";
    const root = make();
    mod.showModels(root, () => {});
    await settle();
    const tabs = body(root).querySelectorAll(".tab");
    return [tabs.map((tab) => tab.getAttribute("aria-selected")), history.at(-1)];
    """)
    assert found == [["false", "false", "true"], ["replace", "#/p/p1/models/versions"]]


@needs_node
def test_versions_remembered_opens_train_while_the_type_has_no_version_and_versions_once_it_has_one():
    found = run("""
    const opened = [];
    for (const models of [[], [{ number: 1, family: "memory", variant: "s" }]]) {
      localStorage.setItem("cl.models_tab_p1", "versions");
      window.location.hash = "#/p/p1/models";
      const state = { per_class: { c1: 3 }, support: 3, unit: "images" };
      reply(BASE + "/models", { models, current: null, state });
      const root = make();
      const stop = mod.showModels(root, () => {});
      await settle();
      stop();
      opened.push(window.location.hash);
      root.remove();
    }
    return opened;
    """)
    assert found == ["#/p/p1/models/train", "#/p/p1/models/versions"]


@needs_node
def test_the_train_panel_says_how_many_in_progress_images_are_left_out_and_links_to_them():
    found = run("""
    const out = [];
    for (const left of [4, 0]) {
      document.dispatchEvent(new CustomEvent("cl:queue"));  // the API forgets the summary it kept
      reply(BASE + "/labels/summary", { per_class: {}, reference: { total: 0 },
        status: { in_progress: left } });
      const root = make();
      mod.showModels(root, () => {});
      await settle();
      const note = body(root).descendants().find((node) => node.localName === "p"
        && node.textContent.includes("ui.models.train.in_progress"));
      out.push([note?.hidden ?? "missing", note?.querySelector("button").textContent ?? null]);
    }
    return out;
    """)
    assert found == [[False, "ui.models.train.in_progress_show"], [True, "ui.models.train.in_progress_show"]]


@needs_node
def test_an_import_that_ends_elsewhere_redraws_the_whole_train_card_from_one_fresh_reading():
    found = run("""
    reply(BASE + "/runs", { runs: [], total: 0 });
    const root = make();
    const stop = mod.showModels(root, () => {});
    await settle();
    const note = () => body(root).descendants().find((node) => node.localName === "p"
      && node.textContent.includes("ui.models.train.in_progress"));
    const reads = () => calls.filter((path) => path === BASE + "/labels/summary").length;
    const before = [note().hidden, reads()];
    reply(BASE + "/labels/summary", { per_class: {}, reference: { total: 0 }, status: { in_progress: 0 } });
    replyJobs([{ id: "j2", kind: "import", state: "done", params: { type: "classification" } }]);
    document.dispatchEvent(new CustomEvent("cl:queue"));
    await settle();
    stop();
    return [before, note().hidden, reads()];
    """)
    assert found == [[False, 1], True, 2]  # one reading serves the card, the goal note and the Learn panel


@needs_node
def test_a_training_started_before_the_page_was_drawn_is_followed_again():
    found = run("""
    const start = (root) => body(root).querySelectorAll("button")
      .find((button) => button.textContent === "ui.models.train.start");
    const job = (type, state) => ({ jobs: [{ id: "j1", kind: "ml_train", state, params: { type } }] });
    reply("/api/jobs/j1", { id: "j1", state: "running" });
    const out = [];
    for (const [type, state] of [["classification", "running"], ["detection", "running"],
      ["classification", "done"]]) {
      replyJobs(job(type, state).jobs);
      const root = make();
      mod.showModels(root, () => {});
      await settle();
      out.push(start(root).disabled);
    }
    return out;
    """)
    assert found == [True, False, False]  # only a running training of this type keeps Train disabled


@needs_node
def test_a_job_of_the_type_made_elsewhere_reads_the_versions_again_when_the_queue_is_read():
    reads = run("""
    const root = make();
    const stop = mod.showModels(root, () => {});
    await settle();
    const versions = () => calls.filter((path) => path === BASE + "/models").length;
    const counts = [versions()];
    document.dispatchEvent(new CustomEvent("cl:queue"));  // the same queue: nothing to read
    await settle();
    counts.push(versions());
    const job = (id, state, type) => ({ id, kind: "learn_and_suggest", state, params: { type } });
    replyJobs([job("j2", "done", "classification")]);
    document.dispatchEvent(new CustomEvent("cl:queue"));
    await settle();
    counts.push(versions());
    stop();
    const jobs = [job("j3", "running", "detection"), job("j2", "done", "classification")];
    const newest = mod.newestOfType(jobs, "classification");
    return [counts, newest.mark];
    """)
    assert reads[0][1] == reads[0][0] and reads[0][2] == reads[0][0] + 1
    assert reads[1] == "j2:done"  # a job of another type is not the one followed
