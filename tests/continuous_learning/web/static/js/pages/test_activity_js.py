# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, node_json

MODULE = ("pages", "activity.js")

SETUP = (
    "const i18n = await import("
    + json.dumps(STATIC_DIR.joinpath("js", "shell", "i18n.js").as_uri())
    + """);
const words = {
  "ui.activity.kind.ml_train": "Training", "ui.models.state.done": "Done", "ui.models.state.failed": "Failed",
  "ui.activity.filter.all": "All", "ui.activity.filter.active": "Running", "ui.activity.filter.done": "Done",
  "ui.activity.filter.failed": "Failed", "ui.activity.filter.versions": "Versions",
  "ui.activity.none": "Nothing", "ui.activity.none_here": "None here", "ui.loading": "Loading",
  "ui.activity.page.all_projects": "All projects", "ui.pager.range": "{first}-{last} of {total}",
  "ui.pager.first": "First", "ui.pager.previous": "Previous", "ui.pager.next": "Next", "ui.pager.last": "Last",
  "ui.activity.page.versions_pick": "Pick a project", "ui.activity.versions.made": "m{model} made",
  "ui.activity.versions.none": "no history", "ui.activity.page.cleared.other": "{count} cleared",
};
const calls = [];
let total = 60;
let projectOfJob = "p0002";
let projectsList = [{ id: "p0002", name: "Boards", types: ["detection"] }, { id: "p0001", name: "Apples", types: ["classification"] }];
globalThis.fetch = async (path, init = {}) => {
  const url = String(path);
  calls.push(init.method === "DELETE" ? `DELETE ${url}` : url);
  let data = words;
  if (init.method === "DELETE") {
    data = { removed: ["j1", "j2"] };
  } else if (url.startsWith("/api/jobs")) {
    const offset = Number(new URL(url, "http://x").searchParams.get("offset"));
    const count = Math.max(0, Math.min(25, total - offset));
    data = { jobs: Array.from({ length: count }, (_, n) => ({ id: `j${offset + n}`, kind: "ml_train", project: projectOfJob, state: "done", params: {} })), total };
  } else if (url === "/api/projects") {
    data = { projects: projectsList };
  } else if (url.endsWith("/version-history")) {
    data = { events: [{ event: "made", type: "detection", version: 1, at: "2026-12-01T10:00:00Z" }], notes: {} };
  }
  return { ok: true, status: 200, headers: { get: () => null }, json: async () => data };
};
const addresses = [];
window.location = { hash: "" };
window.history = { replaceState: (state, title, href) => { addresses.push(href); window.location.hash = href; } };
window.setInterval = () => 1;
window.clearInterval = () => {};
await i18n.setLanguage("en", false);
const root = document.createElement("div");
document.body.append(root);
const make = (tag, id) => { const node = document.createElement(tag); node.setAttribute("id", id); root.append(node); return node; };
for (const [tag, id] of [["div", "activity-page-filters"], ["select", "activity-page-project"], ["ul", "activity-page-list"], ["button", "activity-page-clear"]]) make(tag, id);
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const card = document.createElement("section");
card.setAttribute("class", "activity-page-card");
root.append(card);
const settle = async () => { for (let n = 0; n < 8; n += 1) await tick(); };
const $ = (id) => root.querySelector(`#${id}`);
const pager = (label) => card.querySelectorAll(".pager button").find((button) => button.textContent === label);
const range = () => card.querySelector(".pager [role=status]").textContent;
const chip = (name) => root.querySelector(`[data-activity-filter="${name}"]`);
const rows = () => $("activity-page-list").children.map((row) => row.textContent);
"""
)


@needs_node
def test_the_choice_is_read_from_and_written_to_the_address_and_asks_the_jobs_of_its_page():
    names = "readChoice, choiceHref, jobsPath"
    expression = """(() => ({
  read: [readChoice("#/activity"), readChoice("#/activity?show=failed&project=p0003&page=3"), readChoice("#/activity?show=nope&project=x&page=-1")],
  href: [choiceHref({ show: "all", project: "", page: 1 }), choiceHref({ show: "done", project: "p0001", page: 2 })],
  path: [jobsPath({ show: "all", project: "", page: 1 }), jobsPath({ show: "failed", project: "p0001", page: 3 })],
}))()"""
    result = node_json(MODULE, names, expression)
    assert result["read"] == [
        {"show": "all", "project": "", "page": 1},
        {"show": "failed", "project": "p0003", "page": 3},
        {"show": "all", "project": "", "page": 1},
    ]
    assert result["href"] == ["#/activity", "#/activity?show=done&project=p0001&page=2"]
    assert result["path"] == [
        "/api/jobs?limit=25&offset=0&actions=true&hide_internal=true",
        "/api/jobs?limit=25&offset=50&actions=true&hide_internal=true&state=failed&state=cancelled&project=p0001",
    ]


@needs_node
def test_an_empty_list_says_what_is_empty():
    expression = """[{ show: "all", project: "" }, { show: "active", project: "" }, { show: "done", project: "" }, { show: "all", project: "p0001" }].map(emptyText)"""
    assert node_json(MODULE, "emptyText", expression) == [
        "ui.activity.page.none",
        "ui.activity.none",
        "ui.activity.none_here",
        "ui.activity.none_here",
    ]


@needs_node
def test_the_page_lists_the_jobs_a_page_at_a_time_and_the_filters_go_back_to_the_first_page():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        window.location.hash = "#/activity";
        mod.showActivityPage(root);
        await settle();
        const first = { rows: rows().length, range: range(), prev: pager("Previous").disabled,
          options: $("activity-page-project").children.map((option) => option.textContent), project: rows()[0] };
        pager("Next").click();
        await settle();
        const second = { range: range(), href: addresses.at(-1) };
        pager("Next").click();
        await settle();
        const last = { rows: rows().length, next: pager("Next").disabled };
        pager("First").click();
        await settle();
        const back = { href: addresses.at(-1), first: pager("First").disabled };
        pager("Last").click();
        await settle();
        const end = { href: addresses.at(-1), last: pager("Last").disabled };
        chip("done").click();
        await settle();
        return { first, second, last, back, end, done: { href: addresses.at(-1), pressed: chip("done").getAttribute("aria-pressed"), asked: calls.at(-1) } };
        """,
    )
    assert shown["first"]["rows"] == 25 and shown["first"]["range"] == "1-25 of 60" and shown["first"]["prev"]
    assert shown["first"]["options"] == ["All projects", "Apples", "Boards"]
    assert "Boards" in shown["first"]["project"]  # the row names the project, not its id
    assert shown["second"] == {"range": "26-50 of 60", "href": "#/activity?page=2"}
    assert shown["last"] == {"rows": 10, "next": True}
    assert shown["back"] == {"href": "#/activity", "first": True}  # First and Last jump to the ends
    assert shown["end"] == {"href": "#/activity?page=3", "last": True}
    assert shown["done"] == {
        "href": "#/activity?show=done",
        "pressed": "true",
        "asked": "/api/jobs?limit=25&offset=0&actions=true&hide_internal=true&state=done",
    }


@needs_node
def test_a_project_made_after_the_page_opened_is_named_after_one_more_read_of_the_projects():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        window.location.hash = "#/activity";
        total = 1;
        mod.showActivityPage(root);
        await settle();
        const before = calls.filter((url) => url === "/api/projects").length;
        projectOfJob = "p0003";
        projectsList = [...projectsList, { id: "p0003", name: "Cherries", types: ["detection"] }];
        chip("done").click();
        await settle();
        const named = { row: rows()[0], options: $("activity-page-project").children.map((option) => option.textContent) };
        chip("all").click();
        await settle();
        const reads = calls.filter((url) => url === "/api/projects").length - before;
        projectOfJob = "p0009";  // an id no project has: asked once, not at every read
        chip("done").click();
        await settle();
        chip("all").click();
        await settle();
        return { named, reads, unknownRow: rows()[0], total: calls.filter((url) => url === "/api/projects").length - before };
        """,
    )
    assert "Cherries" in shown["named"]["row"]
    assert shown["named"]["options"] == ["All projects", "Apples", "Boards", "Cherries"]
    assert shown["reads"] == 1  # the second draw of p0003 reads nothing
    assert (
        "p0009" not in shown["unknownRow"] and shown["total"] == 2
    )  # one more read for p0009 only, and no bare id


@needs_node
def test_versions_ask_for_a_project_then_list_its_history():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        window.location.hash = "#/activity?show=versions";
        mod.showActivityPage(root);
        await settle();
        const without = rows();
        const select = $("activity-page-project");
        select.value = "p0002";
        select.dispatchEvent(new Event("change"));
        await settle();
        return { without, rows: rows(), href: addresses.at(-1) };
        """,
    )
    assert shown["without"] == ["Pick a project"]
    assert len(shown["rows"]) == 1 and shown["rows"][0].startswith("m1 made")
    assert shown["href"] == "#/activity?show=versions&project=p0002"


@needs_node
def test_running_and_waiting_jobs_have_a_bar_and_cancel_on_the_page_and_ended_ones_do_not():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const live = [
          { id: "j1", kind: "ml_train", project: "p0002", state: "running", params: {}, progress: { done: 3, total: 10 } },
          { id: "j2", kind: "ml_train", project: "p0002", state: "queued", params: {} },
        ];
        const ended = { id: "j3", kind: "ml_train", project: "p0002", state: "done", params: {} };
        const posted = [];
        const answer = globalThis.fetch;
        globalThis.fetch = async (path, init = {}) => {
          if (init.method === "POST") posted.push(String(path));
          return String(path).startsWith("/api/jobs?")
            ? { ok: true, status: 200, headers: { get: () => null }, json: async () => ({ jobs: [...live, ended], total: 3 }) }
            : answer(path, init);
        };
        for (const id of ["activity-button", "activity-count", "activity-list", "activity-panel"]) {
          const node = document.createElement("div");
          node.setAttribute("id", id);
          document.body.append(node);
        }
        mod.showActivityPage(root);
        await settle();
        const items = $("activity-page-list").children;
        const parts = items.map((row) => [row.querySelectorAll("progress").length, row.querySelectorAll(".activity-cancel").length]);
        items[0].querySelector(".activity-cancel").click();
        await settle();
        return { parts, posted };
        """,
    )
    assert shown["parts"] == [[1, 1], [0, 1], [0, 0]]  # a bar only for a running job with a total
    assert shown["posted"] == ["/api/jobs/j1/cancel"]


@needs_node
def test_clear_finished_jobs_asks_the_api_for_the_chosen_project_and_hides_on_running_and_versions_and_is_off_when_empty():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        window.location.hash = "#/activity?project=p0002&page=2";
        mod.showActivityPage(root);
        await settle();
        const clear = $("activity-page-clear");
        const visible = [];
        for (const name of ["all", "active", "versions", "failed"]) {
          chip(name).click();
          await settle();
          visible.push(!clear.hidden);
        }
        calls.length = 0;
        clear.click();
        await settle();
        const enabled = !clear.disabled;
        total = 0;
        chip("all").click();
        await settle();
        return { visible, enabled, emptyDisabled: clear.disabled, deleted: calls.filter((call) => call.startsWith("DELETE")), toast: document.body.textContent.includes("2 cleared") };
        """,
    )
    assert shown["visible"] == [True, False, False, True]
    assert shown["deleted"] == ["DELETE /api/jobs?project=p0002"]
    assert shown["enabled"] is True and shown["emptyDisabled"] is True
    assert shown["toast"] is True


@needs_node
def test_the_poll_reads_slowly_while_no_job_runs_and_every_tick_while_one_does():
    reads = dom_run(
        MODULE,
        SETUP
        + """
        let beat = () => {};
        window.setInterval = (callback) => { beat = callback; return 1; };
        const fetched = () => calls.filter((url) => url.startsWith("/api/jobs?")).length;
        const ticks = async (count) => {
          const before = fetched();
          for (let n = 0; n < count; n += 1) { beat(); await settle(); }
          return fetched() - before;
        };
        mod.showActivityPage(root);
        await settle();
        const idle = await ticks(10);
        const answer = globalThis.fetch;
        globalThis.fetch = async (path, init = {}) => String(path).startsWith("/api/jobs?")
          ? (calls.push(String(path)), { ok: true, status: 200, headers: { get: () => null }, json: async () => ({ jobs: [{ id: "j1", kind: "ml_train", project: "p0002", state: "running", params: {} }], total: 1 }) })
          : answer(path, init);
        await ticks(5);  // a slow read finds the running job
        const busy = await ticks(10);
        return { idle, busy };
        """,
    )
    assert reads == {"idle": 2, "busy": 10}  # one read in five while idle, every tick while a job runs
