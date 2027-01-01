# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, read_static

from continuous_learning.core.errors import texts

MODULE = ("shell", "activity.js")
RESUMED = (
    "ui.activity.resumed",
    "ui.activity.resumed_epochs",
    "ui.models.run.resumed",
    "ui.models.run.resumed_epochs",
    "ui.models.run.resumed_ended",
    "ui.models.run.resumed_epochs_ended",
)  # the notes of a job that kept work after a restart


def _url(name):
    return json.dumps(STATIC_DIR.joinpath("js", "shell", name).as_uri())


SETUP = (
    "const i18n = await import("
    + _url("i18n.js")
    + ");\nconst project = await import("
    + _url("current-project.js")
    + """);
const words = {
  "ui.activity.kind.ml_train": "Training", "ui.activity.kind.learn_and_suggest": "Learning",
  "ui.activity.kind.ml_embed": "Reading", "ui.activity.kind.import_images": "Import",
  "ui.activity.kind.import_images.ended": "Imported", "ui.activity.kind.import_images.labels.ended": "Labels imported",
  "ui.activity.result.labels_on_known.other": "{count} labels on images already in the project", "ui.activity.kind.ml_train.ended": "Trained",
  "ui.activity.phase.download": "Downloading the weights", "ui.activity.phase.load": "Loading the model",
  "ui.activity.waiting": "Waiting",
  "ui.activity.restarted": "Started again", "ui.activity.resumed": "Resumed: {done} of {total} done", "ui.activity.resumed_epochs": "Resumed: {done} of {total} epochs", "ui.activity.none": "Nothing", "ui.activity.none_here": "None here",
  "ui.models.state.done": "Done", "ui.models.state.running": "Running", "ui.models.state.failed": "Failed", "ui.models.state.cancelled": "Cancelled",
  "ui.activity.result.added": "{count} added", "ui.activity.result.duplicates.one": "{count} duplicate",
  "ui.activity.result.duplicates.other": "{count} duplicates",
  "ui.activity.pause": "Pause", "ui.activity.kept": "Kept {done} of {total}", "ui.activity.kept_epochs": "Kept {done} of {total} epochs, next {next}",
  "ui.models.state.paused": "Paused", "ui.activity.resume": "Resume", "ui.activity.panel.active": "Running and waiting", "ui.activity.panel.ended": "Recently ended",
  "ui.models.run.left": "about {time} left", "ui.activity.pausing": "Pausing…", "ui.activity.running.one": "{count} running", "ui.activity.running.other": "{count} running",
  "error.disk_full": "Disk is full", "error.unknown": "Unexpected {code}",
  "ui.activity.kind.ml_install_extra": "Install of {name}", "ui.components.name.sam": "SAM 2.1",
  "error.extra_install_offline": "No connection for {component}",
  "ui.activity.kind.ml_compare": "Comparing m{b} with m{a}", "ui.activity.kind.ml_compare.ended": "m{b} compared with m{a}",
  "ui.activity.by_app": "Started by the app to show a page",
  "ui.activity.in_trash": "{name} (in the Trash)", "ui.activity.project_gone": "Deleted project",
};
let jobs = [];
const calls = [];
globalThis.fetch = async (path) => {
  const url = String(path);
  calls.push(url);
  let data = words;
  if (url.startsWith("/api/jobs")) {
    const query = new URL(url, "http://x").searchParams;
    const states = query.getAll("state");
    const found = jobs.filter((item) => states.length === 0 || states.includes(item.state));
    data = { jobs: found.slice(0, Number(query.get("limit") ?? found.length)), total: found.length };
  }
  else if (url === "/api/trash") data = { projects: [{ id: "c1", project_id: "p0009", name: "Street" }], busy: null };
  else if (url === "/api/projects") data = { projects: [{ id: "p0001", name: "Cracks" }] };
  return { ok: true, status: 200, headers: { get: () => null }, json: async () => data };
};
window.addEventListener = () => {};
const where = { hash: "" };
Object.defineProperty(window, "location", { value: where, configurable: true });
Object.defineProperty(Element.prototype, "childElementCount", { get() { return this.children.length; } });
await i18n.setLanguage("en", false);
const make = (tag, id, parent = document.body) => {
  const node = document.createElement(tag);
  if (id) node.setAttribute("id", id);
  parent.append(node);
  return node;
};
const wrapper = make("div", "activity");
const button = make("button", "activity-button", wrapper);
const count = make("span", "activity-count", wrapper);
const panel = make("div", "activity-panel", wrapper);
const list = make("ul", "activity-list", panel);
list.className = "activity-list";
const settle = async () => { for (let n = 0; n < 6; n += 1) await tick(); };
const start = async (given) => {
  jobs = given;
  mod.initActivity();
  await settle();
};
// the name and the details of a row, without its project (shown under the name)
const kindText = (row) => row.querySelector(".activity-kind").children
  .filter((part) => !part.classList.contains("activity-project")).map((part) => part.textContent).join("");
const rows = () => list.querySelectorAll(".activity-row").map((row) => ({
  state: row.dataset.jobState,
  text: kindText(row),
  project: row.querySelector(".activity-project")?.textContent,
  tail: row.querySelector(".activity-state")?.textContent,
  link: row.querySelector("a")?.getAttribute("href") ?? null,
}));
const job = (extra) => ({ id: "j1", kind: "ml_train", project: "p0001", state: "done", params: {}, progress: null, ...extra });
"""
)


@needs_node
def test_a_step_of_a_learning_is_named_as_the_learning_opens_its_runs_and_shows_the_step_as_a_detail():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([
          job({ id: "j1", kind: "ml_embed", state: "running", params: { learn_type: "detection", step_of: "learn_and_suggest" },
            progress: { phase: "download", done: 1, total: 4 } }),
          job({ id: "j2", kind: "import_images", state: "queued", project: null }),
        ]);
        return { rows: rows(), phase: list.querySelector(".activity-phase").textContent };
        """,
    )
    first, second = shown["rows"]
    assert first["text"] == "LearningDownloading the weights" and first["project"] == "Cracks"
    assert first["link"].endswith("/runs")
    assert first["tail"] == "Running · 25%" and shown["phase"] == "Downloading the weights"
    assert second["text"] == "Import" and second["tail"] == "Waiting"


@needs_node
def test_a_learning_by_examples_and_a_fine_tuning_have_one_name():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([
          job({ id: "j1", state: "running", params: { family: "det-matching-ntt" } }),
          job({ id: "j2", state: "running", params: { family: "det-finetune-dfine" } }),
        ]);
        return rows().map((row) => row.text);
        """,
    )
    assert shown == ["Training", "Training"]


@needs_node
def test_a_done_job_is_named_in_the_past_and_one_that_waits_runs_failed_or_canceled_names_the_action():
    names = dom_run(
        MODULE,
        SETUP
        + """
        await start([]);
        const name = (kind, state) => kindText(mod.jobRow({ id: "j1", kind, project: "p0001", state, params: {} }));
        return [["import_images", "queued"], ["import_images", "running"], ["import_images", "done"],
          ["import_images", "failed"], ["import_images", "cancelled"], ["ml_embed", "done"]].map(([kind, state]) => name(kind, state));
        """,
    )
    assert names[:2] == ["Import", "Import"]
    assert names[2:5] == ["Imported", "Import", "Import"]  # failed and canceled do not claim it happened
    assert names[5] == "Reading"  # a kind with no past title keeps its only one


@needs_node
def test_a_comparison_names_its_versions_and_a_job_the_app_started_for_a_page_says_so():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([]);
        const row = (state, params) => mod.jobRow({ id: "j1", kind: "ml_compare", project: "p0001", state, params });
        const compare = { a: 1, b: 2, by_app: 1 };
        return [row("running", compare).querySelector("a").textContent, row("done", compare).querySelector("a").textContent,
          row("done", compare).textContent.includes("Started by the app"), row("done", { a: 1, b: 2 }).textContent.includes("Started by")];
        """,
    )
    assert shown == ["Comparing m2 with m1", "m2 compared with m1", True, False]


@needs_node
def test_a_finished_job_shows_its_state_as_the_badge_of_runs():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([]);
        return ["done", "failed", "cancelled"].map((state) => {
          const badge = mod.jobRow(job({ state })).querySelector(".activity-state .badge");
          return [badge.className, badge.textContent, Boolean(badge.querySelector("svg"))];
        });
        """,
    )
    assert shown == [
        ["badge badge-ok", "Done", True],
        ["badge badge-danger", "Failed", True],
        ["badge badge-warn", "Cancelled", True],
    ]


@needs_node
def test_the_import_of_a_project_names_the_project_it_made_once_done():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([job({ id: "j3", kind: "import_project", state: "done", project: null, result: { project: "p0001", name: "Cracks" } })]);
        return rows();
        """,
    )
    assert shown[0]["project"] == "Cracks"


@needs_node
def test_a_project_no_longer_in_the_list_is_named_by_the_trash_or_the_job_and_never_by_its_id():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([job({ id: "j3", project: "p0009" }), job({ id: "j4", project: null, result: { project: "p0008", name: "Gone" } }), job({ id: "j5", project: "p0007" })]);
        return rows().map((row) => row.project);
        """,
    )
    assert shown == ["Street (in the Trash)", "Gone", "Deleted project"]


@needs_node
def test_a_finished_import_says_what_it_added_and_how_long_it_took():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const times = { started: "2026-12-18T10:00:00+00:00", finished: "2026-12-18T10:00:02+00:00" };
        const result = (counts) => ({ counts, task: { name: "Task 3" } });
        const texts = [
          job({ kind: "import_images", ...times, result: result({ added: 60, duplicates: 0, refused: 0 }) }),
          job({ kind: "import_images", ...times, result: result({ added: 0, duplicates: 1, refused: 0 }) }),
          job({ kind: "import_images", ...times, result: { ...result({ added: 0, duplicates: 40 }), labels: { set: 40 } } }),
          job({ kind: "import_images", ...times, result: { ...result({ added: 5, duplicates: 40 }), labels: { set: 40 } } }),
        ].map((item) => kindText(mod.jobRow(item)));
        return texts;
        """,
    )
    assert shown[0].startswith("ImportedTask 3: 60 added2 sec")
    assert shown[1].startswith("ImportedTask 3: 0 added, 1 duplicate2 sec")
    assert shown[2].startswith("Labels importedTask 3: 40 labels on images already in the project2 sec")
    assert shown[3].startswith(
        "ImportedTask 3: 5 added, 40 duplicates2 sec"
    )  # some images are new: the usual line


@needs_node
def test_a_job_that_started_again_after_a_restart_says_so_until_it_ends():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([job({ state: "running", resumed: 1 }), job({ id: "j2", state: "queued" })]);
        const kept = { done: 30, total: 72, kept: 24, phase: null };
        const resumed = mod.jobRow(job({ state: "running", resumed: 1, progress: kept })).textContent;
        const ended = ["done", "failed", "cancelled"].map((state) => mod.jobRow(job({ state, resumed: 1 })).textContent);
        return [...rows().map((row) => row.text), resumed, ...ended];
        """,
    )
    assert shown[0].endswith("Started again") and "Started again" not in shown[1]
    assert "Resumed: 24 of 72 done" in shown[2]  # it kept the images its earlier attempt had done
    assert not any("Started again" in text for text in shown[3:])  # the outcome is the state, not the restart


@needs_node
def test_a_resumed_training_tells_the_epochs_it_kept_not_the_batches():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const progress = { done: 1300, total: 1860, kept: 1147, phase: "train" };
        const training = mod.jobRow(job({ state: "running", resumed: 1, params: { epochs: 6, kept_epochs: 37, run_epochs: 60 }, progress })).textContent;
        const other = mod.jobRow(job({ kind: "import_images", state: "running", resumed: 1, params: { kept_epochs: 37, run_epochs: 60 }, progress })).textContent;
        const unknown = mod.jobRow(job({ state: "running", resumed: 1, params: { epochs: 6 }, progress })).textContent;
        return [training, other, unknown];
        """,
    )
    assert "Resumed: 37 of 60 epochs" in shown[0]  # the epochs the training runs, not the 6 asked
    assert "Resumed: 1,147 of 1,860 done" in shown[2]  # the job did not tell its epochs yet: the batches
    assert "Resumed: 1,147 of 1,860 done" in shown[1]  # another job keeps its own unit


@needs_node
def test_a_finished_job_that_started_again_adds_the_time_of_its_earlier_attempts():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const times = { state: "done", started: "2026-12-18T10:00:00+00:00", finished: "2026-12-18T10:00:02+00:00" };
        return [job({ kind: "import_images", ...times, resumed: 1, earlier_seconds: 10 }), job({ kind: "import_images", ...times })]
          .map((item) => kindText(mod.jobRow(item)));
        """,
    )
    assert "12 sec" in shown[0] and "2 sec" in shown[1] and "12 sec" not in shown[1]


@needs_node
def test_a_canceled_or_failed_job_says_how_long_it_ran_and_a_running_one_does_not():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const times = { started: "2026-12-18T10:00:00+00:00", finished: "2026-12-18T10:00:02+00:00", earlier_seconds: 10 };
        return ["cancelled", "failed", "running"]
          .map((state) => kindText(mod.jobRow(job({ kind: "import_images", state, ...times }))));
        """,
    )
    assert "12 sec" in shown[0] and "12 sec" in shown[1] and "sec" not in shown[2]


@needs_node
def test_a_finished_learning_says_the_version_it_made_and_a_stopped_one_says_none():
    shown = dom_run(
        MODULE,
        """
        const ended = (state, result) => mod.jobRow({
          id: "j9", kind: "ml_train", project: "p0001", state, result, finished: "2026-12-01T10:00:00+00:00" });
        const said = (node) => node.querySelectorAll(".activity-phase").map((span) => span.textContent);
        return [said(ended("done", { model: 3 })), said(ended("cancelled", { model: 4, cancelled: true })),
          said(ended("failed", { model: null }))];
        """,
    )
    assert "ui.activity.result.version" in shown[0]
    assert not any("version" in text for text in shown[1] + shown[2])


@needs_node
def test_the_button_counts_the_running_and_waiting_jobs_and_the_panel_lists_them_then_the_last_three_that_ended():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([
          job({ id: "a", state: "done" }), job({ id: "b", state: "queued" }), job({ id: "c", state: "running" }),
          job({ id: "d", state: "cancelled" }), job({ id: "e", state: "failed" }), job({ id: "f", state: "done" }),
          job({ id: "g", state: "done" }),
        ]);
        return { states: rows().map((row) => row.state), count: count.textContent, hidden: count.hidden,
          busy: button.dataset.state, title: button.getAttribute("title"),
          groups: list.querySelectorAll(".menu-group").map((node) => node.textContent),
          links: rows().map((row) => row.link) };
        """,
    )
    assert shown["states"] == ["running", "queued", "done", "cancelled", "failed"]  # a canceled job ended too
    assert shown["groups"] == ["Running and waiting", "Recently ended"]
    assert shown["links"] == [f"#/p/p0001/models/runs?run={name}" for name in "cbade"]
    assert (shown["count"], shown["hidden"], shown["busy"]) == ("2", False, "busy")


@needs_node
def test_a_running_job_shows_its_progress_and_cancel_asks_the_queue_and_reads_it_again():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([
          job({ id: "j1", state: "running", progress: { done: 1, total: 4 } }),
          job({ id: "j2", state: "queued" }),
          job({ id: "j3", state: "failed" }),
        ]);
        const before = rows().length;
        const bar = list.querySelector("progress");
        const cancels = list.querySelectorAll(".activity-cancel").map((node) => node.textContent);
        const asked = [];
        const fetched = globalThis.fetch;
        globalThis.fetch = async (path, init) => {
          if (init?.method === "POST") { asked.push(String(path)); jobs = [job({ id: "j2", state: "queued" })]; }
          return fetched(path, init);
        };
        list.querySelector(".activity-cancel").click();
        await settle();
        return { rows: before, bar: [bar.getAttribute("value"), bar.getAttribute("max")], cancels, asked, after: rows().length };
        """,
    )
    assert shown["rows"] == 3 and shown["bar"] == ["1", "4"] and shown["cancels"] == ["Pause", "Pause"]
    assert shown["asked"] == ["/api/jobs/j1/cancel"] and shown["after"] == 1


@needs_node
def test_a_job_that_kept_what_it_did_offers_resume_which_asks_the_queue_and_reads_it_again():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([
          job({ id: "j1", state: "cancelled", resumable: true }),
          job({ id: "j2", state: "failed", resumable: false }),
        ]);
        const buttons = list.querySelectorAll(".activity-resume").map((node) => node.closest("li").dataset.jobId);
        const asked = [];
        const fetched = globalThis.fetch;
        globalThis.fetch = async (path, init) => {
          if (init?.method === "POST") { asked.push(String(path)); jobs = [job({ id: "j1", state: "queued" })]; }
          return fetched(path, init);
        };
        list.querySelector(".activity-resume").click();
        await settle();
        return { buttons, text: list.querySelector(".activity-cancel")?.textContent, asked, after: rows().map((row) => row.state) };
        """,
    )
    assert shown["buttons"] == ["j1"] and shown["asked"] == ["/api/jobs/j1/resume"]
    assert shown["after"] == ["queued"] and shown["text"] == "Pause"


@needs_node
def test_a_job_asked_to_cancel_shows_it_is_cancelling_and_cannot_be_asked_again():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([job({ id: "j1", state: "running", cancel_requested: true })]);
        const cancel = list.querySelector(".activity-cancel");
        return { text: cancel.textContent, disabled: cancel.disabled };
        """,
    )
    assert shown == {"text": "Pausing…", "disabled": True}


@needs_node
def test_with_nothing_running_the_panel_still_opens_and_says_so_and_a_failed_read_keeps_what_was_drawn():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        panel.hidden = true;
        await start([job({ state: "done" })]);
        button.click();
        await settle();
        const idle = [where.hash, panel.hidden, list.querySelector(".menu-empty").textContent, rows().length];
        jobs = [job({ state: "running" })];
        document.dispatchEvent(new Event("visibilitychange"));
        await settle();
        const withJob = [panel.hidden, rows().map((row) => row.state)];
        globalThis.fetch = async () => { throw new Error("offline"); };
        document.dispatchEvent(new Event("visibilitychange"));
        await settle();
        return { idle, withJob, after: rows().length };
        """,
    )
    assert shown == {"idle": ["", False, "Nothing", 1], "withJob": [False, ["running"]], "after": 1}


@needs_node
def test_the_queue_is_read_every_few_seconds_only_while_the_panel_is_open_and_the_badge_alone_otherwise():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        let timer = null;
        window.setInterval = (callback) => { timer = callback; return 1; };
        panel.hidden = true;
        await start([job({ id: "b", state: "queued" }), job({ id: "a", state: "done" })]);
        calls.length = 0;
        for (let n = 0; n < 4; n += 1) timer();
        await settle();
        const closedFour = calls.length;
        timer();
        await settle();
        const closed = calls.filter((url) => url.startsWith("/api/jobs"));
        button.click();
        await settle();
        calls.length = 0;
        timer();
        await settle();
        return { closedFour, closed, open: calls.filter((url) => url.startsWith("/api/jobs")), count: count.textContent };
        """,
    )
    assert shown["closedFour"] == 0  # nothing is read for the first ticks
    assert shown["closed"] == [
        "/api/jobs?state=queued&state=running&hide_internal=true",
        "/api/jobs?state=done&state=failed&state=cancelled&hide_internal=true&limit=1",
    ]  # the badge, and the newest job that ended, every fifth tick
    assert shown["open"] == [
        "/api/jobs?state=queued&state=running&hide_internal=true",
        "/api/jobs?state=done&state=failed&state=cancelled&hide_internal=true&limit=3&actions=true",
    ]
    assert shown["count"] == "1"


@needs_node
def test_the_pages_hear_of_the_queue_only_when_a_job_starts_moves_on_or_ends():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        let timer = null;
        window.setInterval = (callback) => { timer = callback; return 1; };
        let heard = 0;
        document.addEventListener("cl:queue", () => { heard += 1; });
        panel.hidden = true;
        await start([job({ id: "a", state: "running", progress: { done: 1, total: 4 } })]);
        button.click();  // the panel is open: the queue is read at every tick
        await settle();
        const read = async () => { timer(); await settle(); return heard; };
        const out = [heard, await read(), await read()];
        jobs = [job({ id: "a", state: "running", progress: { done: 2, total: 4 } })];
        out.push(await read(), await read());
        jobs = [job({ id: "a", state: "done" }), job({ id: "b", state: "queued" })];
        out.push(await read(), await read());
        return out;
        """,
    )
    assert shown == [
        0,
        0,
        0,
        1,
        1,
        2,
        2,
    ]  # nothing while idle; once per step and once per job that ends or waits


@needs_node
def test_the_pages_hear_of_a_job_that_started_and_ended_between_two_reads_of_the_closed_panel():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        let timer = null;
        window.setInterval = (callback) => { timer = callback; return 1; };
        let heard = 0;
        document.addEventListener("cl:queue", () => { heard += 1; });
        panel.hidden = true;
        await start([job({ id: "a", state: "done" })]);
        const read = async () => { for (let n = 0; n < 5; n += 1) timer(); await settle(); return heard; };
        const out = [await read()];
        jobs = [job({ id: "b", state: "done" }), job({ id: "a", state: "done" })];  // b never showed as running
        out.push(await read(), await read());
        return out;
        """,
    )
    assert shown == [0, 1, 1]


@needs_node
def test_a_running_job_with_an_estimate_says_the_time_left_and_one_without_it_or_waiting_does_not():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const running = { state: "running", progress: { done: 1, total: 4 } };
        await start([job({ id: "r", ...running, eta_seconds: 90 }), job({ id: "n", ...running, eta_seconds: null }),
          job({ id: "w", state: "queued", eta_seconds: 90 })]);
        return list.querySelectorAll(".activity-row")
          .map((row) => row.querySelector(".activity-phase")?.textContent ?? null);
        """,
    )
    assert shown == ["about 2 min left", None, None]


@needs_node
def test_every_row_opens_where_its_job_shows_whatever_its_state():
    shown = dom_run(
        MODULE,
        """
        const of = (kind, state = "done", project = "p0001") => mod.jobHref({ id: "j9", kind, project, state });
        return [of("ml_train"), of("learn_and_suggest"), of("ml_measure"), of("ml_train", "running"), of("ml_train", "done", null), of("unknown"),
          of("ml_embed"), of("curation_map", "queued"), of("ml_install_extra", "done", null), of("ml_export_model"),
          mod.jobHref({ id: "j9", kind: "import_project", project: null, state: "done", result: { project: "p0007" } }),
          mod.jobHref({ id: "j9", kind: "ml_export_model", project: "p0001", state: "done", params: { model: 3 } }),
          of("curation_health")];
        """,
    )
    assert shown == [
        "#/p/p0001/models/runs?run=j9",
        "#/p/p0001/models/runs?run=j9",  # a learn opens its own run, not the latest
        "#/p/p0001/evaluate",
        "#/p/p0001/models/runs?run=j9",  # a running training opens its run too
        None,
        None,
        "#/p/p0001/data?tab=map",  # the embeddings and the map show on the Map tab
        "#/p/p0001/data?tab=map",
        "#/settings/components",  # a job of the application
        "#/p/p0001/models/versions",
        "#/p/p0007/overview",  # the project the import made
        "#/p/p0001/models/versions?version=3",  # an export of a model opens the version it exports
        "#/p/p0001/data?tab=curation",  # a check shows on Curation
    ]


@needs_node
def test_a_finished_export_says_how_many_images_it_wrote_and_where():
    shown = dom_run(
        MODULE,
        """
        const ended = (kind, result) => mod.jobRow({ id: "j9", kind, project: "p0001", state: "done", result });
        const row = ended("export_dataset", { folder: "/out/coco", counts: { images: 126 } });
        const archive = ended("export_project", { file: "Parts.zip" });
        const said = (node) => node.querySelectorAll(".activity-phase").map((span) => span.textContent);
        const path = row.querySelector(".path-text").textContent;
        const model = mod.jobRow({ id: "j8", kind: "ml_export_model", project: "p0001", state: "running",
          params: { model: 3 } });
        return [said(row)[0], said(archive)[0], said(model), path, archive.querySelectorAll(".path-text").length];
        """,
    )
    assert shown[:2] == ["ui.activity.result.exported", "ui.activity.result.file"]
    assert "ui.activity.result.version" in shown[2]
    assert shown[3] == "/out/coco"  # the whole folder, written out with Copy path
    assert shown[4] == 0  # a file of a project has no folder


@needs_node
def test_a_waiting_export_names_its_folder_so_rows_of_one_kind_differ():
    shown = dom_run(
        MODULE,
        """
        const row = (state) => mod.jobRow({ id: "j1", kind: "export_dataset", project: "p0001", state, params: { folder: "/out/coco" } });
        const lines = (node) => node.querySelectorAll(".activity-phase").map((span) => span.textContent);
        return [lines(row("queued")), lines(row("running")), lines(row("failed"))];
        """,
    )
    assert shown == [["ui.activity.export_to"], ["ui.activity.export_to"], []]


def test_every_state_and_filter_of_the_activity_has_a_text_in_both_languages():
    for language in ("en", "pt"):
        words = texts(language)
        assert words["ui.activity.restarted"] and words["ui.models.run.restarted"]
        assert all("{done}" in words[key] and "{total}" in words[key] for key in RESUMED)
        for ended in (
            "restarted_ended",
            "resumed_ended",
            "resumed_epochs_ended",
        ):  # a stopped run promises none
            assert "version" not in words[f"ui.models.run.{ended}"]
            assert "versão" not in words[f"ui.models.run.{ended}"]
        for name in ("all", "active", "done", "failed", "versions"):
            assert words[f"ui.activity.filter.{name}"]
        for state in ("done", "failed", "cancelled"):
            assert words[f"ui.models.state.{state}"]


def test_the_step_of_a_job_is_a_second_line_in_the_style_sheet():
    css = read_static("css", "shell.css")
    assert ".activity-phase {" in css and ".activity-bar {" in css and ".activity-error {" in css
    assert (
        ".activity-page-list .activity-phase { display: inline; }" in css
    )  # the result, time and date share a line


@needs_node
def test_a_component_job_names_the_component_and_its_error_names_it_too():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const failed = job({ kind: "ml_install_extra", project: null, state: "failed", params: { extra: "sam" },
          error_code: "extra_install_offline", error_params: { component: { en: "SAM 2.1", pt: "SAM 2.1" } } });
        const unknown = job({ kind: "ml_install_extra", project: null, params: { extra: "custom" } });
        return [failed, unknown].map((item) => kindText(mod.jobRow(item)));
        """,
    )
    assert shown[0].startswith("Install of SAM 2.1") and "No connection for SAM 2.1" in shown[0]
    assert shown[1].startswith("Install of custom")


@needs_node
def test_the_panel_and_its_button_are_written_again_when_the_language_changes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([]);
        list.replaceChildren();
        button.setAttribute("title", "old language");
        document.dispatchEvent(new CustomEvent("cl:language"));
        return { heading: list.querySelector(".menu-group")?.textContent };
        """,
    )
    assert shown == {"heading": "Running and waiting"}


@needs_node
def test_the_tooltip_of_the_button_hides_while_the_panel_is_open():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([job({ id: "a", state: "running" }), job({ id: "b", state: "queued" })]);
        const draw = () => { document.dispatchEvent(new CustomEvent("cl:language")); return button.getAttribute("title"); };
        panel.hidden = true;
        const closed = draw();
        panel.hidden = false;
        return { closed, open: draw() };
        """,
    )
    assert shown == {"closed": "2 running", "open": None}


@needs_node
def test_a_pause_that_would_start_again_asks_first_and_a_paused_job_shows_what_it_kept():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const asking = mod.pauseJob({ id: "j1", kind: "import_images", state: "running", pausable: false });
        await settle();
        const dialog = document.querySelector("dialog");
        const said = dialog.textContent;
        dialog.querySelector(".dialog-foot .btn-danger").click();
        const agreed = await asking;
        const quiet = await mod.pauseJob({ id: "j2", state: "running", pausable: true });
        await start([job({ id: "j3", state: "cancelled", resumable: true, progress: { done: 3, total: 8 } })]);
        return {
          said: said.includes("ui.activity.pause_restarts"), agreed, quiet,
          asked: calls.filter((url) => url.endsWith("/cancel")),
          states: ["cancelled", "failed"].flatMap((state) => [mod.shownState({ state, resumable: true }), mod.shownState({ state })]),
          row: rows()[0],
        };
        """,
    )
    assert shown["said"] and shown["agreed"] and shown["quiet"]
    assert shown["asked"] == ["/api/jobs/j1/cancel", "/api/jobs/j2/cancel"]
    assert shown["states"] == ["paused", "cancelled", "paused", "failed"]  # interrupted, it can go on as well
    assert shown["row"]["tail"] == "Paused" and shown["row"]["text"].endswith("Kept 3 of 8")


@needs_node
def test_a_paused_training_shows_the_epochs_it_kept_and_the_epoch_resume_starts():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const paused = (done) => job({ id: "j3", kind: "train", state: "cancelled", resumable: true, progress: { done, total: 20, unit: "epochs", phase: "train" } });
        const live = (unit) => mod.liveRow(job({ kind: "ml_train", state: "running", progress: { done: 3, total: 12, unit } })).querySelector("button").getAttribute("title");
        return [mod.endedRow(paused(3)).textContent, mod.endedRow(paused(0)).textContent, live("batches"), live("images")];
        """,
    )
    assert "Kept 3 of 20 epochs, next 4" in shown[0]
    assert "Kept 0 of 20 epochs, next 1" in shown[1]  # a pause in the first epoch keeps none, and says so
    assert (
        shown[2] == "ui.activity.pause_epochs" and shown[3] is None
    )  # only a training warns its epoch starts again


@needs_node
def test_a_resumed_job_that_loads_its_model_shows_the_step_and_no_count():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const progress = { done: 0, total: 0, unit: "items", phase: "load", kept: 0 };
        await start([job({ kind: "train", state: "running", resumed: 1, progress })]);
        return { row: rows()[0], bar: list.querySelector("progress") !== null };
        """,
    )
    text = shown["row"]["text"]
    assert "Loading the model" in text and "Started again" in text and " of " not in text
    assert not shown["bar"]
