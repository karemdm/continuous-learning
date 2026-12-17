# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import STATIC_DIR, needs_node, read_static

from continuous_learning.core.errors import texts

MODULE = ("shell", "activity.js")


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
  "ui.activity.kind.ml_embed": "Preparing", "ui.activity.kind.import_images": "Import",
  "ui.activity.phase.download": "Downloading the weights", "ui.activity.waiting": "Waiting",
  "ui.activity.restarted": "Started again", "ui.activity.none": "Nothing", "ui.activity.none_here": "None here",
  "ui.activity.state.done": "Done", "ui.activity.state.failed": "Failed", "ui.activity.state.cancelled": "Cancelled",
  "ui.activity.filter.all": "All", "ui.activity.filter.active": "Active", "ui.activity.filter.done": "Done",
  "ui.activity.filter.failed": "Failed", "ui.activity.filter.versions": "Versions", "ui.activity.filter.label": "Filter",
  "ui.activity.running.one": "{count} running", "ui.activity.running.other": "{count} running",
  "ui.activity.versions.made": "m{model} made", "ui.activity.versions.made_auto": "m{model} made alone",
  "ui.activity.versions.current": "m{model} current", "ui.activity.versions.deleted": "m{model} deleted",
  "ui.activity.versions.auto_on": "auto on", "ui.activity.versions.auto_off": "auto off",
  "ui.activity.versions.none": "no history", "ui.activity.versions.no_project": "no project",
  "ui.activity.versions.unreadable": "unreadable",
  "error.disk_full": "Disk is full", "error.unknown": "Unexpected {code}",
};
let jobs = [];
const calls = [];
globalThis.fetch = async (path) => {
  const url = String(path);
  calls.push(url);
  let data = words;
  if (url.startsWith("/api/jobs")) data = { jobs };
  else if (url === "/api/projects") data = { projects: [{ id: "p0001", name: "Cracks" }] };
  else if (url.endsWith("/version-history")) {
    data = { events: [{ event: "made", type: "classification", version: 1, at: "2026-12-01T10:00:00Z", auto: true }], notes: { 1: "first" } };
  }
  return { ok: true, status: 200, headers: { get: () => null }, json: async () => data };
};
window.addEventListener = () => {};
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
const rows = () => list.children.map((row) => ({
  state: row.dataset.jobState,
  text: row.querySelector(".activity-kind").textContent,
  project: row.querySelector(".activity-project")?.textContent,
  tail: row.querySelector(".activity-state")?.textContent,
  link: row.querySelector("a")?.getAttribute("href") ?? null,
}));
const chip = (name) => document.body.querySelector(`[data-activity-filter="${name}"]`);
const job = (extra) => ({ id: "j1", kind: "ml_train", project: "p0001", state: "done", params: {}, progress: null, ...extra });
"""
)


@needs_node
def test_a_row_names_the_project_and_the_learning_not_its_preparation_and_the_step_is_a_detail():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([
          job({ id: "j1", kind: "ml_embed", state: "running", params: { learn_type: "detection" },
            progress: { phase: "download", done: 1, total: 4 } }),
          job({ id: "j2", kind: "import_images", state: "queued", project: null }),
        ]);
        return { rows: rows(), phase: list.querySelector(".activity-phase").textContent };
        """,
    )
    first, second = shown["rows"]
    assert first["text"] == "LearningDownloading the weights" and first["project"] == "Cracks"
    assert first["tail"] == "25%" and shown["phase"] == "Downloading the weights"
    assert second["text"] == "Import" and second["tail"] == "Waiting"


@needs_node
def test_a_job_that_started_again_after_a_restart_says_so():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([job({ state: "running", resumed: 1 }), job({ id: "j2", state: "done", resumed: 1 })]);
        return rows().map((row) => row.text);
        """,
    )
    assert shown[0].endswith("Started again") and "Started again" not in shown[1]


@needs_node
def test_the_button_counts_the_running_and_waiting_jobs_and_running_ones_come_first():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([
          job({ id: "a", state: "done" }), job({ id: "b", state: "queued" }), job({ id: "c", state: "running" }),
        ]);
        return { states: rows().map((row) => row.state), count: count.textContent, hidden: count.hidden,
          busy: button.dataset.state, title: button.getAttribute("title") };
        """,
    )
    assert shown["states"] == ["running", "queued", "done"]
    assert (shown["count"], shown["hidden"], shown["busy"], shown["title"]) == (
        "2",
        False,
        "busy",
        "2 running",
    )


@needs_node
def test_finished_jobs_stay_with_filters_their_error_and_a_link_to_what_they_made():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        words["error.disk_full"] = "Disk is full";
        await start([
          job({ id: "j1", state: "done", finished: "2026-12-01T10:00:00Z" }),
          job({ id: "j2", kind: "import_images", state: "done" }),
          job({ id: "j3", state: "failed", error_code: "disk_full", error_params: {} }),
          job({ id: "j4", state: "cancelled", project: null }),
          job({ id: "j5", state: "running" }),
        ]);
        const all = rows();
        const failedText = list.children[3].textContent;
        chip("failed").click();
        const failed = rows().map((row) => row.state);
        chip("active").click();
        const active = rows().map((row) => row.state);
        chip("done").click();
        const pressed = ["all", "active", "done", "failed"].map((name) => chip(name).getAttribute("aria-pressed"));
        chip("failed").click();
        await settle();
        return { links: all.map((row) => row.link), failedText, failed, active, pressed, stable: rows().length };
        """,
    )
    assert shown["links"] == [
        None,
        "#/p/p0001/models/runs?run=j1",
        "#/p/p0001/data",
        "#/p/p0001/models/runs?run=j3",
        None,
    ]
    assert "Disk is full" in shown["failedText"]
    assert shown["failed"] == ["failed", "cancelled"] and shown["active"] == ["running"]
    assert shown["pressed"] == ["false", "false", "true", "false"]


@needs_node
def test_an_empty_filter_says_so_and_a_failed_read_keeps_what_was_drawn():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await start([job({ state: "done" })]);
        chip("failed").click();
        const none = list.textContent;
        chip("all").click();
        const kept = rows().length;
        globalThis.fetch = async () => { throw new Error("offline"); };
        document.dispatchEvent(new Event("visibilitychange"));
        await settle();
        return { none, kept, after: rows().length };
        """,
    )
    assert shown == {"none": "None here", "kept": 1, "after": 1}


@needs_node
def test_the_chip_versions_reads_the_history_only_when_chosen_or_opened_never_on_a_refresh():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        project.setCurrentProject({ id: "p0001", name: "Cracks" });
        await start([]);
        const reads = () => calls.filter((url) => url.endsWith("/version-history")).length;
        const before = reads();
        chip("versions").click();
        await settle();
        const chosen = reads();
        document.dispatchEvent(new Event("visibilitychange"));
        await settle();
        return { before, chosen, afterRefresh: reads(), text: list.textContent, showing: list.dataset.showing };
        """,
    )
    assert (shown["before"], shown["chosen"], shown["afterRefresh"]) == (0, 1, 1)
    assert shown["showing"] == "versions" and "m1 made alone" in shown["text"] and "first" in shown["text"]


@needs_node
def test_the_address_of_what_a_job_made_depends_on_its_kind_and_state():
    shown = dom_run(
        MODULE,
        """
        const of = (kind, state = "done", project = "p0001") => mod.jobHref({ id: "j9", kind, project, state });
        return [of("ml_train"), of("learn_and_suggest"), of("ml_measure"), of("ml_train", "running"), of("ml_train", "done", null), of("unknown")];
        """,
    )
    assert shown == [
        "#/p/p0001/models/runs?run=j9",
        "#/p/p0001/models/runs",
        "#/p/p0001/evaluate",
        None,
        None,
        None,
    ]


def test_every_state_and_filter_of_the_activity_has_a_text_in_both_languages():
    for language in ("en", "pt"):
        words = texts(language)
        assert words["ui.activity.restarted"] and words["ui.models.run.restarted"]
        assert "version" not in words["ui.models.run.restarted_ended"]
        assert "versão" not in words["ui.models.run.restarted_ended"]
        for name in ("all", "active", "done", "failed", "label"):
            assert words[f"ui.activity.filter.{name}"]
        for state in ("done", "failed", "cancelled"):
            assert words[f"ui.activity.state.{state}"]


def test_the_runs_the_picker_the_dialogs_and_the_comparison_show_names_and_not_internal_ids():
    runs = read_static("js", "components", "run-list.js")
    assert "text: runName(run)" in runs and "text: run.job" not in runs
    picker = read_static("js", "components", "model-picker.js") + read_static(
        "js", "components", "family-card.js"
    )
    assert '"aria-labelledby": `pick-family-${item.id}-name`' in picker and "aria-disabled" not in picker
    dialogs = read_static("js", "components", "project-dialogs.js")
    assert '"aria-labelledby": `np-type-${item.id}-title`' in dialogs
    assert "...restartedNote(run)" in read_static("js", "components", "run-list.js")
    assert "ui.models.run.restarted_ended" in read_static("js", "components", "run-detail.js")


def test_the_step_of_a_job_is_a_second_line_in_the_style_sheet():
    css = read_static("css", "shell.css")
    assert ".activity-phase {" in css and ".activity-filters {" in css and ".activity-error {" in css
