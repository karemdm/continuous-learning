# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, read_static

from continuous_learning.core.errors import texts
from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "task-list.js")
COMPONENTS = json.dumps(STATIC_DIR.joinpath("js", "components").as_uri() + "/")

# one task of two jobs on the server; every change is answered as done
SETUP = """
globalThis.location = { hash: "" };
localStorage.setItem("cl.project", "p0001");
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
const region = document.createElement("div");
region.id = "toasts";
document.body.append(region);
const asked = [];
globalThis.fetch = async (url, init = {}) => {
  const path = String(url);
  asked.push([init.method ?? "GET", path, init.body ? JSON.parse(init.body) : null]);
  const job = (n, more) => ({ n, images: 5, labeled: 2, first: n * 5 - 4, last: n * 5, ...more });
  const body = path.includes("/impact") ? { images: 5, labels: 2, busy: null }
    : path.includes("/jobs?") ? { jobs: [job(1, { state: "in_progress", notes: 1 }), job(2, {})] }
    : path.includes("/tasks?") ? { tasks: [{ id: 4, name: "Field", images: 10, jobs: 2, labeled: 4, created: "2026-01-01", notes: 2, incomplete: true }] }
    : init.method === "DELETE" ? { deleted: 5 } : init.method === "PATCH" ? { ...JSON.parse(init.body), id: 4 } : {};
  return { ok: true, status: 200, headers: new Headers(), json: async () => body };
};
const list = mod.createTaskList({ project: { id: "p0001", type: "detection" }, signal: new AbortController().signal, onShow() {}, onExport() {}, onChanged() {}, onTasks() {} });
document.body.append(list.element);
await list.reload();
const rows = () => [...list.element.querySelectorAll(".job-row")];
const pick = async (row, label) => {
  [...row.querySelectorAll(".menu-item")].find((item) => item.textContent.includes(label)).click();
  await tick(); await tick();
  return document.querySelector("dialog");
};
const sent = () => asked.filter(([method]) => method !== "GET").map(([method, path, body]) => [method, path, body]);
"""


@needs_node
def test_the_tasks_panel_lists_tasks_with_their_jobs_and_labels_a_job():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const task = list.element.querySelector(".task-row");
        rows()[1].querySelector('[data-key="label-4-2"]').click();
        const hashOfJob = location.hash;
        task.querySelectorAll("button").find((b) => b.textContent.includes("ui.project.tasks.label")).click();
        return { whole: location.hash, hashOfJob, read: asked.map(([, path]) => path), task: task.textContent, jobs: rows().map((row) => row.dataset.job) };
        """,
    )
    assert shown["read"] == [
        "/api/projects/p0001/tasks?type=detection",
        "/api/projects/p0001/tasks/4/jobs?type=detection",
    ]
    assert "ui.tasks.incomplete" in shown["task"]
    assert shown["jobs"] == ["1", "2"]
    assert shown["hashOfJob"] == "#/p/p0001/label/4/2"
    assert shown["whole"] == "#/p/p0001/label/4"  # the task row labels the whole task, as in Overview


@needs_node
def test_a_new_task_of_a_single_job_stays_closed_and_opens_with_its_toggle():
    shown = dom_run(
        MODULE,
        SETUP.replace("jobs: 2,", "jobs: 1,")
        + """
        const before = rows().length;
        list.element.querySelector('[data-key="toggle-4"]').click();
        await tick(); await tick();
        return { before, after: rows().length };
        """,
    )
    assert shown == {"before": 0, "after": 2}  # the stub answers two jobs: only the opening shows them


@needs_node
def test_the_images_kept_to_measure_are_said_apart_and_a_task_made_of_them_is_not_zero_of_zero():
    shown = dom_run(
        MODULE,
        SETUP.replace("labeled: 4, created", "labeled: 3, references: 4, created").replace(
            "const job = (n, more) => ({ n, images: 5,",
            "const job = (n, more) => ({ n, images: 5, references: 5,",
        )
        + """
        const cell = (row) => row.querySelector(".progress-text").textContent;
        return { task: cell(list.element.querySelector(".task-row")), job: cell(rows()[0]), bar: rows()[0].querySelector("[role=progressbar]").getAttribute("aria-valuemax") };
        """,
    )
    assert shown["task"].startswith("ui.label.progress.text") and "ui.data.count.references" in shown["task"]
    assert shown["job"] == "ui.data.count.references"  # nothing to label: not "0 of 0 labeled"
    assert shown["bar"] == "0"


@needs_node
def test_a_task_with_nothing_to_label_keeps_a_hidden_label_so_its_menu_lines_up():
    # without the Label button the menu of such a task sat in the Label column of the other rows
    shown = dom_run(
        MODULE,
        SETUP.replace("labeled: 4, created", "labeled: 0, references: 10, created")
        + """
        const actions = list.element.querySelector(".task-row .col-actions");
        return { kinds: actions.children.map((child) => child.className), hidden: actions.querySelector(".is-placeholder").getAttribute("aria-hidden"),
          buttons: actions.querySelectorAll("button").filter((b) => b.textContent.includes("ui.project.tasks.label")).length };
        """,
    )
    assert shown["kinds"] == ["btn btn-link btn-sm", "btn btn-secondary btn-sm is-placeholder", "menu"]
    assert shown["hidden"] == "true" and shown["buttons"] == 0  # nothing to click, nothing read aloud
    css = read_static("css", "data.css")
    assert ".tasks-table .col-actions .is-placeholder { visibility: hidden; }" in css
    assert ".progress-kept:only-child { font-size: inherit; color: inherit; }" in css


@needs_node
def test_deleting_a_task_or_a_job_sends_the_confirmed_count_and_renaming_sends_the_name():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const confirm = async (dialog) => {
          const said = dialog.querySelector(".dialog-body").textContent;
          asked.length = 0;
          dialog.querySelector(".dialog-foot .btn-danger").click();
          await tick();
          return [said, sent()];
        };
        asked.length = 0;
        const task = await confirm(await pick(list.element.querySelector(".task-row"), "ui.tasks.menu.delete"));
        asked.length = 0;
        const button = rows()[0].querySelector(".job-delete");  // one action: a button, not a menu
        const named = button.getAttribute("aria-label");
        button.click();
        await tick(); await tick();
        const dialog = document.querySelector("dialog");
        const impact = asked.map(([, path]) => path).filter((path) => path.includes("/impact"));
        const job = await confirm(dialog);
        const rename = await pick(list.element.querySelector(".task-row"), "ui.tasks.menu.rename");
        rename.querySelector("#rename-task-name").value = "Trip";
        asked.length = 0;
        rename.querySelector(".dialog-foot .btn-primary").click();
        await tick();
        return { task, named, impact, job, renamed: sent() };
        """,
    )
    said, deleted = shown["task"]
    assert "ui.tasks.delete.body" in said
    assert deleted == [["DELETE", "/api/projects/p0001/tasks/4?confirm=5", None]]
    assert shown["named"] == "ui.jobs.delete_named"
    assert shown["impact"] == ["/api/projects/p0001/tasks/4/impact?job=1"]
    said, deleted = shown["job"]
    assert "ui.jobs.delete.renumber" in said
    assert deleted == [["DELETE", "/api/projects/p0001/tasks/4/jobs/1?confirm=5", None]]
    assert shown["renamed"] == [["PATCH", "/api/projects/p0001/tasks/4", {"name": "Trip"}]]


@needs_node
def test_every_progress_bar_of_overview_label_and_search_has_an_accessible_name():
    # the bars had only a value text, so a screen reader said "24 of 24" with no subject
    shown = dom_run(
        MODULE,
        SETUP
        + "const component = (name) => import(new URL(name, "
        + COMPONENTS
        + """).href);
        const named = (root) => [...root.querySelectorAll('[role="progressbar"], progress')].map((bar) => bar.getAttribute("aria-label") ?? (root.querySelector(`#${bar.getAttribute("aria-labelledby")}`) ? "labelled" : null));
        const { drawGoalCard } = await component("goal-card.js");
        const goal = document.createElement("section");
        drawGoalCard(goal, { project: { id: "p1", type: "detection" }, classes: [{ id: "c1", name: "crack", color: "#f00" }], counts: { c1: 2 }, goal: 10, pace: null, unlabeled: 5 });
        const { createLabelProgress } = await component("label/label-progress.js");
        const { createTextSearch } = await component("text-search.js");
        const search = createTextSearch({ projectId: "p1", idPrefix: "ts", signal: new AbortController().signal, onResults() {}, onClear() {} });
        const { createImportCard } = await component("import-card.js");
        return { tasks: named(list.element), unnamed: mod.progressBar(1, 2).getAttribute("aria-label"), goal: named(goal),
          label: named(createLabelProgress({ classes: [] }).element), search: named(search.status), card: named(createImportCard({ onCancel() {} }).element) };
        """,
    )
    assert set(shown["tasks"]) == {"ui.progress.named"} and shown["unnamed"] == "ui.label.progress.title"
    assert "ui.goal.title: crack" in shown["goal"] and all(
        name.startswith("ui.goal.title: ") for name in shown["goal"]
    )
    assert shown["label"] == ["ui.label.progress.title"]
    assert shown["search"] == ["labelled"] and shown["card"] == ["labelled"]
    assert texts("pt")["ui.progress.named"] == "Progresso do rótulo: {name}"


@needs_node
def test_tasks_and_jobs_show_their_open_notes_as_a_chip():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const chip = (row) => row.querySelector(".notes-chip");
        const one = chip(list.element.querySelector(".task-row"));
        return [one.getAttribute("aria-label"), one.textContent, chip(rows()[0]).textContent, chip(rows()[1]), mod.notesChip(0)];
        """,
    )
    assert shown == ["ui.notes.open_count", "2", "1", None, None]


@needs_node
def test_a_job_row_has_a_menu_of_its_state_saved_with_patch():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const select = rows()[0].querySelector("select.job-state");
        const options = [...select.querySelectorAll("option")].map((option) => [option.getAttribute("value"), option.hasAttribute("selected")]);
        asked.length = 0;
        select.value = "done";
        select.dispatchEvent(new Event("change"));
        await tick();
        return [select.getAttribute("aria-label"), options, sent(), rows()[0].children.indexOf(select.parentNode)];
        """,
    )
    label, options, saved, column = shown
    assert label == "ui.jobs.state.named"
    assert options == [["new", False], ["in_progress", True], ["done", False]]
    assert saved == [["PATCH", "/api/projects/p0001/tasks/4/jobs/1", {"state": "done"}]]
    assert column == 4  # the fifth cell, which the phone layout shows


def test_the_job_states_have_their_words_and_the_phone_shows_the_state_cell():
    # the text files and the stylesheet: no runtime equivalent in Node
    assert texts("pt")["ui.jobs.state.in_progress"] == "Em andamento"
    assert texts("en")["ui.jobs.state.done"] == "Completed"
    css = read_static("css", "data.css")
    assert ".tasks-table .job-row > :nth-child(5) { display: block; }" in css and ".notes-chip {" in css


@needs_node
def test_the_tasks_the_page_just_read_are_drawn_without_reading_them_again():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const before = asked.filter(([, path]) => path.includes("/tasks?")).length;
        const tasks = await list.reload({ tasks: [{ id: 9, name: "Given", images: 3, jobs: 1, labeled: 0, created: "2026-01-01" }] });
        return [before, asked.filter(([, path]) => path.includes("/tasks?")).length, tasks.map((task) => task.name)];
        """,
    )
    assert shown == [1, 1, ["Given"]]
