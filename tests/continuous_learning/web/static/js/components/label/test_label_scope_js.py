# ruff: noqa: E501 (lines of JavaScript)
import pytest
from tests.continuous_learning.web.dom_stub import dom_run, page_script
from tests.continuous_learning.web.page_helpers import (
    label_fixture,
    needs_node,
    node_json,
    read_component,
    read_data_page,
    read_static,
)

MODULE = ("components", "label", "label-scope.js")

SCREENS = {
    "classification": ("components", "label", "label-screen.js"),
    "detection": ("components", "boxes", "box-screen.js"),
}


def screen_run(kind, script):
    """Run a script with the Label screen of a project of ``kind`` ready to open (``openLabel``)."""
    return dom_run(SCREENS[kind], page_script() + label_fixture(kind) + script)


# the server: the labels summary of the project and, asked with a task, of a task of three images, one kept to measure
SERVER = """
const asked = [];
globalThis.fetch = async (url) => {
  const path = decodeURIComponent(String(url));
  asked.push(path);
  const scope = path.includes("task=") ? { total_images: 3, labeled: globalThis.taskLabeled ?? 1, per_class: { c1: 1 }, references: 1 } : null;
  const body = { total_images: 20, labeled: 5, unlabeled: 15, per_class: { c1: 5 }, reference: { total: 6 }, scope };
  return { ok: true, status: 200, json: async () => body, headers: new Headers() };
};
"""


@needs_node
def test_a_label_address_with_no_such_task_or_job_links_back_to_the_label_of_the_project():
    """The error says what went wrong and keeps the project."""
    shown = dom_run(
        MODULE,
        """
        const page = (scoped) => {
          const root = document.createElement("div");
          for (const [tag, id] of [["p", "label-error-text"], ["div", "label-error"], ["a", "label-error-link"]]) {
            const node = document.createElement(tag);
            node.setAttribute("id", id);
            root.append(node);
          }
          root.querySelector("#label-error").hidden = true;
          mod.showLabelError(root, "No such job", "p1", scoped);
          const link = root.querySelector("#label-error-link");
          return [root.querySelector("#label-error-text").textContent, root.querySelector("#label-error").hidden, link.href, link.textContent];
        };
        return [page(true), page(false)];
        """,
    )
    scoped, project = shown
    assert scoped[:2] == ["No such job", False]
    assert scoped[2].endswith("/p1/label") and scoped[3] == "ui.next.open_label"
    assert project[2:] == ["", ""]  # the whole project: no link back to itself


@pytest.mark.parametrize("kind", ["classification", "detection"])
def test_both_label_screens_link_back_from_a_job_that_does_not_exist(kind):
    """Opened on a job the task does not have, the screen shows the error and a link to the project's Label."""
    shown = screen_run(
        kind,
        """
        const routes = labelRoutes({ over: {
          "/api/projects/p0001/tasks/5": { id: 5, name: "T" },
          "/api/projects/p0001/tasks/5/jobs": { jobs: [{ n: 1 }] } } });
        const root = await openLabel(routes, PROJECT, { task: 5, job: 9 });
        const link = root.querySelector("#label-error-link");
        return [root.querySelector("#label-error").hidden, root.querySelector("#label-error-text").textContent,
          link.href, link.textContent, root.querySelector("#label-loading").hidden];
        """,
    )
    assert shown == [False, "task_job_not_found", "#/p/p0001/label", "ui.next.open_label", True]


@needs_node
def test_the_label_scope_is_kept_per_project_as_text_and_read_back():
    names = "formatScope, parseScope"
    expression = (
        "[formatScope({task: null, job: null}), formatScope({task: 3, job: null}),"
        " formatScope({task: 3, job: 2}), parseScope('project'), parseScope(null), parseScope('7'),"
        " parseScope('7/12'), parseScope('7/x'), parseScope('')]"
    )
    seen = node_json(("components", "label", "label-scope.js"), names, expression)
    assert seen == [
        "project",
        "3",
        "3/2",
        None,
        None,
        {"task": 7, "job": None},
        {"task": 7, "job": 12},
        None,
        None,
    ]


@needs_node
def test_every_progress_counts_against_the_images_a_person_can_label():
    # the images kept to measure are not work: the project and a task leave them out
    shown = dom_run(
        MODULE,
        SERVER
        + """
        const { summary: project } = await mod.readOpening("/api/projects/p1/types/classification", null, null, [], false);
        const task = await mod.readScopeSummary("/api/projects/p1/types/classification", { task: 3, job: null });
        return [[project.total_images, project.unlabeled], [task.total_images, task.labeled, task.unlabeled, task.per_class]];
        """,
    )
    assert shown == [[14, 9], [2, 1, 1, {"c1": 1}]]


@needs_node
def test_a_place_whose_images_are_all_kept_to_measure_does_not_say_it_has_no_images_and_names_the_place():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        const { summary: project } = await mod.readOpening("/api/projects/p1/types/classification", null, null, [], false);
        const task = await mod.readScopeSummary("/api/projects/p1/types/classification", { task: 3, job: null });
        return [project.kept, task.kept, mod.noWorkKey({ kept: 200 }), mod.noWorkKey({ kept: 0 }), mod.noWorkKey({}),
          mod.noWorkKey({ kept: 2 }, { task: 3, job: null }), mod.noWorkKey({ kept: 2 }, { task: 3, job: 1 }),
          mod.noWorkKey({ kept: 0 }, { task: 3, job: 1 })];
        """,
    )
    assert shown == [
        6,
        1,
        "ui.label.all_kept",
        "ui.label.no_images",
        "ui.label.no_images",
        "ui.label.all_kept_task",
        "ui.label.all_kept_job",
        "ui.label.no_images",
    ]


def test_the_other_screens_count_their_progress_against_the_images_a_person_can_label():
    # the Label header, Overview, Data, the task rows and the jobs: whole screens that do not run in Node
    for name in ("box-screen.js", "label-screen.js"):
        assert "readOpening(" in read_component(name)
    assert "scope ? scopeNumbers(answer) : projectNumbers(answer)" in read_static(
        "js", "components", "label", "label-scope.js"
    )
    assert "labelableImages(task.images, task.references ?? 0)" in read_static(
        "js", "components", "project-summary.js"
    )
    task_list = read_static("js", "components", "task-list.js")
    assert "const total = labelableImages(images, references);" in task_list
    assert "progressCell(task.labeled, task.images, task.references ?? 0, task.name)" in task_list
    assert "labelableImages(s.projectImages," in read_data_page()
    assert "progressBar(counts.labeled, work)" in read_static("js", "components", "project-summary.js")


@needs_node
def test_a_label_screen_asks_for_the_summary_once_while_it_opens():
    """The numbers of the scope and the review buckets come from one `labels/summary`, with no list of images."""
    shown = dom_run(
        MODULE,
        SERVER
        + """
        const base = "/api/projects/p1/types/classification";
        const project = { id: "p1", type: "classification" };
        const whole = await mod.readOpening(base, project, null, ["c1"], true);
        const first = asked.splice(0);
        const job = await mod.readOpening(base, project, { task: 3, job: 2 }, ["c1"], false);
        return { first, whole: [whole.summary.total_images, whole.review.total_images], job: asked.slice(), jobTotal: job.summary.total_images };
        """,
    )
    assert shown["first"] == [
        "/api/projects/p1/types/classification/labels/summary?class_id=c1&include_reference=true"
    ]
    assert shown["whole"] == [14, 20]  # the scope counts the work; the review keeps the answer as it came
    # a task or a job: its own scope
    assert shown["job"] == ["/api/projects/p1/types/classification/labels/summary?task=3&job=2&class_id=c1"]
    assert shown["jobTotal"] == 2


@pytest.mark.parametrize("kind", ["classification", "detection"])
def test_both_label_screens_open_with_one_reading_of_the_summary(kind):
    """The numbers and the review buckets come from one opening read, with no separate review call."""
    reads = screen_run(
        kind,
        """
        await openLabel();
        await settle();
        const asked = calls.map((call) => call.url);
        return [asked.filter((url) => url.includes("/labels/summary?")).length,
          asked.filter((url) => url.includes("/suggestions/summary")).length];
        """,
    )
    assert reads == [1, 0]


def test_label_opens_the_classes_of_the_route_before_it_reads_the_summary():
    # the order of two calls inside the opening: the summary read asks for the classes of the route
    mount = read_static("js", "components", "label", "label-screen.js").split(
        "export async function mountLabel"
    )[1]
    assert mount.index("initReview(s);") < mount.index("await loadSummary(s)")


@needs_node
def test_the_job_strip_shows_the_state_and_offers_to_finish_only_a_labeled_job_not_done():
    shown = dom_run(
        MODULE,
        """
        const make = (state, unlabeled) => ({ scope: { task: 1, job: 2 }, scopeInfo: { states: { 2: state } },
          summary: { total_images: 10, unlabeled } });
        const strip = mod.createScopeStrip({ task: { name: "Task 1" }, job: 2, jobs: [1, 2, 3], state: "in_progress",
          canFinish: true, onJob() {}, onFinish() {} });
        return {
          state: strip.querySelector(".label-scope-state").textContent,
          finish: !strip.querySelector(".label-scope-finish").hidden,
          text: strip.querySelector(".label-scope-text") === null,
          can: [make("in_progress", 0), make("new", 0), make("done", 0), make("in_progress", 1)].map(mod.canFinishJob),
          whole: mod.canFinishJob({ scope: { task: 1, job: null }, scopeInfo: { states: {} }, summary: { total_images: 3, unlabeled: 0 } }),
        };
        """,
    )
    assert shown == {
        "state": "ui.jobs.state.in_progress",
        "finish": True,
        "text": True,
        "can": [True, True, False, False],
        "whole": False,
    }


@needs_node
def test_finishing_a_job_saves_the_done_state_and_draws_the_strip_again():
    shown = dom_run(
        MODULE,
        """
        const asked = [];
        globalThis.fetch = async (url, init) => {
          asked.push([String(url), init.method, init.body]);
          return { ok: true, status: 200, headers: new Headers(), json: async () => ({ task: 1, n: 2, state: "done" }) };
        };
        const toasts = document.createElement("div");
        toasts.setAttribute("id", "toasts");
        document.body.append(toasts);
        const s = { project: { id: "p1" }, scope: { task: 1, job: 2 }, scopeInfo: { states: { 2: "in_progress" } } };
        let painted = 0;
        await mod.finishJob(s, () => { painted += 1; });
        return { asked, state: s.scopeInfo.states[2], painted, toast: toasts.textContent.includes("ui.label.scope.finished") };
        """,
    )
    assert shown["asked"] == [["/api/projects/p1/tasks/1/jobs/2", "PATCH", '{"state":"done"}']]
    assert shown["state"] == "done" and shown["painted"] == 1 and shown["toast"] is True


@needs_node
def test_label_without_a_scope_reopens_the_task_chosen_last_only_while_it_has_images_to_label():
    shown = dom_run(
        MODULE,
        SERVER
        + """
        globalThis.location = { hash: "" };
        localStorage.setItem("cl.label_scope_p1", "3");
        const s = { project: { id: "p1", type: "detection" }, tasks: [{ id: 3 }], scope: null,
                    base: "/api/projects/p1/types/detection", scopeMemory: "label_scope_p1" };
        const open = (hash, asked = false) => { window.location.hash = hash; return mod.reopenScope(s, asked); };
        const seen = [await open("#/p/p1/label"), await open("#/p/p1/label?segment=review"), await open("#/p/p1/label", true)];
        globalThis.taskLabeled = 2;  // every image of the task is labeled
        document.dispatchEvent(new CustomEvent("cl:queue"));  // the API forgets the summary it kept
        seen.push(await open("#/p/p1/label"));
        s.scope = { task: 3, job: null };
        seen.push(await open("#/p/p1/label/3"));
        const kept = localStorage.getItem("cl.label_scope_p1");
        s.scope = null;
        localStorage.setItem("cl.label_scope_p1", "3/9");
        asked.length = 0;
        const fetched = globalThis.fetch;
        globalThis.fetch = async (url) => {
          if (!String(url).includes("job=9")) { return fetched(url); }
          asked.push(decodeURIComponent(String(url)));
          return { ok: false, status: 404, json: async () => ({ code: "task_job_not_found" }), headers: new Headers() };
        };
        seen.push(await open("#/p/p1/label"));
        const dropped = localStorage.getItem("cl.label_scope_p1");
        await open("#/p/p1/label");
        return { seen, kept, asked, dropped };
        """,
    )
    # a link with a segment or an image, or a request of another page, counts on the whole project
    assert shown["seen"] == [{"task": 3, "job": None}, None, None, None, None, None]
    assert shown["kept"] == "3"  # opening an address with a task does not change the choice
    # a job that is gone: its summary says so, with no read of the jobs of the task
    assert shown["asked"] == ["/api/projects/p1/types/detection/labels/summary?task=3&job=9"]
    # the stale scope is forgotten at that first answer, so the next opening does not ask again
    assert shown["dropped"] == "project"
