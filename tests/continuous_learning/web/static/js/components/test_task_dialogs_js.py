from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "task-dialogs.js")

SETUP = """
const calls = [];
const routes = {};
globalThis.fetch = async (path, init = {}) => {
  const method = init.method ?? "GET";
  calls.push({ method, path, body: init.body ? JSON.parse(init.body) : null });
  const hit = routes[`${method} ${path}`];
  const out = typeof hit === "function" ? hit() : hit;
  return {
    status: out?.status ?? 200,
    ok: (out?.status ?? 200) < 400,
    headers: { get: () => null },
    json: async () => out?.data ?? out ?? {},
  };
};
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const toastTexts = () => toasts.children.map((toast) => toast.textContent);
const settle = async () => { for (let i = 0; i < 6; i += 1) { await tick(); } };
const dialogOf = () => document.body.querySelector("dialog");
const press = (selector) => dialogOf().querySelector(selector).click();
const task = { id: 4, name: "Street" };
const field = (id) => dialogOf().querySelector(`#${id}`);
const impact = (over = {}) => ({ images: 12, labels: 3, references: 0, suggestions: 0, busy: "", ...over });
"""


@needs_node
def test_adding_files_hands_over_the_task_name_job_size_and_mask_choice_after_the_dialog_closes():
    code = (
        SETUP
        + """
        const started = [];
        mod.addFilesDialog({ projectId: "p1", tasks: [{ name: "Task 1" }], count: 30,
          onStart: (v) => started.push(v) });
        field("add-task-name").value = "Night";
        field("add-task-job-size").value = "10";
        field("add-task-job-size").dispatchEvent(new Event("input"));
        const plan = dialogOf().querySelector(".task-plan").textContent;
        press(".dialog-foot .btn-primary");
        await settle();
        return { started, open: dialogOf() !== null, size: localStorage.getItem("cl.job_size_p1"),
                 masks: localStorage.getItem("cl.import_folder_masks"), plan };
        """
    )
    result = dom_run(MODULE, code)
    assert result["started"] == [{"task_name": "Night", "job_size": 10, "detect_masks": True}]
    assert result["open"] is False and result["size"] == "10" and result["masks"] == "on"
    assert result["plan"] == "ui.tasks.plan.jobs"


@needs_node
def test_a_name_already_used_or_a_bad_job_size_is_written_under_its_field_and_nothing_starts():
    code = (
        SETUP
        + """
        const started = [];
        mod.addFilesDialog({ projectId: "p1", tasks: [{ name: "Task 1" }], count: 5,
          onStart: (v) => started.push(v) });
        field("add-task-name").value = "task 1";
        press(".dialog-foot .btn-primary");
        await settle();
        const taken = [field("add-task-name-error").textContent !== "",
          field("add-task-name").getAttribute("aria-invalid")];
        field("add-task-name").value = "Fresh";
        field("add-task-job-size").value = "abc";
        press(".dialog-foot .btn-primary");
        await settle();
        const size = [field("add-task-job-size-error").textContent !== "",
          field("add-task-name-error").textContent];
        return [taken, size, dialogOf() !== null, started.length];
        """
    )
    assert dom_run(MODULE, code) == [[True, "true"], [True, ""], True, 0]


@needs_node
def test_the_mask_choice_can_be_turned_off_or_left_out_of_the_dialog():
    code = (
        SETUP
        + """
        const started = [];
        mod.addFilesDialog({ projectId: "p1", tasks: [], count: 2, onStart: (v) => started.push(v) });
        field("add-task-name").value = "A";
        field("add-masks").checked = false;
        press(".dialog-foot .btn-primary");
        await settle();
        mod.addFilesDialog({ projectId: "p1", tasks: [], count: 2, onStart: (v) => started.push(v),
          masks: false });
        const offered = field("add-masks");
        field("add-task-name").value = "B";
        press(".dialog-foot .btn-primary");
        await settle();
        return [started.map((v) => v.detect_masks), offered, localStorage.getItem("cl.import_folder_masks")];
        """
    )
    assert dom_run(MODULE, code) == [[False, True], None, "off"]  # not asked: the masks stay apart


@needs_node
def test_renaming_sends_the_new_name_and_hands_over_the_saved_task():
    code = (
        SETUP
        + """
        routes["PATCH /api/projects/p1/tasks/4"] = { id: 4, name: "Night" };
        const saved = [];
        mod.renameTaskDialog({ projectId: "p1", task, onSaved: (value) => saved.push(value) });
        field("rename-task-name").value = "Night";
        press(".dialog-foot .btn-primary");
        await settle();
        return [calls[0].body, saved, dialogOf() !== null];
        """
    )
    assert dom_run(MODULE, code) == [{"name": "Night"}, [{"id": 4, "name": "Night"}], False]


@needs_node
def test_a_refused_rename_is_written_under_the_field_and_the_dialog_stays_open():
    code = (
        SETUP
        + """
        routes["PATCH /api/projects/p1/tasks/4"] = { status: 409, data: { code: "task_name_taken",
          detail: "taken" } };
        const saved = [];
        mod.renameTaskDialog({ projectId: "p1", task, onSaved: () => saved.push(1) });
        field("rename-task-name").value = "Other";
        press(".dialog-foot .btn-primary");
        await settle();
        return [dialogOf() !== null, field("rename-task-error").textContent,
          field("rename-task-name").getAttribute("aria-invalid"), saved.length];
        """
    )
    assert dom_run(MODULE, code) == [True, "taken", "true", 0]


@needs_node
def test_deleting_a_task_lists_what_goes_then_sends_the_image_count_as_the_confirmation():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/tasks/4/impact"] = impact();
        routes["DELETE /api/projects/p1/tasks/4?confirm=12"] = { deleted: 12 };
        const done = [];
        await mod.deleteTaskDialog({ projectId: "p1", task, onDeleted: (n) => done.push(n) });
        const impacts = dialogOf().querySelectorAll("[data-impact]");
        const lines = impacts.map((node) => node.getAttribute("data-impact"));
        const hold = dialogOf().querySelectorAll(".dialog-body p")
          .find((node) => node.textContent === "ui.delete.impact.hold");
        press(".dialog-foot .btn-danger");
        await settle();
        return { lines, hold: !hold.hidden, last: calls.at(-1), done, open: dialogOf() !== null,
          toast: toastTexts()[0] };
        """
    )
    result = dom_run(MODULE, code)
    assert result["lines"] == ["labels"] and result["hold"] is True
    assert result["done"] == [12] and result["open"] is False
    assert result["last"]["method"] == "DELETE" and result["last"]["path"].endswith("?confirm=12")
    assert "ui.tasks.deleted" in result["toast"]


@needs_node
def test_a_task_in_use_by_a_job_is_refused_up_front_with_the_confirm_button_disabled():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/tasks/4/impact"] = impact({ busy: "import" });
        await mod.deleteTaskDialog({ projectId: "p1", task, onDeleted() {} });
        return [dialogOf().querySelector(".btn-danger").disabled,
          dialogOf().querySelector(".field-error").textContent];
        """
    )
    assert dom_run(MODULE, code) == [True, "ui.delete.busy"]


@needs_node
def test_when_the_impact_cannot_be_read_no_dialog_opens_and_the_list_is_told_to_reload():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/tasks/4/impact"] = { status: 404, data: { code: "task_not_found",
          detail: "gone" } };
        const done = [];
        await mod.deleteTaskDialog({ projectId: "p1", task, onDeleted: (n) => done.push(n) });
        return [dialogOf(), done, toastTexts().length];
        """
    )
    assert dom_run(MODULE, code) == [None, [0], 1]


@needs_node
def test_a_refused_delete_is_written_in_the_dialog_which_stays_open_without_reporting_done():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/tasks/4/impact"] = impact();
        routes["DELETE /api/projects/p1/tasks/4?confirm=12"] = { status: 409, data: { code: "busy",
          detail: "in use" } };
        const done = [];
        await mod.deleteTaskDialog({ projectId: "p1", task, onDeleted: (n) => done.push(n) });
        press(".dialog-foot .btn-danger");
        await settle();
        return [dialogOf() !== null, dialogOf().querySelector(".field-error").textContent, done.length];
        """
    )
    assert dom_run(MODULE, code) == [True, "in use", 0]


@needs_node
def test_deleting_a_job_reads_the_impact_of_that_job_and_deletes_only_it():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/tasks/4/impact?job=2"] = impact({ images: 5, labels: 0 });
        routes["DELETE /api/projects/p1/tasks/4/jobs/2?confirm=5"] = { deleted: 5 };
        const done = [];
        await mod.deleteJobDialog({ projectId: "p1", task, job: 2, onDeleted: (n) => done.push(n) });
        const impacts = dialogOf().querySelectorAll("[data-impact]");
        const lines = impacts.map((node) => node.getAttribute("data-impact"));
        press(".dialog-foot .btn-danger");
        await settle();
        return [lines, calls.map((call) => `${call.method} ${call.path}`), done,
          toastTexts()[0].includes("ui.jobs.deleted")];
        """
    )
    lines, paths, done, toast = dom_run(MODULE, code)
    assert lines == [] and done == [5] and toast is True
    assert paths == [
        "GET /api/projects/p1/tasks/4/impact?job=2",
        "DELETE /api/projects/p1/tasks/4/jobs/2?confirm=5",
    ]


@needs_node
def test_deleting_the_last_job_says_nothing_goes_before_the_trash_is_emptied_and_no_job_moves_up():
    code = (
        SETUP
        + """
        routes["GET /api/projects/p1/tasks/4/impact?job=2"] = impact({ images: 5, labels: 0 });
        await mod.deleteJobDialog({ projectId: "p1", task: { ...task, jobs: 2 }, job: 2, onDeleted() {} });
        const nodes = dialogOf().querySelectorAll(".dialog-body li, .dialog-body p");
        return [...nodes].filter((node) => !node.closest("[hidden]")).map((node) => node.textContent);
        """
    )
    said = dom_run(MODULE, code)
    assert not any(text.startswith("ui.delete.impact") for text in said)  # the text above counts the images
    assert "ui.delete.trash_note" in said and "ui.jobs.delete.renumber" not in said
