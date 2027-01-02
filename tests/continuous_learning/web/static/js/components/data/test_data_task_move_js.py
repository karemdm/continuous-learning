from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.core.errors import texts

MODULE = ("components", "data", "data-task-move.js")

PAGE = """
const toasts = document.createElement("div");
toasts.id = "toasts";
document.body.append(toasts);
const requests = [];
let refuse = false;
globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(init.body) : null;
  requests.push({ url: String(url), method: init.method ?? "GET", body });
  if (refuse) {
    return { ok: false, status: 409, headers: new Headers(),
      json: async () => ({ code: "job_running", params: {}, detail: "A job is running" }) };
  }
  const moved = body ? { id: 7, name: "Task 2", images: body.image_ids.length } : {};
  return { ok: true, status: 200, headers: new Headers(), json: async () => moved };
};
const root = document.createElement("div");
const bar = document.createElement("div");
bar.id = "selection-bar";
const removeButton = document.createElement("button");
removeButton.id = "selection-remove";
bar.append(removeButton);
const more = document.createElement("ul");
more.id = "selection-more-list";
bar.append(more);
root.append(bar);
for (const id of ["data-trash", "data-empty-trash"]) {
  const button = document.createElement("button");
  button.id = id;
  root.append(button);
}
const calls = [];
const s = {
  project: { id: "p1", type: "detection" },
  q: (selector) => root.querySelector(selector),
  tasks: [{ id: 1, name: "Task 1" }, { id: 2, name: "Task 2" }],
  filter: { kind: "all", classIds: [] },
  grid: { selectedIds: () => ["i1", "i2", "i3"], reload: (f) => calls.push(["grid.reload", f]) },
  scope: { task: null, job: null },
  taskPanel: { reload: () => calls.push(["taskPanel.reload"]) },
  reviewFilter: { setCounts: () => {} },
  referenceBar: { reload: () => calls.push(["referenceBar.reload"]) },
  learn: { refresh: () => calls.push(["learn.refresh"]) },
  signal: new AbortController().signal,
};
mod.buildTaskMove(s);
const dialog = () => document.querySelector("dialog");
const settle = async () => { for (let i = 0; i < 6; i++) { await tick(); } };
const open = () => root.querySelector("#selection-task").click();
const confirm = () => dialog().querySelector(".dialog-foot .btn-primary");
"""


@needs_node
def test_the_selection_bar_makes_a_new_task_of_the_selected_images():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const order = more.children.map((node) => node.children[0].id);
        open();
        const target = dialog().querySelector("#move-task-target");
        const options = target.children.map((o) => [o.getAttribute("value"), o.textContent]);
        target.value = "new";  // the first option, as a browser selects it
        dialog().querySelector("#move-task-name").value = "Night shots";
        dialog().querySelector("#move-task-job-size").value = "2";
        const label = confirm().textContent;
        confirm().click();
        await settle();
        return { order, options, label, request: requests[0], calls: calls.map((c) => c[0]),
                 toast: toasts.textContent };
        """,
    )
    assert shown["order"] == ["selection-task"]
    assert shown["options"][:2] == [["new", "ui.data.task_move.new"], ["1", "Task 1"]]
    assert shown["label"] == "ui.data.task_move.confirm"
    assert shown["request"]["url"] == "/api/projects/p1/tasks/from-images?type=detection"
    assert shown["request"]["body"] == {"image_ids": ["i1", "i2", "i3"], "name": "Night shots", "job_size": 2}
    assert shown["calls"] == ["grid.reload", "taskPanel.reload", "referenceBar.reload", "learn.refresh"]
    assert "ui.data.task_move.done" in shown["toast"]


@needs_node
def test_the_selected_images_can_go_to_a_task_that_exists():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open();
        const target = dialog().querySelector("#move-task-target");
        const fields = dialog().querySelector(".task-fields");
        const before = fields.hidden;
        target.value = "2";
        target.dispatchEvent(new Event("change", { bubbles: true }));
        const after = [fields.hidden, confirm().textContent];
        confirm().click();
        await settle();
        return { before, after, request: requests[0], toast: toasts.textContent };
        """,
    )
    assert shown["before"] is False
    assert shown["after"] == [True, "ui.data.task_move.move"]
    assert shown["request"]["url"] == "/api/projects/p1/tasks/2/images?type=detection"
    assert shown["request"]["body"] == {"image_ids": ["i1", "i2", "i3"]}
    assert "ui.data.task_move.moved" in shown["toast"]


@needs_node
def test_a_selection_over_the_limit_of_a_call_goes_in_pieces_and_a_new_task_gets_them_all():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const many = Array.from({ length: 20001 }, (_, i) => `i${i}`);
        s.grid.selectedIds = () => many;
        open();
        dialog().querySelector("#move-task-target").value = "new";
        dialog().querySelector("#move-task-name").value = "Night shots";
        dialog().querySelector("#move-task-job-size").value = "2";
        confirm().click();
        await settle();
        await settle();
        const posted = requests.filter((r) => r.body);
        const sent = posted.map((r) => [r.url, r.body.image_ids.length, r.body.image_ids[0]]);
        return { sent, open: Boolean(dialog()) };
        """,
    )
    assert shown["sent"] == [
        ["/api/projects/p1/tasks/from-images?type=detection", 10000, "i0"],
        ["/api/projects/p1/tasks/7/images?type=detection", 10000, "i10000"],
        ["/api/projects/p1/tasks/7/images?type=detection", 1, "i20000"],
    ]
    assert shown["open"] is False


@needs_node
def test_a_refusal_is_written_in_the_dialog_and_nothing_is_read_again():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        open();
        dialog().querySelector("#move-task-target").value = "1";
        refuse = true;
        confirm().click();
        await settle();
        const errors = dialog().querySelectorAll(".field-error").map((e) => e.textContent).filter(Boolean);
        return { open: Boolean(dialog()), calls: calls.length, errors: errors.length };
        """,
    )
    assert shown["open"] is True and shown["calls"] == 0 and shown["errors"] == 1


def test_the_texts_of_the_move_exist_in_both_languages():
    assert texts("pt")["ui.data.task_move.button"] == "Mover para task"
    assert texts("en")["ui.data.task_move.title.other"] == "Move {count} images to a task"
    assert texts("pt")["ui.data.task_move.moved.other"] == "{count} imagens movidas para “{name}”."
