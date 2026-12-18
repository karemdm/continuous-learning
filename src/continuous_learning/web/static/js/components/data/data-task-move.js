/**
 * The task of the selected images: a button of the selection bar that moves them to the end of a task that exists or
 * makes a new task of them (a selection, the result of a filter or of a saved view). The images leave the task they
 * were in, since an image is in one task, and a task left without images goes away.
 * @module components/data/data-task-move
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { showToast } from "../../shell/toast.js";
import { createTaskFields } from "../task-fields.js";
import { refreshData } from "./data-review.js";

/**
 * Add the button to the selection bar.
 * @param {Object} s - the state of the page.
 */
export function buildTaskMove(s) {
  const label = t("ui.data.task_move.button");
  const button = el("button", { type: "button", class: "btn btn-secondary btn-sm", id: "selection-task" }, icon("tasks"), el("span", { "data-i18n": "ui.data.task_move.button", text: label }));
  button.addEventListener("click", () => openTaskMove(s));
  s.q("#selection-bar").insertBefore(button, s.q("#selection-remove"));
}

const NEW_TASK = "new";

/**
 * Show what the API answered: a toast, then the page read again (each image names its task, each job its range).
 * @param {Object} s - the state of the page.
 * @param {string} key - the text of the toast.
 * @param {{name: string}} task - the task that got the images.
 * @param {number} count - how many images were selected.
 */
function afterMove(s, key, task, count) {
  showToast(t(key, { count, name: task.name }), { kind: "ok" });
  refreshData(s);
}

/**
 * Write a refusal of the API under the field it is about, or under the dialog.
 * @param {Object} fields - the name and images per job (`createTaskFields`).
 * @param {HTMLElement} failure - where a refusal that is not about a field goes.
 * @param {unknown} error - what was thrown.
 * @returns {boolean} false, which keeps the dialog open.
 */
function refused(fields, failure, error) {
  if (!(error instanceof ApiError)) {
    throw error;
  }
  if (!fields.showError(error, errorText(error))) {
    failure.textContent = errorText(error);
  }
  return false;
}

/**
 * Send the move (to a task that exists) or the new task to the API.
 * @param {Object} s - the state of the page.
 * @param {string[]} ids - the selected images.
 * @param {{target: HTMLSelectElement, fields: Object, failure: HTMLElement}} parts - the controls of the dialog.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when a field is wrong or the API refused.
 */
export async function moveSelected(s, ids, { target, fields, failure }) {
  failure.textContent = "";
  const type = encodeURIComponent(s.project.type);
  try {
    if (target.value !== NEW_TASK) {
      const task = await api(`/api/projects/${s.project.id}/tasks/${target.value}/images?type=${type}`, { method: "POST", body: { image_ids: ids }, quiet: true });
      afterMove(s, "ui.data.task_move.moved", task, ids.length);
      return undefined;
    }
    if (!fields.validate()) {
      return false;
    }
    const { task_name: name, job_size } = fields.values();
    const task = await api(`/api/projects/${s.project.id}/tasks/from-images?type=${type}`, { method: "POST", body: { image_ids: ids, name, job_size }, quiet: true });
    fields.remember();
    afterMove(s, "ui.data.task_move.done", task, task.images);
    return undefined;
  } catch (error) {
    return refused(fields, failure, error);
  }
}

/**
 * Build the menu of where the images go: a new task, then every task of the project.
 * @param {Object[]} tasks - the tasks of the project.
 * @returns {HTMLSelectElement} the menu.
 */
function targetSelect(tasks) {
  return el(
    "select",
    { class: "input", id: "move-task-target" },
    el("option", { value: NEW_TASK, text: t("ui.data.task_move.new") }),
    ...tasks.map((task) => el("option", { value: String(task.id), text: task.name })),
  );
}

/**
 * Open the dialog that moves the selected images to a task.
 * @param {Object} s - the state of the page.
 */
function openTaskMove(s) {
  const ids = s.grid.selectedIds();
  const tasks = s.tasks ?? [];
  const fields = createTaskFields({ projectId: s.project.id, tasks, images: ids.length, idPrefix: "move-task" });
  const failure = el("p", { class: "field-error", role: "alert" });
  const target = targetSelect(tasks);
  const where = el("div", { class: "field" }, el("label", { class: "field-label", for: target.id, text: t("ui.data.task_move.target") }), target);
  const body = el("div", { class: "form" }, el("p", { text: t("ui.data.task_move.body", { count: ids.length }) }), where, fields.element, failure);
  const dialog = openDialog({
    title: t("ui.data.task_move.title", { count: ids.length }),
    body,
    initialFocus: "#move-task-target",
    actions: [{ label: t("ui.data.task_move.confirm"), kind: "primary", onClick: () => moveSelected(s, ids, { target, fields, failure }) }],
  });
  const confirm = dialog.element.querySelector(".dialog-foot .btn-primary");
  target.addEventListener("change", () => {
    fields.element.hidden = target.value !== NEW_TASK;  // a task that exists keeps its name and images per job
    confirm.textContent = t(target.value === NEW_TASK ? "ui.data.task_move.confirm" : "ui.data.task_move.move");
  });
}
