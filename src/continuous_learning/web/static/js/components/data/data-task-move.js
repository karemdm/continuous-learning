/**
 * The task of the selected images: a button of the selection bar that makes a new task of them (a selection, the
 * result of a filter or of a saved view). The images leave the task they were in, since an image is in one task, and a
 * task left without images goes away.
 * @module components/data/data-task-move
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { showToast } from "../../shell/toast.js";
import { createTaskFields } from "../task-fields.js";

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

/**
 * Send the new task to the API and show the result.
 * @param {Object} s - the state of the page.
 * @param {string[]} ids - the selected images.
 * @param {Object} fields - the name and images per job (`createTaskFields`).
 * @param {HTMLElement} failure - where a refusal that is not about a field goes.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when a field is wrong or the API refused.
 */
export async function createTaskFrom(s, ids, fields, failure) {
  failure.textContent = "";
  if (!fields.validate()) {
    return false;
  }
  const { task_name: name, job_size } = fields.values();
  try {
    const task = await api(`/api/projects/${s.project.id}/tasks/from-images?type=${encodeURIComponent(s.project.type)}`, { method: "POST", body: { image_ids: ids, name, job_size }, quiet: true });
    fields.remember();
    showToast(t("ui.data.task_move.done", { count: task.images, name: task.name }), { kind: "ok" });
    s.taskPanel.reload();
    s.grid.reload(s.filter);  // each image now names its new task
    return undefined;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (!fields.showError(error, errorText(error))) {
      failure.textContent = errorText(error);
    }
    return false;
  }
}

/**
 * Open the dialog that makes a new task of the selected images.
 * @param {Object} s - the state of the page.
 */
function openTaskMove(s) {
  const ids = s.grid.selectedIds();
  const fields = createTaskFields({ projectId: s.project.id, tasks: s.tasks ?? [], images: ids.length, idPrefix: "move-task" });
  const failure = el("p", { class: "field-error", role: "alert" });
  const body = el("div", { class: "form" }, el("p", { text: t("ui.data.task_move.body", { count: ids.length }) }), fields.element, failure);
  openDialog({
    title: t("ui.data.task_move.title", { count: ids.length }),
    body,
    initialFocus: "#move-task-name",
    actions: [{ label: t("ui.data.task_move.confirm"), kind: "primary", onClick: () => createTaskFrom(s, ids, fields, failure) }],
  });
  fields.input.select();
}
