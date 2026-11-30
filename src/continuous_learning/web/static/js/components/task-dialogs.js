/**
 * Dialogs of a task on the Data page: the one that asks the name and the images per job before files are
 * uploaded, Rename, and the confirmation to delete (which says how many images go and sends that number as
 * `confirm`, as the API requires).
 *
 * The rules (names, sizes) live on the server: its refusal is written under the field that caused it and the
 * dialog stays open.
 * @module components/task-dialogs
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { showToast } from "../shell/toast.js";
import { createTaskFields } from "./task-fields.js";

const MASKS_KEY = "import_folder_masks";  // shared with the folder dialog: one remembered choice

/**
 * Ask the name of the task and the images per job for files the person chose or dropped.
 * @param {Object} options - what to show.
 * @param {string} options.projectId - the project.
 * @param {Array<{name: string}>} options.tasks - its tasks.
 * @param {number} options.count - how many files will be sent.
 * @param {Function} options.onStart - called with `{task_name, job_size, detect_masks}` after the dialog closed.
 */
export function addFilesDialog({ projectId, tasks, count, onStart }) {
  const fields = createTaskFields({ projectId, tasks, images: count, idPrefix: "add-task" });
  const masks = el("input", { type: "checkbox", id: "add-masks", "aria-describedby": "add-masks-help" });
  masks.checked = readSetting(MASKS_KEY, "on") !== "off";
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.tasks.add.intro", { count }) }),
    fields.element,
    el("label", { class: "check", for: "add-masks" }, masks, el("span", { text: t("ui.data.folder.masks") })),
    el("p", { class: "muted", id: "add-masks-help", text: t("ui.data.folder.masks_help") }),
  );
  body.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && event.target instanceof HTMLInputElement) {
      event.preventDefault();
      body.closest("dialog").querySelector(".dialog-foot .btn-primary").click();
    }
  });

  /**
   * Check the fields and hand them over.
   * @returns {boolean|undefined} false (keeps the dialog open) when a field is wrong.
   */
  function start() {
    if (!fields.validate()) {
      return false;
    }
    fields.remember();
    writeSetting(MASKS_KEY, masks.checked ? "on" : "off");
    const values = { ...fields.values(), detect_masks: masks.checked };
    window.setTimeout(() => onStart(values), 0);
    return undefined;
  }

  openDialog({
    title: t("ui.tasks.add.title"),
    body,
    initialFocus: "#add-task-name",
    actions: [{ label: t("ui.tasks.add.confirm"), kind: "primary", onClick: start }],
  });
  fields.input.select();
}

/**
 * Open the Rename dialog.
 * @param {Object} options - what to show.
 * @param {string} options.projectId - the project.
 * @param {{id: number, name: string}} options.task - the task.
 * @param {Function} options.onSaved - called with the task the API returned, after the dialog closed.
 */
export function renameTaskDialog({ projectId, task, onSaved }) {
  const error = el("p", { class: "field-error", id: "rename-task-error", role: "alert" });
  const input = el("input", {
    class: "input",
    id: "rename-task-name",
    type: "text",
    autocomplete: "off",
    maxlength: "100",
    "aria-describedby": error.id,
    value: task.name,
  });
  const body = el("div", { class: "form" }, el("div", { class: "field" }, el("label", { class: "field-label", for: input.id, text: t("ui.tasks.field.name") }), input, error));
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      body.closest("dialog").querySelector(".dialog-foot .btn-primary").click();
    }
  });

  /**
   * Send the new name.
   * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused it.
   */
  async function save() {
    error.textContent = "";
    input.removeAttribute("aria-invalid");
    try {
      const saved = await api(`/api/projects/${projectId}/tasks/${task.id}`, { method: "PATCH", body: { name: input.value }, quiet: true });
      window.setTimeout(() => onSaved(saved), 0);
      return undefined;
    } catch (failure) {
      if (!(failure instanceof ApiError)) {
        throw failure;
      }
      error.textContent = errorText(failure);
      input.setAttribute("aria-invalid", "true");
      input.focus();
      return false;
    }
  }

  openDialog({
    title: t("ui.tasks.rename.title"),
    body,
    initialFocus: "#rename-task-name",
    actions: [{ label: t("ui.tasks.rename.save"), kind: "primary", onClick: save }],
  });
  input.select();
}

/**
 * Open the confirmation to delete a task. It reads the task again first, so the number of images in the text (and
 * sent as `confirm`) is the real one.
 * @param {Object} options - what to show.
 * @param {string} options.projectId - the project.
 * @param {{id: number, name: string}} options.task - the task.
 * @param {Function} options.onDeleted - called with the number of images removed, after the dialog closed.
 * @returns {Promise<void>} resolves when the dialog is open (or the task could not be read).
 */
export async function deleteTaskDialog({ projectId, task, onDeleted }) {
  let images;
  try {
    ({ images } = await api(`/api/projects/${projectId}/tasks/${task.id}`, { quiet: true }));
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    showToast(errorText(failure), { kind: "error" });
    onDeleted(0);  // a task that is gone: the list reads the tasks again
    return;
  }
  const error = el("p", { class: "field-error", role: "alert" });
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.tasks.delete.body", { count: images, name: task.name }) }),
    el("p", { class: "muted", text: t("ui.data.remove.keep") }),
    error,
  );

  /**
   * Delete the task with its images.
   * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused.
   */
  async function remove() {
    error.textContent = "";
    try {
      const answer = await api(`/api/projects/${projectId}/tasks/${task.id}?confirm=${images}`, { method: "DELETE", quiet: true });
      showToast(t("ui.tasks.deleted", { name: task.name, count: answer.deleted }), { kind: "ok" });
      window.setTimeout(() => onDeleted(answer.deleted), 0);
      return undefined;
    } catch (failure) {
      if (!(failure instanceof ApiError)) {
        throw failure;
      }
      error.textContent = errorText(failure);
      return false;
    }
  }

  openDialog({
    title: t("ui.tasks.delete.title", { name: task.name }),
    body,
    actions: [{ label: t("ui.tasks.delete.confirm", { count: images }), kind: "danger", onClick: remove }],
  });
}
