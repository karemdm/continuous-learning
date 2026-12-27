/**
 * Dialogs of a task on the Data page: the one that asks the name and the images per job before files are
 * uploaded, Rename, and the confirmations to delete a task or a job (they say how many images, labels, references
 * and suggestions go and send the number of images as `confirm`, as the API requires).
 *
 * The rules (names, sizes) live on the server: its refusal is written under the field that caused it and the
 * dialog stays open.
 * @module components/task-dialogs
 */

import { ApiError, api, errorText, report } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { showToast } from "../shell/toast.js";
import { busyText, impactList, readImpact } from "./delete-impact.js";
import { MASKS_KEY } from "./folder-dialog.js";
import { createTaskFields } from "./task-fields.js";


/**
 * Check the fields of the add dialog and hand them over.
 * @param {Object} state - the dialog: `fields` (the task fields), `masks` (the checkbox), `offerMasks` (whether it is
 *   shown) and `onStart` (what to call with the values).
 * @returns {boolean|undefined} false (keeps the dialog open) when a field is wrong.
 */
function startAdd(state) {
  if (!state.fields.validate()) {
    return false;
  }
  state.fields.remember();
  if (state.offerMasks) {
    writeSetting(MASKS_KEY, state.masks.checked ? "on" : "off");
  }
  const values = { ...state.fields.values(), detect_masks: !state.offerMasks || state.masks.checked };  // not asked: masks stay apart
  window.setTimeout(() => state.onStart(values), 0);
  return undefined;
}

/**
 * Ask the name of the task and the images per job for files the person chose or dropped.
 * @param {Object} options - what to show.
 * @param {string} options.projectId - the project.
 * @param {Array<{name: string}>} options.tasks - its tasks.
 * @param {number} options.count - how many files will be sent.
 * @param {boolean} [options.masks=true] - offer to keep mask images with their photos (only for a project with a type
 *   that uses masks, and only when one of the files may be a mask).
 * @param {Function} options.onStart - called with `{task_name, job_size, detect_masks}` after the dialog closed.
 */
export function addFilesDialog({ projectId, tasks, count, onStart, masks: offerMasks = true }) {
  const fields = createTaskFields({ projectId, tasks, images: count, idPrefix: "add-task" });
  const masks = el("input", { type: "checkbox", id: "add-masks", "aria-describedby": "add-masks-help" });
  masks.checked = readSetting(MASKS_KEY, "on") !== "off";
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.tasks.add.intro", { count }) }),
    fields.element,
    ...(offerMasks ? [el("label", { class: "check", for: "add-masks" }, masks, el("span", { text: t("ui.data.folder.masks") })), el("p", { class: "muted", id: "add-masks-help", text: t("ui.data.folder.masks_help") })] : []),
  );
  body.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && event.target instanceof HTMLInputElement) {
      event.preventDefault();
      body.closest("dialog").querySelector(".dialog-foot .btn-primary").click();
    }
  });
  const state = { fields, masks, offerMasks, onStart };

  openDialog({
    title: t("ui.tasks.add.title"),
    body,
    initialFocus: "#add-task-name",
    actions: [{ label: t("ui.tasks.add.confirm"), kind: "primary", onClick: () => startAdd(state) }],
  });
  fields.input.select();
}

/**
 * Send the new name of a task.
 * @param {Object} state - the dialog: `projectId`, `task`, `onSaved`, `input` (the name field) and `error` (the
 *   paragraph under it).
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused it.
 */
async function saveName(state) {
  const { projectId, task, onSaved, input, error } = state;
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
  const state = { projectId, task, onSaved, input, error };

  openDialog({
    title: t("ui.tasks.rename.title"),
    body,
    initialFocus: "#rename-task-name",
    actions: [{ label: t("ui.tasks.rename.save"), kind: "primary", onClick: () => saveName(state) }],
  });
  input.select();
}

/**
 * Read what a delete would take; a refusal is shown and the dialog is not opened.
 * @param {string} path - the impact route.
 * @param {Function} gone - called when the task or job no longer exists (the list reads everything again).
 * @returns {Promise<Object|null>} the counts, or null when they could not be read.
 */
async function impactOrNull(path, gone) {
  try {
    return await readImpact(path);
  } catch (failure) {
    report(failure);
    gone(0);
    return null;
  }
}

/**
 * Send the delete of a task or a job.
 * @param {Object} state - the dialog: `url` (the DELETE route), `impact` (the counts), `toast` (makes the text of
 *   the toast), `done` (called with the number removed) and `error` (the paragraph for the refusal).
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused.
 */
async function sendDelete(state) {
  const { url, impact, toast, done, error } = state;
  error.textContent = "";
  try {
    const answer = await api(`${url}?confirm=${impact.images}`, { method: "DELETE", quiet: true });
    showToast(toast(answer.deleted), { kind: "ok" });
    window.setTimeout(() => done(answer.deleted), 0);
    return undefined;
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    error.textContent = errorText(failure);
    return false;
  }
}

/**
 * Open a confirmation that says what goes (the counts), sends the number of images as `confirm` and shows the
 * refusal of the server (a job of the queue using the project, for example) inside the dialog.
 * @param {Object} options - what to show.
 * @param {string} options.title - the title.
 * @param {Array<Node>} options.intro - the paragraphs before the counts (then "They hold:" when there are some).
 * @param {Object} options.impact - the counts.
 * @param {Array<Node>} options.notes - the paragraphs after the counts.
 * @param {string} options.url - the DELETE route, without the query.
 * @param {string} options.label - the text of the danger button.
 * @param {Function} options.done - called with the number of images removed, after the dialog closed.
 * @param {Function} options.toast - makes the text of the toast from the number removed.
 */
function openDeleteDialog({ title, intro, impact, notes, url, label, done, toast }) {
  const error = el("p", { class: "field-error", role: "alert", text: busyText(impact) });
  const trash = el("p", { class: "muted", text: t("ui.delete.trash_note") });  // nothing goes for good until then
  const list = impactList({ ...impact, images: 0 }, true);  // no images line: the text above counts them
  const hold = el("p", { text: t("ui.delete.impact.hold", { count: impact.images }), hidden: list.hidden });
  const body = el("div", { class: "form" }, ...intro, hold, list, trash, ...notes, error);
  const state = { url, impact, toast, done, error };
  const dialog = openDialog({ title, body, actions: [{ label, kind: "danger", onClick: () => sendDelete(state) }] });
  if (impact.busy) {  // refused up front, with the reason in words: the person is not asked to confirm in vain
    dialog.element.querySelector(".btn-danger").disabled = true;
  }
}

/**
 * Open the confirmation to delete a task. It reads what goes first, so the numbers in the text (and the image
 * count sent as `confirm`) are the real ones.
 * @param {Object} options - what to show.
 * @param {string} options.projectId - the project.
 * @param {{id: number, name: string}} options.task - the task.
 * @param {Function} options.onDeleted - called with the number of images removed, after the dialog closed.
 * @returns {Promise<void>} resolves when the dialog is open (or the task could not be read).
 */
export async function deleteTaskDialog({ projectId, task, onDeleted }) {
  const url = `/api/projects/${projectId}/tasks/${task.id}`;
  const impact = await impactOrNull(`${url}/impact`, onDeleted);
  if (impact === null) {
    return;
  }
  openDeleteDialog({
    title: t("ui.tasks.delete.title", { name: task.name }),
    intro: [el("p", { text: t("ui.tasks.delete.body", { count: impact.images, name: task.name }) })],
    impact,
    notes: [],
    url,
    label: t("ui.tasks.delete.confirm", { count: impact.images }),
    done: onDeleted,
    toast: (count) => t("ui.tasks.deleted", { name: task.name, count }),
  });
}

/**
 * Open the confirmation to delete a job: the images of that slice of the task go to the trash.
 * @param {Object} options - what to show.
 * @param {string} options.projectId - the project.
 * @param {{id: number, name: string, jobs: number}} options.task - the task of the job (`jobs`: how many it has).
 * @param {number} options.job - the job number, from 1.
 * @param {Function} options.onDeleted - called with the number of images removed, after the dialog closed.
 * @returns {Promise<void>} resolves when the dialog is open (or the job could not be read).
 */
export async function deleteJobDialog({ projectId, task, job, onDeleted }) {
  const url = `/api/projects/${projectId}/tasks/${task.id}/jobs/${job}`;
  const impact = await impactOrNull(`/api/projects/${projectId}/tasks/${task.id}/impact?job=${job}`, onDeleted);
  if (impact === null) {
    return;
  }
  openDeleteDialog({
    title: t("ui.jobs.delete.title", { n: job, name: task.name }),
    intro: [el("p", { text: t("ui.jobs.delete.body", { count: impact.images, n: job, name: task.name }) })],
    impact,
    notes: job < task.jobs ? [el("p", { class: "muted", text: t("ui.jobs.delete.renumber") })] : [],  // none after the last
    url,
    label: t("ui.jobs.delete.confirm", { count: impact.images }),
    done: onDeleted,
    toast: (count) => t("ui.jobs.deleted", { n: job, name: task.name, count }),
  });
}
