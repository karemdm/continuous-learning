/**
 * The Delete dialog of a project: what it holds, the option to delete it for good with its caches, and the toast
 * with Undo that puts it back from the trash.
 * @module components/project-delete
 */

import { ApiError, api, errorText, report } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { busyText, impactList, readImpact } from "./delete-impact.js";
import { makeField, setFieldError } from "./project-dialogs.js";
import { restoreFromTrash } from "./trash-restore.js";

/** How long the toast with Undo stays after a project goes to the trash (milliseconds). */
const UNDO_MS = 10000;

/**
 * Build the option to delete the project for good, with its caches (off by default).
 * @returns {{row: HTMLElement, input: HTMLInputElement}} the row and its checkbox.
 */
function purgeOption() {
  const input = el("input", { type: "checkbox", id: "delete-project-purge", "aria-describedby": "delete-project-purge-hint" });
  const row = el(
    "div",
    { class: "labeled-listed" },
    el("label", { class: "check", for: input.id }, input, el("span", { text: t("ui.project.delete_purge") })),
    el("p", { class: "muted", id: "delete-project-purge-hint", text: t("ui.project.delete_purge_hint") }),
  );
  return { row, input };
}

/**
 * Tell whether the name typed is the name of the project.
 * @param {{typed: {input: HTMLInputElement}, project: {name: string}}} form - the Delete form.
 * @returns {boolean} true when it matches (ignoring spaces around it).
 */
function nameMatches(form) {
  return form.typed.input.value.trim().normalize("NFC") === form.project.name.normalize("NFC");
}

/**
 * Put a project just deleted back in the list (the Undo of the toast after a delete), the way the Trash does: when
 * another project has its name by now, a dialog asks for a new one.
 * @param {{id: string, name: string}} project - the project that was deleted.
 * @param {Function} onRestored - called with the project once it is in the list again.
 * @returns {Promise<void>} resolves when done (or when the dialog for another name is open).
 */
async function undoDelete(project, onRestored) {
  try {
    const { projects } = await api("/api/trash", { quiet: true });
    const copy = projects.find((item) => item.project_id === project.id);  // the last deleted comes first
    if (!copy) {
      throw new ApiError(404, "trash_copy_not_found", {});
    }
    await restoreFromTrash(copy, () => onRestored(project));
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
  }
}

/**
 * Let the page react to the deleted project, then say so: the toast comes after the page changed screen (a toast
 * with Undo belongs to the screen it is shown on, and leaving a screen closes it).
 * @param {Object} form - `project`, `purge`, `onDeleted` and `onRestored`.
 * @returns {Promise<void>} resolves when the toast is shown.
 */
async function announceDeleted(form) {
  const { project, purge } = form;
  await form.onDeleted(project);
  const undo = { actionLabel: t("ui.project.deleted_undo"), onAction: () => undoDelete(project, form.onRestored), timeout: UNDO_MS };
  showToast(t("ui.project.deleted", { name: project.name }), { kind: "ok", ...(purge.input.checked ? {} : undo) });
}

/**
 * Delete the project.
 * @param {Object} form - `project`, `purge`, `typed`, `general`, `onDeleted` and `onRestored`.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the name is not typed or the API refused it.
 */
async function removeProject(form) {
  const { project, purge, typed, general } = form;
  general.textContent = "";
  if (purge.input.checked && !nameMatches(form)) {
    setFieldError(typed, t("ui.project.delete_type_wrong"));
    typed.input.focus();
    return false;
  }
  try {
    await api(`/api/projects/${project.id}${purge.input.checked ? "?purge=true" : ""}`, { method: "DELETE", quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    general.textContent = errorText(error);
    return false;
  }
  window.setTimeout(() => announceDeleted(form), 0);
  return undefined;
}

/**
 * Show the name field only when the project is also deleted for good, and keep the button in step: it is off while
 * a job uses the project, or while that name is asked and not typed. The list of what it holds says that the files,
 * thumbnails and embeddings of the images go only when the project is deleted for good (the trash keeps them).
 * @param {Object} form - the Delete form (`purge`, `typed`, `recover`, `button`, `impact` and `list`).
 */
function syncDeleteForm(form) {
  const forever = form.purge.input.checked;
  const list = impactList(form.impact, !forever);
  form.list.replaceWith(list);
  form.list = list;
  form.typed.row.hidden = !forever;
  form.recover.hidden = forever;
  form.general.textContent = busyText(form.impact);
  form.button.disabled = Boolean(form.impact.busy) || (forever && !nameMatches(form));
}

/**
 * Confirm the deletion when Enter is pressed in the name field or on the option, if the button is on.
 * @param {KeyboardEvent} event - the key.
 * @param {Object} form - the Delete form.
 */
function confirmOnEnter(event, form) {
  if (event.key === "Enter" && event.target instanceof HTMLInputElement && !form.button.disabled) {
    event.preventDefault();
    form.button.click();
  }
}

/**
 * Open the confirmation to delete a project. It says what the project holds (images, labels, references and
 * suggestions) and offers to delete it for good with its caches; the name of the project is asked only for that.
 * @param {{id: string, name: string}} project - the project.
 * @param {Function} onDeleted - called after the dialog closed and the project is deleted; the toast that says so
 *   comes when what it returns (a promise, or nothing) is done.
 * @param {Function} [onRestored] - called when the toast Undo put the project back in the list.
 * @returns {Promise<void>} resolves when the dialog is open (or the project could not be read).
 */
export async function deleteProjectDialog(project, onDeleted, onRestored = () => undefined) {
  let impact;
  try {
    impact = await readImpact(`/api/projects/${project.id}/impact`);
  } catch (error) {
    report(error);
    onDeleted(project);  // a project that is gone: the page reads the projects again
    return;
  }
  const purge = purgeOption();
  const recover = el("p", { class: "muted", text: t("ui.project.delete_recover") });
  const general = el("p", { class: "field-error", role: "alert", text: busyText(impact) });
  const typed = makeField({ id: "delete-project-name", label: t("ui.project.delete_type", { name: project.name }), value: "" });
  const list = impactList(impact, true);
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.project.delete_body", { name: project.name }) }),
    list,
    recover,
    purge.row,
    typed.row,
    general,
  );

  const form = { project, purge, typed, general, onDeleted, onRestored, impact, recover, list };

  const dialog = openDialog({
    title: t("ui.project.delete_title", { name: project.name }),
    body,
    initialFocus: "#delete-project-purge",
    actions: [{ label: t("ui.project.delete_confirm"), kind: "danger", onClick: () => removeProject(form) }],
  });
  const button = dialog.element.querySelector(".btn-danger");
  form.button = button;
  syncDeleteForm(form);
  purge.input.addEventListener("change", () => syncDeleteForm(form));
  typed.input.addEventListener("input", () => {
    setFieldError(typed, "");
    syncDeleteForm(form);
  });
  body.addEventListener("keydown", (event) => confirmOnEnter(event, form));
}
