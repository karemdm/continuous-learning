/**
 * Restore a deleted project from the Trash. When another project has its name by now, a small dialog asks for a
 * new name, proposing the name with a number ("Name (2)"), so the project comes back without renaming the other one.
 * @module components/trash-restore
 */

import { ApiError, api, errorText, quietly } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { freeNameRule, nameKey, suggestName } from "../shell/field-rules.js";
import { t } from "../shell/i18n.js";
import { projectHref } from "../shell/routes.js";
import { showToast } from "../shell/toast.js";
import { makeField, placeError, submitOnEnter, watchFields } from "./project-dialogs.js";

/**
 * Say a project came back, with a link to open it.
 * @param {{id: string, name: string}} project - the project restored.
 */
function toastRestored(project) {
  showToast(t("ui.trash.restored", { name: project.name }), {
    kind: "ok",
    actionLabel: t("ui.project.menu.open"),
    onAction: () => window.location.assign(projectHref(project.id)),
  });
}

/**
 * Ask the server to put a copy back in the list.
 * @param {{id: string}} item - the copy in the trash.
 * @param {string|null} name - the name to restore it under, or null for its own.
 * @returns {Promise<{id: string, name: string}>} the project.
 */
function send(item, name) {
  return api(`/api/trash/${encodeURIComponent(item.id)}/restore`, { method: "POST", body: name === null ? {} : { name }, quiet: true });
}

/**
 * Send the restore under the name of the dialog and say how it went.
 * @param {Object} form - `item`, `name` (the field), `general` (the line for other errors), `check` and `reload`.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the form or the server refused it.
 */
async function restoreAs(form) {
  const { item, name, general } = form;
  general.textContent = "";
  name.touched = true;
  if (!form.check()) {
    return false;
  }
  try {
    const project = await send(item, name.input.value);
    toastRestored(project);
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    placeError(failure, { name, general });
    return false;
  }
  window.setTimeout(form.reload, 0);
  return undefined;
}

/**
 * Open the dialog that restores a project under another name.
 * @param {{id: string, name: string}} item - the copy in the trash.
 * @param {Function} reload - read the list again after the project was restored.
 * @returns {Promise<void>} resolves when the dialog is open.
 */
async function askNewName(item, reload) {
  const listed = await quietly(api("/api/projects", { quiet: true }));
  const taken = new Set((listed?.projects ?? []).map((project) => nameKey(project.name)));
  const name = makeField({ id: "tr-name", label: t("ui.trash.rename.field"), value: suggestName(item.name, taken) });
  const general = el("p", { class: "field-error", role: "alert" });
  const body = el("div", { class: "form" }, el("p", { text: t("ui.trash.rename.body", { name: item.name }) }), name.row, general);
  submitOnEnter(body);
  const form = { item, name, general, reload, check: () => true };
  const dialog = openDialog({
    title: t("ui.trash.rename.title"),
    body,
    initialFocus: "#tr-name",
    actions: [{ label: t("ui.trash.restore"), kind: "primary", onClick: () => restoreAs(form) }],
  });
  form.check = watchFields({ name, submit: () => dialog.element.querySelector(".dialog-foot .btn-primary"), nameRule: freeNameRule(taken) });
  form.check();
}

/**
 * Put a deleted project back in the list; when another project has its name, ask for a new one.
 * @param {{id: string, name: string}} item - the copy in the trash.
 * @param {Function} reload - read the list again.
 * @returns {Promise<void>} resolves when done (or when the dialog for another name is open).
 */
export async function restoreFromTrash(item, reload) {
  try {
    const project = await send(item, null);
    toastRestored(project);
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    if (failure.code === "name_taken") {
      await askNewName(item, reload);
      return;
    }
    showToast(errorText(failure), { kind: "error" });
  }
  reload();
}
