/**
 * The dialog that saves a project as a template: its name and description, and what is kept (the annotation
 * types, the classes with their colours and order, and the type settings), shown as the preview the New project
 * dialog will show later. Images, labels and versions are never kept, and the dialog says so.
 * @module components/template-dialogs
 */

import { ApiError, api, quietly } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { makeField, placeError, submitOnEnter, watchFields } from "./project-dialogs.js";
import { templatePreview } from "./template-preview.js";

/**
 * Save the template and say so; a refusal is written where it belongs and keeps the dialog open.
 * @param {{id: string}} project - the project.
 * @param {Object} form - the fields: `name`, `description`, `general` and `check` (the live check of the form).
 * @param {Function} [onSaved] - called with the template the API made, after the dialog closed.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the form or the API refused it.
 */
async function saveTemplate(project, form, onSaved) {
  const { name, description, general } = form;
  general.textContent = "";
  name.touched = true;
  description.touched = true;
  if (!form.check()) {
    return false;
  }
  try {
    const saved = await api("/api/templates", {
      method: "POST",
      quiet: true,
      body: { project_id: project.id, name: name.input.value, description: description.input.value },
    });
    showToast(t("ui.template.save.done", { name: saved.name }), { kind: "ok" });
    window.setTimeout(() => onSaved?.(saved), 0);
    return undefined;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    placeError(error, { name, description, general });
    return false;
  }
}

/**
 * Open the Save as template dialog.
 * @param {{id: string, name: string}} project - the project to take the template from.
 * @param {Function} [onSaved] - called with the template the API made, after the dialog closed.
 * @returns {Promise<void>} resolves when the dialog is open.
 */
export async function saveTemplateDialog(project, onSaved) {
  const draft = await quietly(api(`/api/projects/${project.id}/template-draft`, { quiet: true }));
  const name = makeField({ id: "st-name", label: t("ui.template.save.name"), value: project.name });
  const description = makeField({ id: "st-description", label: t("ui.project.field.description"), value: "", multiline: true });
  const form = { name, description, general: el("p", { class: "field-error", role: "alert" }), check: () => true };
  const body = el(
    "div",
    { class: "form" },
    el("p", { class: "muted", text: t("ui.template.save.body") }),
    draft ? templatePreview({ ...draft, description: "" }) : null,
    name.row,
    description.row,
    form.general,
  );
  submitOnEnter(body);
  const dialog = openDialog({
    title: t("ui.template.save.title", { name: project.name }),
    body,
    initialFocus: "#st-name",
    actions: [{ label: t("ui.template.save.confirm"), kind: "primary", onClick: () => saveTemplate(project, form, onSaved) }],
  });
  form.check = watchFields({ name, description, submit: () => dialog.element.querySelector(".dialog-foot .btn-primary") });
  form.check();
}
