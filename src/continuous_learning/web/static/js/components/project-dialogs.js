/**
 * Dialogs of a project: New project, Edit (name and description) and Delete.
 *
 * The forms check nothing themselves: the API answers with an error code (`name_empty`, `name_taken`,
 * `name_too_long`) and the dialog writes the translated text next to the field that caused it, so the
 * rules live only on the server. Enter in a text field presses the main button; the first field has the focus.
 * @module components/project-dialogs
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";

/** Tasks shown in the New project dialog; only the first one can be chosen in this version. */
const TASKS = [
  { id: "classification", title: "ui.task.classification.title", hint: "ui.task.classification.hint", ready: true },
  { id: "detection", title: "ui.task.detection.title", hint: "ui.task.detection.hint", ready: false },
  { id: "segmentation", title: "ui.task.segmentation.title", hint: "ui.task.segmentation.hint", ready: false },
  { id: "anomaly", title: "ui.task.anomaly.title", hint: "ui.task.anomaly.hint", ready: false },
];

/**
 * Build a labelled field with room for its error text.
 * @param {Object} options - the field.
 * @param {string} options.id - the id of the control (unique in the dialog).
 * @param {string} options.label - the (translated) label.
 * @param {string} options.value - the starting value.
 * @param {boolean} [options.multiline=false] - a text area instead of a one-line input.
 * @returns {{row: HTMLElement, input: HTMLElement, error: HTMLElement}} the row to add, the control and the
 *   element that receives the error text.
 */
function makeField({ id, label, value, multiline = false }) {
  const error = el("p", { id: `${id}-error`, class: "field-error", role: "alert" });
  const props = { id, class: "input", "aria-describedby": error.id, autocomplete: "off" };
  const input = multiline
    ? el("textarea", { ...props, rows: "3" })
    : el("input", { ...props, type: "text" });
  input.value = value;
  const row = el("div", { class: "field" }, el("label", { class: "field-label", for: id, text: label }), input, error);
  return { row, input, error };
}

/**
 * Show (or clear) the error of a field.
 * @param {{input: HTMLElement, error: HTMLElement}} field - the field.
 * @param {string} message - the translated text; empty clears the error.
 */
function setFieldError(field, message) {
  field.error.textContent = message;
  if (message) {
    field.input.setAttribute("aria-invalid", "true");
  } else {
    field.input.removeAttribute("aria-invalid");
  }
}

/**
 * Make Enter in a one-line field press the main button of the dialog.
 * @param {HTMLElement} body - the body of the dialog.
 */
function submitOnEnter(body) {
  body.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && event.target instanceof HTMLInputElement && event.target.type !== "button") {
      event.preventDefault();
      body.closest("dialog").querySelector(".dialog-foot .btn-primary").click();
    }
  });
}

/**
 * Write an error of the API where it belongs: in the field, or in the line of the dialog.
 * @param {ApiError} error - the error.
 * @param {Object} places - where each kind goes.
 * @param {{input: HTMLElement, error: HTMLElement}} places.name - the name field.
 * @param {{input: HTMLElement, error: HTMLElement}} [places.description] - the description field.
 * @param {HTMLElement} places.general - the line for errors that belong to no field.
 */
function placeError(error, { name, description, general }) {
  const text = errorText(error);
  const lengths = { name: name.input.value.trim().length, description: description?.input.value.trim().length };
  if (error.code === "name_empty" || error.code === "name_taken") {
    setFieldError(name, text);
    name.input.focus();
  } else if (error.code === "name_too_long") {
    const field = description && error.params.length !== lengths.name ? description : name;
    setFieldError(field, text);
    field.input.focus();
  } else {
    general.textContent = text;
  }
}

/**
 * Open the New project dialog.
 * @param {Function} onCreated - called with the new project (as the API gave it) after the dialog closed.
 */
export function newProjectDialog(onCreated) {
  const name = makeField({ id: "np-name", label: t("ui.project.field.name"), value: "" });
  const description = makeField({ id: "np-description", label: t("ui.project.field.description"), value: "", multiline: true });
  const general = el("p", { class: "field-error", role: "alert" });

  const tasks = el("fieldset", { class: "tasks" }, el("legend", { class: "field-label", text: t("ui.project.field.task") }));
  for (const task of TASKS) {
    const radio = el("input", { type: "radio", name: "np-task", value: task.id, checked: task.ready, disabled: !task.ready });
    tasks.append(
      el(
        "label",
        { class: task.ready ? "task-card" : "task-card is-soon" },
        radio,
        el(
          "span",
          { class: "task-text" },
          el("strong", { text: t(task.title) }),
          el("span", { class: "muted", text: t(task.hint) }),
          task.ready ? null : el("span", { class: "chip chip-warn task-soon", text: t("ui.task.soon") }),
        ),
      ),
    );
  }

  const body = el("div", { class: "form" }, name.row, description.row, tasks, general);
  submitOnEnter(body);

  /**
   * Send the form.
   * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused it.
   */
  async function create() {
    setFieldError(name, "");
    setFieldError(description, "");
    general.textContent = "";
    const task = body.querySelector('input[name="np-task"]:checked')?.value ?? "classification";
    try {
      const project = await api("/api/projects", {
        method: "POST",
        quiet: true,
        body: { name: name.input.value, description: description.input.value, task },
      });
      window.setTimeout(() => onCreated(project), 0);
      return undefined;
    } catch (error) {
      if (!(error instanceof ApiError)) {
        throw error;
      }
      placeError(error, { name, description, general });
      return false;
    }
  }

  openDialog({
    title: t("ui.project.new_title"),
    body,
    initialFocus: "#np-name",
    actions: [{ label: t("ui.project.create"), kind: "primary", onClick: create }],
  });
}

/**
 * Open the Edit dialog (name and description of a project).
 * @param {{id: string, name: string, description: string}} project - the project.
 * @param {"name"|"description"} focus - the field that gets the focus.
 * @param {Function} onSaved - called with the project the API returned, after the dialog closed.
 */
export function editProjectDialog(project, focus, onSaved) {
  const name = makeField({ id: "ep-name", label: t("ui.project.field.name"), value: project.name });
  const description = makeField({
    id: "ep-description",
    label: t("ui.project.field.description"),
    value: project.description,
    multiline: true,
  });
  const general = el("p", { class: "field-error", role: "alert" });
  const body = el("div", { class: "form" }, name.row, description.row, general);
  submitOnEnter(body);

  /**
   * Send the changes.
   * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused them.
   */
  async function save() {
    setFieldError(name, "");
    setFieldError(description, "");
    general.textContent = "";
    try {
      const saved = await api(`/api/projects/${project.id}`, {
        method: "PATCH",
        quiet: true,
        body: { name: name.input.value, description: description.input.value },
      });
      window.setTimeout(() => onSaved(saved), 0);
      return undefined;
    } catch (error) {
      if (!(error instanceof ApiError)) {
        throw error;
      }
      placeError(error, { name, description, general });
      return false;
    }
  }

  openDialog({
    title: t("ui.project.edit_title"),
    body,
    initialFocus: focus === "description" ? "#ep-description" : "#ep-name",
    actions: [{ label: t("ui.project.save"), kind: "primary", onClick: save }],
  });
}

/**
 * Open the confirmation to delete a project.
 * @param {{id: string, name: string}} project - the project.
 * @param {Function} onDeleted - called after the dialog closed and the project is in the trash.
 */
export function deleteProjectDialog(project, onDeleted) {
  const general = el("p", { class: "field-error", role: "alert" });
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.project.delete_body", { name: project.name }) }),
    el("p", { class: "muted", text: t("ui.project.delete_recover") }),
    general,
  );

  /**
   * Delete the project.
   * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the API refused it.
   */
  async function remove() {
    general.textContent = "";
    try {
      await api(`/api/projects/${project.id}`, { method: "DELETE", quiet: true });
    } catch (error) {
      if (!(error instanceof ApiError)) {
        throw error;
      }
      general.textContent = errorText(error);
      return false;
    }
    showToast(t("ui.project.deleted", { name: project.name }), { kind: "ok" });
    window.setTimeout(() => onDeleted(project), 0);
    return undefined;
  }

  openDialog({
    title: t("ui.project.delete_title", { name: project.name }),
    body,
    actions: [{ label: t("ui.project.delete_confirm"), kind: "danger", onClick: remove }],
  });
}
