/**
 * Dialogs of a project: New project, Edit (name and description) and Delete.
 *
 * The forms check the name and the description while the person types (the same rules as the server, see
 * `shell/field-rules.js`): the message goes under the field and the main button stays disabled meanwhile, so
 * no request is sent that the server would refuse. The server still answers the rules it alone knows
 * (`name_taken`, ...), and the dialog writes that text next to the field that caused it.
 * Enter in a text field presses the main button; the first field has the focus.
 * @module components/project-dialogs
 */

import { ApiError, api, codeText, errorText, report } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { descriptionProblem, freeNameRule, nameKey, nameProblem } from "../shell/field-rules.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { CLASSIFICATION, loadCatalogue } from "../shell/types.js";
import { busyText, impactList, readImpact } from "./delete-impact.js";
import { startFromField } from "./template-start.js";
import { typeCard } from "./type-card.js";

/** The annotation types the dialog knows how to describe, in the order to show them (used when the catalogue
 *  cannot be read). */
const KNOWN_TYPES = [CLASSIFICATION, "detection", "segmentation", "anomaly"];

/** How long the toast with Undo stays after a project goes to the trash (milliseconds). */
const UNDO_MS = 10000;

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
export function makeField({ id, label, value, multiline = false }) {
  const error = el("p", { id: `${id}-error`, class: "field-error", role: "alert" });
  const props = { id, class: "input", "aria-describedby": error.id, autocomplete: "off" };
  const input = multiline
    ? el("textarea", { ...props, rows: "3" })
    : el("input", { ...props, type: "text" });
  input.value = value;
  const row = el("div", { class: "field" }, el("label", { class: "field-label", for: id, text: label }), input, error);
  return { row, input, error, touched: false };
}

/**
 * Check the fields once: write each problem under its field (if touched) and set the main button.
 * @param {Array<[{input: HTMLElement, error: HTMLElement, touched: boolean}, Function]>} rules - each field with the
 *   rule that checks its value.
 * @param {Function} submit - returns the main button of the dialog.
 * @returns {boolean} true when every field can be sent.
 */
function checkFields(rules, submit) {
  let valid = true;
  for (const [field, rule] of rules) {
    const problem = rule(field.input.value);
    valid = valid && problem === null;
    setFieldError(field, problem && field.touched ? codeText(problem.code, problem.params) : "");
  }
  submit().disabled = !valid;
  return valid;
}

/**
 * Check the name and the description as the person types. A problem is written under its field once the field
 * was touched (typed in or left), and the main button of the dialog is disabled while one of them is wrong.
 * @param {Object} form - the fields and the dialog.
 * @param {{input: HTMLElement, error: HTMLElement, touched: boolean}} form.name - the name field.
 * @param {{input: HTMLElement, error: HTMLElement, touched: boolean}} [form.description] - the description field.
 * @param {Function} form.submit - returns the main button of the dialog (it exists once the dialog is open).
 * @param {Function} [form.nameRule] - the check of the name (default: `nameProblem`).
 * @returns {() => boolean} the check; it returns true when both fields can be sent.
 */
export function watchFields({ name, description, submit, nameRule = nameProblem }) {
  const rules = [[name, nameRule]];
  if (description) {
    rules.push([description, descriptionProblem]);
  }
  const check = () => checkFields(rules, submit);
  for (const [field] of rules) {
    field.input.addEventListener("input", () => {
      field.touched = true;
      check();
    });
    field.input.addEventListener("blur", () => {
      field.touched = true;
      check();
    });
  }
  return check;
}

/**
 * Show (or clear) the error of a field.
 * @param {{input: HTMLElement, error: HTMLElement}} field - the field.
 * @param {string} message - the translated text; empty clears the error.
 */
export function setFieldError(field, message) {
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
 * @param {Function} [ready] - false keeps the dialog as it is (it moved the focus to what is missing).
 */
export function submitOnEnter(body, ready = () => true) {
  body.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && event.target instanceof HTMLInputElement && event.target.type !== "button") {
      event.preventDefault();
      if (ready()) {
        body.closest("dialog").querySelector(".dialog-foot .btn-primary").click();
      }
    }
  });
}

/**
 * Tell whether a type of the New project dialog is ticked; when none is, say so and put the focus on the first one.
 * @param {HTMLElement} body - the body of the dialog.
 * @param {HTMLElement} general - the line for errors that belong to no field.
 * @returns {boolean} true when at least one type is ticked.
 */
function typeChosen(body, general) {
  if (body.querySelector('input[name="np-type"]:checked')) {
    return true;
  }
  general.textContent = codeText("type_required");
  body.querySelector('input[name="np-type"]:not(:disabled)')?.focus();
  return false;
}

/**
 * Write an error of the API where it belongs: in the field, or in the line of the dialog.
 * @param {ApiError} error - the error.
 * @param {Object} places - where each kind goes.
 * @param {{input: HTMLElement, error: HTMLElement}} places.name - the name field.
 * @param {{input: HTMLElement, error: HTMLElement}} [places.description] - the description field.
 * @param {HTMLElement} places.general - the line for errors that belong to no field.
 */
export function placeError(error, { name, description, general }) {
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
 * Read the annotation types a project can have.
 * @returns {Promise<Array<{id: string}>>} the catalogue of the server, or the known types when the server cannot be
 *   asked.
 */
async function readCatalogue() {
  try {
    return await loadCatalogue();
  } catch (error) {
    return KNOWN_TYPES.map((id) => ({ id }));
  }
}

/**
 * Build the cards to choose the annotation types of a new project: none is ticked, so the type is always a choice;
 * every type can be ticked.
 * @param {Array<{id: string}>} catalogue - every type, in the order to show them.
 * @returns {HTMLElement} the fieldset.
 */
function typeCards(catalogue) {
  const cards = el(
    "fieldset",
    { class: "type-cards", "aria-describedby": "np-types-hint" },
    el("legend", { class: "field-label", text: t("ui.project.field.types") }),
    el("p", { class: "muted", id: "np-types-hint", text: t("ui.project.field.types_hint") }),
  );
  for (const item of catalogue) {
    const checkbox = el("input", { type: "checkbox", name: "np-type", value: item.id, "aria-labelledby": `np-type-${item.id}-title` });
    cards.append(typeCard({ id: item.id, input: checkbox, titleId: `np-type-${item.id}-title` }));
  }
  return cards;
}

/**
 * Build the choice of several classes per image for a new project: it shows while the classification type is
 * ticked.
 * @returns {HTMLElement} the block with the check box and its help line (hidden at first).
 */
function multiLabelField() {
  const input = el("input", { type: "checkbox", id: "np-multi-label", "aria-describedby": "np-multi-label-help" });
  return el(
    "div",
    { class: "np-multi-label", hidden: true },
    el("label", { class: "check", for: "np-multi-label" }, input, el("span", { text: t("ui.project.multi_label.label") })),
    el("p", { class: "muted", id: "np-multi-label-help", text: t("ui.project.multi_label.help") }),
  );
}

/**
 * Show the choice of several classes per image only while the classification type is ticked and the types are the
 * person's choice (a template or another project brings its own).
 * @param {Object} form - the form of `createProject`.
 */
function syncMultiLabel(form) {
  if (!form.multi) {
    return;
  }
  const ticked = form.body.querySelector(`input[name="np-type"][value="${CLASSIFICATION}"]`)?.checked === true;
  form.multi.hidden = form.cards.hidden || !ticked;
}

/**
 * Send the New project form.
 * @param {Object} form - `name`, `description`, `general`, `body`, `cards`, `multi`, `start`, `taken`, `onCreated` and
 *   `check`.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the form or the API refused it.
 */
async function createProject(form) {
  const { name, description, general, body, cards } = form;
  general.textContent = "";
  name.touched = true;
  description.touched = true;
  if (!form.check() || !cards) {
    return false;
  }
  if (!cards.hidden && !typeChosen(body, general)) {
    return false;
  }
  const types = cards.hidden ? undefined : [...body.querySelectorAll('input[name="np-type"]:checked')].map((input) => input.value);
  const multiLabel = Boolean(types?.includes(CLASSIFICATION) && body.querySelector("#np-multi-label")?.checked);
  const chosen = types ? { types, ...(multiLabel ? { multi_label: true } : {}) } : form.start?.source();
  try {
    const project = await api("/api/projects", {
      method: "POST",
      quiet: true,
      body: { name: name.input.value, description: description.input.value, ...chosen },
    });
    window.setTimeout(() => form.onCreated(project), 0);
    return undefined;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (error.code === "name_taken") {
      form.taken.add(nameKey(name.input.value));  // the name stays refused while it is not changed
    }
    placeError(error, { name, description, general });
    return false;
  }
}

/**
 * Set the main button of the New project dialog: it stays off until the types are read.
 * @param {Object} form - the form of `createProject`.
 * @param {boolean} valid - whether the fields can be sent.
 * @param {HTMLButtonElement} button - the main button.
 * @returns {boolean} true when the project can be created.
 */
function checkWhenComplete(form, valid, button) {
  button.disabled = !valid || form.cards === null;
  return valid && form.cards !== null;
}

/**
 * Add what the New project dialog needs the server for (where to start from, the types) once it is read; until then
 * the dialog is open with its name and description, and the main button is off.
 * @param {Object} form - the form of `createProject`; `cards`, `multi`, `start` and `taken` are filled here.
 */
async function fillNewProject(form) {
  const catalogue = await readCatalogue();
  const cards = typeCards(catalogue);
  const multi = multiLabelField();
  const start = await startFromField((chosen) => {
    cards.hidden = chosen;  // a template or another project brings its own types
    form.general.textContent = "";
    syncMultiLabel(form);
    form.check();
  });
  for (const name of start?.names ?? []) {
    form.taken.add(nameKey(name));
  }
  Object.assign(form, { cards, multi, start });
  form.general.before(...(start ? [start.row] : []), cards, multi);
  form.check();
}

/**
 * Open the New project dialog. It opens at once with the name field focused, so what is typed right away is kept.
 * @param {Function} onCreated - called with the new project (as the API gave it) after the dialog closed.
 * @returns {Promise<void>} resolves when the dialog is open and complete.
 */
export async function newProjectDialog(onCreated) {
  const name = makeField({ id: "np-name", label: t("ui.project.field.name"), value: "" });
  const description = makeField({ id: "np-description", label: t("ui.project.field.description"), value: "", multiline: true });
  const general = el("p", { class: "field-error", role: "alert" });
  const body = el("div", { class: "form" }, name.row, description.row, general);
  const form = { name, description, general, body, cards: null, multi: null, start: null, taken: new Set(), onCreated, check: () => true };
  // Enter with no type goes to the types, it creates nothing
  submitOnEnter(body, () => form.cards !== null && (form.cards.hidden || typeChosen(body, general)));
  // choosing a type answers the "choose at least one type" error
  body.addEventListener("change", (event) => {
    if (event.target.name === "np-type") {
      general.textContent = "";
      syncMultiLabel(form);
    }
  });

  const dialog = openDialog({
    title: t("ui.project.new_title"),
    body,
    initialFocus: "#np-name",
    actions: [{ label: t("ui.project.create"), kind: "primary", onClick: () => createProject(form) }],
  });
  const submit = () => dialog.element.querySelector(".dialog-foot .btn-primary");
  const check = watchFields({ name, description, submit, nameRule: freeNameRule(form.taken) });
  form.check = () => checkWhenComplete(form, check(), submit());
  form.check();
  await fillNewProject(form);
}

/**
 * Send the changes of the Edit form.
 * @param {Object} form - `project`, `name`, `description`, `general`, `onSaved` and `check`.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the form or the API refused them.
 */
async function saveProject(form) {
  const { name, description, general } = form;
  general.textContent = "";
  name.touched = true;
  description.touched = true;
  if (!form.check()) {
    return false;
  }
  try {
    const saved = await api(`/api/projects/${form.project.id}`, {
      method: "PATCH",
      quiet: true,
      body: { name: name.input.value, description: description.input.value },
    });
    window.setTimeout(() => form.onSaved(saved), 0);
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
  const form = { project, name, description, general, onSaved, check: () => true };

  const dialog = openDialog({
    title: t("ui.project.edit_title"),
    body,
    initialFocus: focus === "description" ? "#ep-description" : "#ep-name",
    actions: [{ label: t("ui.project.save"), kind: "primary", onClick: () => saveProject(form) }],
  });
  form.check = watchFields({ name, description, submit: () => dialog.element.querySelector(".dialog-foot .btn-primary") });
  form.check();
}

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
 * Put a project just deleted back in the list (the Undo of the toast after a delete) and say how it went.
 * @param {{id: string, name: string}} project - the project that was deleted.
 * @param {Function} onRestored - called with the project the API gave back, once it is in the list again.
 * @returns {Promise<void>} resolves when done.
 */
async function undoDelete(project, onRestored) {
  try {
    const { projects } = await api("/api/trash", { quiet: true });
    const copy = projects.find((item) => item.project_id === project.id);  // the last deleted comes first
    if (!copy) {
      throw new ApiError(404, "trash_copy_not_found", {});
    }
    const restored = await api(`/api/trash/${encodeURIComponent(copy.id)}/restore`, { method: "POST", body: {}, quiet: true });
    showToast(t("ui.trash.restored", { name: restored.name }), { kind: "ok" });
    onRestored(restored);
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
 * a job uses the project, or while that name is asked and not typed.
 * @param {Object} form - the Delete form (`purge`, `typed`, `recover`, `button` and `impact`).
 */
function syncDeleteForm(form) {
  const forever = form.purge.input.checked;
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
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.project.delete_body", { name: project.name }) }),
    impactList(impact),
    recover,
    purge.row,
    typed.row,
    general,
  );

  const form = { project, purge, typed, general, onDeleted, onRestored, impact, recover };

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
