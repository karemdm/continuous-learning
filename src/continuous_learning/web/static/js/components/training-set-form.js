/**
 * The parts a training set dialog and the dialog of the data of a version share: the format the annotation type is
 * written in (COCO or YOLO for boxes; mask PNG with the class of each pixel or each object for polygons and masks;
 * class folders, with nothing to choose, for classification and anomaly; an images folder and a labels.csv for a project
 * with several classes per image) and the destination folder, the same field
 * as the Export dialog (new or empty, outside the workspace; a system folder is confirmed by a second click; the
 * refusal of the server about the folder is written under the field, any other one in a line of its own at the foot of
 * the dialog, and the dialog stays open).
 * @module components/training-set-form
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { isBlankPath } from "../shell/field-rules.js";
import { createFolderWarning } from "../shell/folder-warning.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { ANOMALY, BOX_TYPES, CLASSIFICATION, SHAPE_TYPES } from "../shell/types.js";
import { createPathPicker, exportFolderExample } from "./path-picker.js";

const FOLDER_KEY = "export_folder";
/** The codes of a refusal about the folder itself, written under the field; any other refusal is not the folder's. */
const FOLDER_CODE = /^(export_)?(folder|parent)_/;

/**
 * Tell whether a refusal of an export is about its folder (missing, not empty, a system folder...).
 * @param {ApiError} failure - the refusal.
 * @returns {boolean} true when the folder field is what to fix.
 */
export function aboutTheFolder(failure) {
  return FOLDER_CODE.test(failure.code ?? "");
}

/**
 * Name the preference that keeps the last export folder of a project: each project remembers its own, so a folder
 * chosen for one project is not offered to another.
 * @param {string} projectId - the project.
 * @returns {string} the name of the preference.
 */
export function exportFolderKey(projectId) {
  return `${FOLDER_KEY}:${projectId}`;
}
const FORMAT_KEY = "training_set_format";
const OUTPUT_KEY = "training_set_output";
/** The formats of a training set of boxes; the first is the default. */
const BOX_SET_FORMATS = ["coco", "yolo"];
/** The outputs of a training set of polygons and masks (always mask PNG); the first is the default. */
const SHAPE_SET_OUTPUTS = ["semantic", "instance"];
const FORMAT_TEXT = { coco: "ui.trainset.format.coco", yolo: "ui.trainset.format.yolo" };
const OUTPUT_TEXT = { semantic: "ui.export.output.semantic", instance: "ui.export.output.instance" };

/**
 * Say how a type is written when there is nothing to choose.
 * @param {string} type - the annotation type.
 * @param {boolean} sets - true when each image may have several classes (they go in a CSV).
 * @returns {string} the key of the sentence.
 */
function fixedFormat(type, sets) {
  if (sets && type === CLASSIFICATION) {
    return "ui.trainset.format.sets";
  }
  return type === ANOMALY ? "ui.trainset.format.anomaly" : "ui.trainset.format.folders";
}

/**
 * Build the format part of the request.
 * @param {string} type - the annotation type.
 * @param {{format: string|null, output: string|null}} chosen - what was chosen.
 * @returns {Object} `format` for boxes, `format` and `output` for polygons and masks, nothing for class folders.
 */
export function formatBody(type, chosen) {
  if (BOX_TYPES.has(type)) {
    return { format: chosen.format };
  }
  if (SHAPE_TYPES.has(type)) {
    return { format: "masks", output: chosen.output };
  }
  return {};
}

/**
 * Make one button of a segmented choice.
 * @param {Object} chosen - what was chosen (changed in place).
 * @param {string} key - `format` or `output`.
 * @param {string} value - the value of the button.
 * @param {string} text - its text.
 * @returns {HTMLButtonElement} the button.
 */
function segment(chosen, key, value, text) {
  const button = el("button", { type: "button", "data-value": value, "aria-pressed": String(chosen[key] === value), text });
  button.addEventListener("click", () => {
    chosen[key] = value;
    for (const other of button.parentElement.children) {
      other.setAttribute("aria-pressed", String(other === button));
    }
  });
  return button;
}

/**
 * Build the choice of the format of a type.
 * @param {string} type - the annotation type.
 * @param {boolean} [sets] - true for a project with several classes per image (written with a CSV).
 * @returns {{element: HTMLElement, chosen: {format: string|null, output: string|null}}} the block and what is chosen.
 */
export function createFormatChoice(type, sets = false) {
  const chosen = { format: null, output: null };
  const title = el("legend", { class: "field-label", text: t("ui.trainset.format.title") });
  if (BOX_TYPES.has(type)) {
    const remembered = readSetting(FORMAT_KEY, BOX_SET_FORMATS[0]);
    chosen.format = BOX_SET_FORMATS.includes(remembered) ? remembered : BOX_SET_FORMATS[0];
    const group = el("div", { class: "segmented", role: "group", "aria-label": t("ui.trainset.format.title") }, ...BOX_SET_FORMATS.map((value) => segment(chosen, "format", value, t(FORMAT_TEXT[value]))));
    return { element: el("fieldset", { class: "trainset-section" }, title, group), chosen };
  }
  if (SHAPE_TYPES.has(type)) {
    const remembered = readSetting(OUTPUT_KEY, SHAPE_SET_OUTPUTS[0]);
    chosen.output = SHAPE_SET_OUTPUTS.includes(remembered) ? remembered : SHAPE_SET_OUTPUTS[0];
    const group = el("div", { class: "segmented", role: "group", "aria-label": t("ui.trainset.format.output") }, ...SHAPE_SET_OUTPUTS.map((value) => segment(chosen, "output", value, t(OUTPUT_TEXT[value]))));
    return { element: el("fieldset", { class: "trainset-section" }, title, el("p", { class: "muted", text: t("ui.trainset.format.masks") }), group), chosen };
  }
  return { element: el("fieldset", { class: "trainset-section" }, title, el("p", { class: "muted", text: t(fixedFormat(type, sets)) })), chosen };
}

/**
 * Keep the format chosen for the next time.
 * @param {{format: string|null, output: string|null}} chosen - what was chosen.
 */
export function rememberFormat(chosen) {
  if (chosen.format) {
    writeSetting(FORMAT_KEY, chosen.format);
  }
  if (chosen.output) {
    writeSetting(OUTPUT_KEY, chosen.output);
  }
}

/**
 * Build the folder field, with its Browse button, its error line and the warning about system folders.
 * @param {string} id - the id of the input.
 * @param {string} projectId - the project: it decides the folder the field starts with.
 * @returns {{element: HTMLElement, input: HTMLInputElement, error: HTMLElement, warning: Object, key: string}} the field.
 */
export function createFolderField(id, projectId) {
  const key = exportFolderKey(projectId);
  const input = el("input", { class: "input", id, type: "text", autocomplete: "off", spellcheck: "false", autocapitalize: "off", value: readSetting(key, ""), placeholder: exportFolderExample(), "aria-describedby": `${id}-help ${id}-error` });
  const error = el("p", { class: "field-error", id: `${id}-error`, role: "alert" });
  const picker = createPathPicker({ input, id: `${id}-picker`, create: true, needsEmpty: true });
  const element = el("div", { class: "field trainset-folder-field" }, el("label", { class: "field-label", for: id, text: t("ui.export.folder.label") }), picker.row, picker.panel, error, el("p", { class: "muted", id: `${id}-help`, text: t("ui.export.folder.help") }));
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      document.querySelector("dialog[open] .dialog-foot .btn-primary")?.click();
    }
  });
  const general = el("p", { class: "field-error", role: "alert" });
  return { element, input, error, general, warning: createFolderWarning(), key };
}

/**
 * Send an export to the folder of the field; a refusal about the folder is written under the field, any other one
 * in the general line of the field (which the dialog places at its foot).
 * @param {Object} field - the folder field (`createFolderField`).
 * @param {string} path - the API path.
 * @param {Object} body - the body, without the folder.
 * @returns {Promise<Object|null>} the queued job, or null when the folder is empty or the server refused.
 */
export async function sendToFolder(field, path, body) {
  const { input, error, general, warning, key } = field;
  error.textContent = "";
  general.textContent = "";
  input.removeAttribute("aria-invalid");
  const typed = input.value.trim();
  if (isBlankPath(typed)) {
    error.textContent = t("ui.export.folder.empty");
    input.setAttribute("aria-invalid", "true");
    input.focus();
    return null;
  }
  try {
    const job = await api(path, { method: "POST", body: { ...body, folder: typed, confirmed: warning.confirmed(typed) }, quiet: true });
    writeSetting(key, typed);
    return job;
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    warning.note(failure, typed);
    if (!aboutTheFolder(failure)) {
      general.textContent = errorText(failure);
      return null;
    }
    error.textContent = errorText(failure);
    input.setAttribute("aria-invalid", "true");
    input.focus();
    return null;
  }
}
