/**
 * The section "Geometry checks" of the project Settings: the thresholds of the checks of boxes, polygons and masks
 * (tiny, duplicate, cut by the edge, tiny islands), each with its default written next to it, **Save** and **Back to
 * the defaults**. They only say what the Label strip, the Data chip and the import reports show; they never change a
 * label. Shown only in a project with a type of boxes or of polygons and masks, with the fields of those types
 * (`GET/PUT .../geometry-checks`).
 * @module components/check-settings
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { BOX_TYPES, SHAPE_TYPES } from "../shell/types.js";

/**
 * The fields, in order: the key of the API, how the field shows the value (`scale`: the area is a percent of the
 * image), its range and step, whether it is a whole number, the types it is read on (`for`: the duplicates and
 * the edge are checks of boxes, the tiny pieces of masks) and the keys of its label and of its default.
 */
export const FIELDS = [
  { key: "min_area", scale: 100, min: 0, max: 100, step: "0.01", whole: false, for: [BOX_TYPES, SHAPE_TYPES], label: "ui.checks.settings.min_area", hint: "ui.checks.settings.min_area_default" },
  { key: "duplicate_iou", scale: 1, min: 0, max: 1, step: "0.01", whole: false, for: [BOX_TYPES], label: "ui.checks.settings.duplicate_iou", hint: "ui.checks.settings.duplicate_iou_default" },
  { key: "edge_margin_px", scale: 1, min: 0, max: 1000, step: "1", whole: false, for: [BOX_TYPES], label: "ui.checks.settings.edge_margin_px", hint: "ui.checks.settings.edge_margin_px_default" },
  { key: "island_pixels", scale: 1, min: 1, max: 100000000, step: "1", whole: true, for: [SHAPE_TYPES], label: "ui.checks.settings.island_pixels", hint: "ui.checks.settings.island_pixels_default" },
  { key: "island_count", scale: 1, min: 1, max: 100000, step: "1", whole: true, for: [SHAPE_TYPES], label: "ui.checks.settings.island_count", hint: "ui.checks.settings.island_count_default" },
];

/**
 * Write a threshold as its field shows it (the area as a percent, without float noise).
 * @param {{scale: number}} field - the field.
 * @param {number} value - the value of the API.
 * @returns {string} the text of the field.
 */
export function shownValue(field, value) {
  return String(Number((value * field.scale).toPrecision(6)));
}

/**
 * Read the value of a field for the API.
 * @param {{scale: number, min: number, max: number, whole: boolean}} field - the field.
 * @param {string} text - what the field holds.
 * @returns {number|null} the value of the API, or null when it is empty, not a number, out of range or not whole.
 */
export function readValue(field, text) {
  const value = Number(String(text).trim().replace(",", "."));
  if (String(text).trim() === "" || !Number.isFinite(value) || value < field.min || value > field.max) {
    return null;
  }
  if (field.whole && !Number.isInteger(value)) {
    return null;
  }
  return value / field.scale;
}

/**
 * Choose the fields a project reads: the ones of its types of boxes and of polygons and masks.
 * @param {{type: string, typeList?: Array<{id: string}>}} project - the project.
 * @returns {Array<Object>} the fields of `FIELDS` (none without such a type).
 */
export function fieldsOf(project) {
  const ids = project.typeList?.length ? project.typeList.map((item) => item.id) : [project.type];
  return FIELDS.filter((field) => field.for.some((types) => ids.some((id) => types.has(id))));
}

/**
 * Build one field: its label, the number box, the default next to it and the line of what is wrong.
 * @param {Object} field - the field of `FIELDS`.
 * @returns {{field: Object, input: HTMLInputElement, hint: HTMLElement, element: HTMLElement}} the parts.
 */
function buildField(field) {
  const id = `check-${field.key}`;
  const input = el("input", { class: "input check-input num", id, type: "number", inputmode: field.whole ? "numeric" : "decimal", min: String(field.min), max: String(field.max), step: field.step });
  const hint = el("p", { class: "muted field-hint", id: `${id}-hint` });
  input.setAttribute("aria-describedby", hint.id);
  const label = el("label", { class: "field-label", for: id, text: t(field.label) });
  return { field, input, hint, element: el("div", { class: "field check-field" }, label, input, hint) };
}

/**
 * Draw the section in its host, or hide it when the project has no type the checks read.
 * @param {HTMLElement} host - the `<section>` of the Settings page.
 * @param {Object} project - the project with its `typeList`.
 * @returns {Promise<void>} resolves when the thresholds are read and shown.
 */
export async function mountCheckSettings(host, project) {
  const fields = fieldsOf(project);
  host.hidden = fields.length === 0;
  if (host.hidden) {
    host.replaceChildren();
    return;
  }
  const url = `/api/projects/${project.id}/geometry-checks`;
  const rows = fields.map(buildField);
  const status = el("p", { class: "muted check-status", role: "status" });
  const save = el("button", { type: "button", class: "btn btn-primary", text: t("ui.checks.settings.save") });
  const reset = el("button", { type: "button", class: "btn btn-secondary", text: t("ui.checks.settings.reset") });
  const s = { url, rows, status, save, reset, limits: null, defaults: null };
  host.replaceChildren(
    el("div", { class: "section-head" }, el("h2", { class: "section-title", id: "project-checks-title", text: t("ui.checks.settings.title") })),
    el("p", { class: "muted prose", text: t("ui.checks.settings.intro") }),
    el("div", { class: "check-grid" }, ...rows.map((row) => row.element)),
    el("div", { class: "check-actions" }, save, reset, status),
  );
  host.setAttribute("aria-labelledby", "project-checks-title");
  save.addEventListener("click", () => send(s, valuesOf(s)));
  reset.addEventListener("click", () => send(s, s.defaults));
  try {
    show(s, await api(url, { quiet: true }));
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    status.textContent = errorText(error);
  }
}

/**
 * Show the thresholds and the defaults next to them.
 * @param {Object} s - the parts of the section.
 * @param {{limits: Object, defaults: Object}} answer - the answer of the API.
 */
function show(s, answer) {
  s.limits = answer.limits;
  s.defaults = answer.defaults;
  for (const row of s.rows) {
    row.input.value = shownValue(row.field, answer.limits[row.field.key]);
    row.input.removeAttribute("aria-invalid");
    row.hint.textContent = t(row.field.hint, { value: formatNumber(Number(shownValue(row.field, answer.defaults[row.field.key]))) });
  }
}

/**
 * Read the fields: the values of the API, or null when one is wrong (it is marked and says its range).
 * @param {Object} s - the parts of the section.
 * @returns {Object|null} the thresholds.
 */
function valuesOf(s) {
  const values = { ...s.limits };  // the fields of a type the project lacks keep what was saved
  let wrong = null;
  for (const row of s.rows) {
    const value = readValue(row.field, row.input.value);
    row.input.toggleAttribute("aria-invalid", value === null);
    if (value === null) {
      wrong ??= row;
    }
    values[row.field.key] = value;
  }
  if (wrong) {
    s.status.textContent = t("ui.checks.settings.wrong", { min: formatNumber(wrong.field.min), max: formatNumber(wrong.field.max) });
    wrong.input.focus();
    return null;
  }
  return values;
}

/**
 * Save thresholds and show what the server kept.
 * @param {Object} s - the parts of the section.
 * @param {Object|null} values - the thresholds (null: a field is wrong, nothing is sent).
 * @returns {Promise<void>} resolves when the API has answered.
 */
async function send(s, values) {
  if (!values) {
    return;
  }
  s.save.disabled = true;
  s.reset.disabled = true;
  try {
    show(s, await api(s.url, { method: "PUT", body: values, quiet: true }));
    s.status.textContent = t("ui.checks.settings.saved");
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    s.status.textContent = errorText(error);
  } finally {
    s.save.disabled = false;
    s.reset.disabled = false;
  }
}
