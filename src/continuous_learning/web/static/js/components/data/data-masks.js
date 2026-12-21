/**
 * The step after an upload that kept masks with their photos: the person says which class each pixel value of the
 * masks stands for (the background labels nothing) and what the labels are for, as segmentation imports do in other
 * annotation tools. A value can go to an existing class of the segmentation type or to a new one, created first.
 * @module components/data/data-masks
 */

import { ApiError, api, errorText, report } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { SHAPE_TYPES, typePath } from "../../shell/types.js";
import { KEEP_TO_MEASURE, createPurposeChooser } from "../labeled-purpose.js";

/** The choice of a value that labels nothing, and the one that creates a class. */
const BACKGROUND = "";
const NEW = "new";

/**
 * Give the colour a pixel value shows in its mask: a grey level up to 255, else the colour `r<<16 | g<<8 | b`.
 * @param {number} value - the pixel value.
 * @returns {string} a CSS colour.
 */
export function valueColour(value) {
  if (value <= 255) {
    return `rgb(${value}, ${value}, ${value})`;
  }
  return `rgb(${(value >> 16) & 255}, ${(value >> 8) & 255}, ${value & 255})`;
}

/**
 * Build the row of one pixel value: its colour and number, the images that have it and the class chosen.
 * @param {{value: number, images: number}} item - the value and its image count.
 * @param {Array<{id: string, name: string}>} classes - the classes of the segmentation type.
 * @param {Function} onChange - called after the person changes the class.
 * @returns {Object} the row: `element`, `value`, `images`, `choice()` (`""`, `"new"` or a class id) and `name()`.
 */
function valueRow(item, classes, onChange) {
  const id = `paired-value-${item.value}`;
  const select = el(
    "select",
    { class: "input", id, "aria-label": t("ui.pairedmasks.choice", { value: item.value }) },
    el("option", { value: BACKGROUND, text: t("ui.pairedmasks.background") }),
    ...classes.map((known) => el("option", { value: known.id, text: known.name })),
    el("option", { value: NEW, text: t("ui.labeled.choice.new") }),
  );
  select.value = item.value === 0 ? BACKGROUND : NEW;
  const name = el("input", {
    class: "input",
    type: "text",
    maxlength: "100",
    autocomplete: "off",
    "aria-label": t("ui.pairedmasks.name", { value: item.value }),
    value: t("ui.pairedmasks.new_name", { value: item.value }),
  });
  name.hidden = select.value !== NEW;
  select.addEventListener("change", () => {
    name.hidden = select.value !== NEW;
    onChange();
  });
  const swatch = el("span", { class: "paired-swatch", "aria-hidden": "true" });
  swatch.style.background = valueColour(item.value);
  swatch.hidden = item.value <= 255;  // a grey level is a class index: its colour tells nothing
  const element = el(
    "tr",
    {},
    el("th", { scope: "row", "data-label": t("ui.pairedmasks.col.value") }, swatch, el("span", { text: formatNumber(item.value) })),
    el("td", { class: "map-num", "data-label": t("ui.pairedmasks.col.images"), text: formatNumber(item.images) }),
    el("td", { "data-label": t("ui.pairedmasks.col.class") }, el("div", { class: "paired-class" }, select, name)),
  );
  return { element, value: item.value, images: item.images, choice: () => select.value, name: () => name.value.trim() };
}

/**
 * Count the images of each class chosen, for the table of what teaches (an image with two values counts for both).
 * @param {Array<Object>} rows - the rows of the values.
 * @param {Array<{id: string, name: string}>} classes - the classes of the segmentation type.
 * @returns {Array<{key: string, name: string, images: number}>} the images of each class, in the order of the rows.
 */
function classTotals(rows, classes) {
  const totals = new Map();
  for (const row of rows) {
    const choice = row.choice();
    if (choice === BACKGROUND) {
      continue;
    }
    const key = choice === NEW ? `new:${row.name()}` : choice;
    const name = choice === NEW ? row.name() : classes.find((item) => item.id === choice)?.name ?? choice;
    const total = totals.get(key) ?? { key, name, images: 0 };
    total.images += row.images;
    totals.set(key, total);
  }
  return [...totals.values()];
}

/**
 * Create the classes the person named (one per name, even when two values share it) and give the class of each value.
 * @param {string} base - the route of the segmentation type.
 * @param {Array<Object>} rows - the rows of the values.
 * @returns {Promise<Array<{value: number, class_id: string}>>} the class of every value that is not background.
 */
async function valueClasses(base, rows) {
  const created = new Map();
  const values = [];
  for (const row of rows) {
    let classId = row.choice();
    if (classId === BACKGROUND) {
      continue;
    }
    if (classId === NEW) {
      if (!created.has(row.name())) {
        const item = await api(`${base}/classes`, { method: "POST", quiet: true, body: { name: row.name(), color: null } });
        created.set(row.name(), item.id);
      }
      classId = created.get(row.name());
    }
    values.push({ value: row.value, class_id: classId });
  }
  return values;
}

/**
 * Do nothing: the counts of what teaches are painted when a class changes, not when the purpose does.
 */
function ignore() {}

/**
 * Create the new classes and queue the job; a refusal is written in the dialog, which stays open.
 * @param {string} base - the route of the segmentation type.
 * @param {Array<Object>} rows - the rows of the values.
 * @param {Object} purpose - the question of what the labels are for.
 * @param {HTMLElement} error - where a refusal is written.
 * @param {Function} onJob - called with the queued job.
 * @returns {Promise<boolean|undefined>} false to keep the dialog open.
 */
async function sendValues(base, rows, purpose, error, onJob) {
  error.textContent = "";
  if (rows.every((row) => row.choice() === BACKGROUND)) {
    error.textContent = t("ui.pairedmasks.none");
    return false;
  }
  if (rows.some((row) => row.choice() === NEW && row.name() === "")) {
    error.textContent = t("ui.pairedmasks.empty_name");
    return false;
  }
  try {
    const values = await valueClasses(base, rows);
    const job = await api(`${base}/paired-masks`, { method: "POST", quiet: true, body: { values, ...purpose.values() } });
    window.setTimeout(() => onJob(job), 0);
    return undefined;
  } catch (failure) {
    if (failure instanceof ApiError) {
      error.textContent = errorText(failure);
      return false;
    }
    throw failure;
  }
}

/**
 * Open the dialog with the values found.
 * @param {string} base - the route of the segmentation type.
 * @param {Array<{value: number, images: number}>} found - the pixel values and their image counts.
 * @param {Array<{id: string, name: string}>} classes - the classes of the segmentation type.
 * @param {Function} onJob - called with the queued job.
 */
function openValues(base, found, classes, onJob) {
  const error = el("p", { class: "field-error", role: "alert" });
  const purpose = createPurposeChooser({ onChange: ignore, keep: KEEP_TO_MEASURE });
  const cap = Math.max(...found.map((item) => item.images));  // an image with two values is one image
  const rows = found.map((item) => valueRow(item, classes, () => purpose.paint(classTotals(rows, classes), cap)));
  const head = el("tr", {}, ...["value", "images", "class"].map((key) => el("th", { scope: "col", text: t(`ui.pairedmasks.col.${key}`) })));
  const table = el("table", { class: "table paired-table" }, el("thead", {}, head), el("tbody", {}, ...rows.map((row) => row.element)));
  const body = el("div", { class: "form" }, el("p", { text: t("ui.pairedmasks.intro") }), el("div", { class: "table-frame paired-scroll" }, table), error, purpose.element);
  purpose.paint(classTotals(rows, classes), cap);

  openDialog({
    title: t("ui.pairedmasks.title"),
    body,
    actions: [{ label: t("ui.pairedmasks.confirm"), kind: "primary", onClick: () => sendValues(base, rows, purpose, error, onJob) }],
  });
}

/**
 * After an upload that kept masks, ask the class of each pixel value of the masks of the project.
 * @param {Object} project - the project, with its `typeList`.
 * @param {Function} onJob - called with the queued job that labels the images.
 * @returns {Promise<void>} resolves when the dialog is open, or when there is nothing to ask.
 */
export async function offerPairedMasks(project, onJob) {
  const type = (project.typeList ?? []).find((item) => SHAPE_TYPES.has(item.id));
  if (!type) {
    return;  // masks kept for an anomaly type only: nothing maps them to classes
  }
  const base = typePath(project.id, type.id);
  try {
    const [found, classes] = await Promise.all([api(`${base}/paired-masks`, { quiet: true }), api(`${base}/classes`, { quiet: true }).then((listed) => listed.classes)]);
    if (found.values.length > 0) {
      openValues(base, found.values, classes, onJob);
    }
  } catch (failure) {
    report(failure);
  }
}
