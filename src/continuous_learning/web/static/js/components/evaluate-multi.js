/**
 * The measure of a multi-label version on Evaluate: each image kept to measure has a set of classes, so every class is
 * measured on its own (recall, precision, F1, the average precision of its scores and the threshold from which the
 * model gives it) and, once every class reaches the floor, the whole set (micro-F1, macro-F1, mAP, exact match and
 * Hamming loss). These are plain numbers: the multi-label measure has no intervals. The Likely level and the groups
 * of Evaluate do not apply to it and say so (`drawMultiNote`).
 * @module components/evaluate-multi
 */

import { el } from "../shell/dom.js";
import { formatDecimal, formatList, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { classChip } from "./class-chip.js";

/** The tiles of a measured multi-label version: the i18n key of the label and the key of the number in the measure. */
const TILES = [
  ["ui.evaluate.multi.micro", "micro_f1"],
  ["ui.evaluate.macro", "macro_f1"],
  ["ui.evaluate.multi.mean_ap", "mean_ap"],
  ["ui.evaluate.multi.subset", "subset_accuracy"],
  ["ui.evaluate.multi.hamming", "hamming_loss"],
];

/**
 * Write a plain score, or a dash when there is none (a precision of a class the model never gave).
 * @param {number|null|undefined} value - the score.
 * @returns {string} the text.
 */
export function plainScore(value) {
  return typeof value === "number" && Number.isFinite(value) ? formatDecimal(value) : "–";
}

/**
 * Find a class of the type by id.
 * @param {Array<{id: string, name: string, color: string}>} classes - the classes of the type.
 * @param {string} id - the class id.
 * @returns {{id: string, name: string, color: string}} the class, or a stand-in with the id as name.
 */
function classItem(classes, id) {
  return classes.find((item) => item.id === id) ?? { id, name: id, color: "#808080" };
}

/**
 * Draw one row of the per-class table: the scores only once the class reaches the floor.
 * @param {Object} item - a class of the measure (`class`, `n`, `enough`, `recall`, `precision`, `f1`, `ap`).
 * @param {Object} measure - the measure (`floor`).
 * @param {Array<Object>} classes - the classes of the type.
 * @param {Object<string, {threshold: number}>} thresholds - the threshold of each class from the card head.
 * @returns {HTMLElement} the row.
 */
function classRow(item, measure, classes, thresholds) {
  // a class below the floor shows only its count, never a number that looks like a measure; its threshold is the model's
  const cell = (value) => el("td", { class: "num", text: plainScore(item.enough ? value : null) });
  const note = item.enough ? "" : t("ui.evaluate.not_enough_class", { floor: measure.floor });
  return el("tr", {}, el("td", {}, classChip(classItem(classes, item.class))), el("td", { class: "num", text: formatNumber(item.n) }), cell(item.recall), cell(item.precision), cell(item.f1), cell(item.ap), el("td", { class: "num", text: plainScore(thresholds[item.class]?.threshold) }), el("td", { text: note }));
}

/**
 * Draw the recall, precision, F1, AP and threshold of each class.
 * @param {Object} card - the version card (`measure`, `head.thresholds`).
 * @param {Array<Object>} classes - the classes of the type.
 * @returns {HTMLElement} the table.
 */
export function drawMultiPerClass(card, classes) {
  const thresholds = card.head?.thresholds ?? {};
  const rows = card.measure.classes.map((item) => classRow(item, card.measure, classes, thresholds));
  const keys = ["ui.evaluate.recall", "ui.evaluate.precision", "ui.evaluate.f_score", "ui.evaluate.multi.ap", "ui.evaluate.multi.threshold"];
  const heads = keys.map((key) => el("th", { scope: "col", class: "num", text: t(key) }));
  const head = el("tr", {}, el("th", { scope: "col", text: t("ui.evaluate.class") }), el("th", { scope: "col", class: "num", text: t("ui.evaluate.images") }), ...heads, el("th", { scope: "col", text: "" }));
  return el("div", { class: "table-frame" }, el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.evaluate.multi.caption") }), el("thead", {}, head), el("tbody", {}, ...rows)));
}

/**
 * Make one tile of the whole set: its label, the score and the number of images behind it.
 * @param {Object} measure - the multi-label `measure`.
 * @param {string} n - the text of the number of images.
 * @param {string[]} spec - the i18n key of the label and the key of the score in the measure.
 * @returns {HTMLElement} the tile.
 */
function multiTile(measure, n, [label, key]) {
  return el("div", { class: "metric" }, el("span", { class: "metric-label", text: t(label) }), el("span", { class: "metric-value", text: plainScore(measure[key]) }), el("span", { class: "metric-note muted", text: n }));
}

/**
 * Make the tiles of the whole set of a measured multi-label version (micro-F1, macro-F1, mAP, exact match and Hamming
 * loss), each with the number of images behind it.
 * @param {Object} measure - the multi-label `measure` of a card whose status is "measured".
 * @returns {HTMLElement[]} the tiles.
 */
export function multiTiles(measure) {
  const n = t("ui.models.measure.n", { n: formatNumber(measure.n) });
  return TILES.map((spec) => multiTile(measure, n, spec));
}

/**
 * Draw the measure of a multi-label version: the sentence that says which classes are below the floor, or the tiles
 * of the whole set; then the per-class table.
 * @param {Object} card - the version card with a multi-label `measure`.
 * @param {Array<Object>} classes - the classes of the type.
 * @param {HTMLElement|null} extra - what follows the tiles (the note on images left out), or null.
 * @returns {HTMLElement} the measure.
 */
export function drawMultiMeasure(card, classes, extra = null) {
  const { measure } = card;
  const table = [el("h3", { text: t("ui.evaluate.multi.title") }), el("p", { class: "muted", text: t("ui.evaluate.multi.gloss_classes") }), drawMultiPerClass(card, classes)];
  if (measure.status === "not_enough_data") {
    const below = measure.classes.filter((item) => !item.enough).map((item) => classItem(classes, item.class).name);
    const notice = el("p", { class: "notice-inline", role: "status", text: t("ui.evaluate.measure.not_enough", { n: formatNumber(measure.n), floor: measure.floor, classes: formatList(below) }) });
    return el("div", { class: "eval-measure" }, notice, extra, ...table);
  }
  return el("div", { class: "eval-measure" }, el("div", { class: "metrics" }, ...multiTiles(measure)), el("p", { class: "muted", text: t("ui.evaluate.multi.gloss") }), extra, ...table);
}

/**
 * Draw a card of Evaluate that does not apply to several classes per image: its title and the sentence that says why.
 * @param {string} id - the id of the title.
 * @param {string} title - the text key of the title.
 * @param {string} text - the text key of the sentence.
 * @returns {HTMLElement} the section.
 */
export function drawMultiNote(id, title, text) {
  return el("section", { class: "models-section", "aria-labelledby": id }, el("h2", { id, text: t(title) }), el("p", { class: "muted", text: t(text) }));
}
