/**
 * Reading what a model measured on the reference images (the `measure` of a version card) and what a comparison says
 * (`GET .../models/compare`): how to word a number with its interval and n, which verdict it is, the points of the
 * learning curve and the rows of the confusion matrix. Pure functions with no page and no request, tested alone.
 * @module shell/measure
 */

import { localized } from "./families.js";
import { formatDecimal, formatNumber } from "./format.js";

/** The four verdicts of a comparison with the tone of their badge and the icon that goes with the word. */
export const VERDICTS = {
  better: { tone: "badge-ok", icon: "check" },
  no_clear_difference: { tone: "", icon: "minus" },
  worse: { tone: "badge-danger", icon: "warning" },
  not_enough_data: { tone: "badge-warn", icon: "question" },
};

/**
 * Write a value with its 95% interval.
 * @param {{value: number, low: number, high: number}|null|undefined} estimate - the value and its interval.
 * @param {number} [digits=2] - decimals.
 * @returns {string} for example "0.91 (0.86–0.94)", or an en dash when there is none.
 */
export function rangeText(estimate, digits = 2) {
  if (!estimate) {
    return "–";
  }
  return `${formatDecimal(estimate.value, digits)} (${formatDecimal(estimate.low, digits)}–${formatDecimal(estimate.high, digits)})`;
}

/**
 * Write a difference with its sign and interval.
 * @param {{value: number, low: number, high: number}} estimate - the difference of B and A with its interval.
 * @returns {string} for example "+0.04 (−0.01 to +0.07)".
 */
export function signedRange(estimate) {
  const sign = (value) => `${value > 0 ? "+" : value < 0 ? "−" : ""}${formatDecimal(Math.abs(value))}`;
  return `${sign(estimate.value)} (${sign(estimate.low)} / ${sign(estimate.high)})`;
}

/**
 * Tell how a measure ended.
 * @param {Object|null|undefined} measure - the `measure` of a card.
 * @returns {"measured"|"not_enough_data"|"none"} `none` when the card has no measure or no reference image was there.
 */
export function measureStatus(measure) {
  return measure?.status ?? "none";
}

/**
 * Average the examples a version learned from over its classes (the x of the learning curve): images per class, or
 * boxes per class for a version of boxes.
 * @param {Object} card - a version card (`support.n`, `support.per_class`, `counts.instances`).
 * @returns {number} examples per class, 0 when there is none.
 */
export function examplesPerClass(card) {
  const classes = Object.values(card.support?.per_class ?? {}).filter((count) => count > 0).length;
  if (classes === 0) {
    return 0;
  }
  return isBoxMeasure(card.measure) ? (card.counts?.instances ?? 0) / classes : card.support.n / classes;
}

/**
 * Tell whether a measure is the one of a version of boxes (mAP50 on reference boxes).
 * @param {Object|null|undefined} measure - the `measure` of a card.
 * @returns {boolean} true when its `n` counts images and boxes.
 */
export function isBoxMeasure(measure) {
  return typeof measure?.n === "object" && measure.n !== null;
}

/**
 * Pick the points of the learning curve: the versions that were measured, with their examples per class and their
 * model family (one line per family). The value is the macro-F1, or mAP50 for a version of boxes (one type per curve).
 * @param {Array<Object>} cards - the version cards.
 * @param {number|null} current - the current version number.
 * @param {Array<Object>} [families=[]] - the family catalogue, to name the families.
 * @returns {Array<{number: number, family: string, familyName: string, x: number, value: number, low: number, high: number, current: boolean}>}
 *   the points from the fewest examples per class to the most, ties by version number.
 */
export function curvePoints(cards, current, families = []) {
  return cards
    .filter((card) => measureStatus(card.measure) === "measured")
    .map((card) => {
      const family = families.find((item) => item.id === card.family);
      const value = isBoxMeasure(card.measure) ? card.measure.map50 : card.measure.macro_f1;
      return { number: card.number, family: card.family ?? "", familyName: localized(family?.name) || card.family || "", x: examplesPerClass(card), ...value, current: card.number === current };
    })
    .sort((a, b) => a.x - b.x || a.number - b.number);
}

/**
 * Build the rows of the confusion matrix (the truth in the rows, the answer in the columns).
 * @param {{classes: string[], counts: number[][]}} confusion - the matrix of a measure.
 * @returns {Array<{truth: string, total: number, cells: Array<{answer: string, count: number, share: number, right: boolean}>}>}
 *   one row per class; `share` is the cell over the row total (0 for an empty row).
 */
export function confusionRows(confusion) {
  return confusion.classes.map((truth, row) => {
    const total = confusion.counts[row].reduce((sum, count) => sum + count, 0);
    return {
      truth,
      total,
      cells: confusion.classes.map((answer, column) => ({ answer, count: confusion.counts[row][column], share: total === 0 ? 0 : confusion.counts[row][column] / total, right: row === column })),
    };
  });
}

/**
 * Write one cell of the matrix.
 * @param {{count: number, share: number}} cell - the cell.
 * @param {"counts"|"rows"} mode - what to show.
 * @returns {string} the number of images, or the share of the row as a percentage.
 */
export function cellText(cell, mode) {
  if (mode === "rows") {
    return `${formatNumber(Math.round(cell.share * 100))}%`;
  }
  return formatNumber(cell.count);
}

/**
 * Tell which classes of a comparison or a measure are below the floor of images.
 * @param {Array<{class: string, n: number, enough?: boolean}>} classes - the classes with their n.
 * @param {number} floor - the least images a class needs.
 * @returns {string[]} the class ids with fewer images than the floor.
 */
export function classesBelowFloor(classes, floor) {
  return classes.filter((item) => item.n < floor).map((item) => item.class);
}
