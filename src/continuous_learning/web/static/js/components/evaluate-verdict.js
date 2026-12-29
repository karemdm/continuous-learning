/**
 * The plain verdict at the top of Evaluate, the same for every annotation type: one sentence on what the version shown
 * got on the images kept to measure (the images right for one class per image, the defects found and the Normal images
 * flagged for the anomaly type, the main number for the others), and a caution when that result is perfect, which is
 * rare and most often means the images kept to measure look like the examples or are few.
 * @module components/evaluate-verdict
 */

import { formatDecimal, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { measureN, measureStatus, similarText } from "../shell/measure.js";

/** The name of the main number of each measure, by its `primary` (masks of objects have their own). */
const METRIC_NAMES = { map50: "ui.evaluate.box.map", miou: "ui.evaluate.region.miou", micro_f1: "ui.evaluate.multi.micro" };

/** From this value a number shows as 1.00 (two decimals): the result reads perfect. */
const PERFECT = 0.995;

/**
 * Give the main number of a measure and its name.
 * @param {Object} measure - a measured measure that is neither the anomaly type nor one class per image.
 * @param {boolean} masks - the type draws masks of objects (its mAP50 is named apart).
 * @returns {{value: number|null, name: string}} the number (null when absent) and the i18n key of its name.
 */
function mainNumber(measure, masks) {
  const primary = measure.multi_label ? "micro_f1" : measure.primary;
  const raw = measure[primary];
  const value = typeof raw === "number" ? raw : (raw?.value ?? null);
  const name = masks && primary === "map50" ? "ui.evaluate.mask.map" : (METRIC_NAMES[primary] ?? "ui.evaluate.macro");
  return { value, name };
}

/**
 * Write the sentence of the result of the version shown, on the images it was measured on.
 * @param {Object} card - the version card (`number`, `measure`).
 * @param {boolean} masks - the type draws masks of objects.
 * @returns {{text: string, perfect: boolean}|null} the sentence and whether the result is perfect; null when the version
 *   has no numbers.
 */
function resultOf(card, masks) {
  const measure = card.measure;
  if (measureStatus(measure) !== "measured") {
    return null;
  }
  const model = card.number;
  const shares = measure.at_threshold;
  if (measure.auroc) {
    if (!shares) {
      return null;
    }
    const found = shares.defects_found;
    const flagged = shares.normal_flagged;
    const params = { model, found: formatNumber(found.hits), defects: formatNumber(found.n), flagged: formatNumber(flagged.hits), normal: formatNumber(flagged.n) };
    return { text: t("ui.evaluate.verdict.anomaly", params), perfect: found.n > 0 && found.hits === found.n && flagged.hits === 0 };
  }
  const n = measureN(measure);
  if (measure.accuracy && !measure.multi_label) {
    const right = Math.round(measure.accuracy.value * n);
    return { text: t("ui.evaluate.verdict.right", { model, right: formatNumber(right), n: formatNumber(n) }), perfect: measure.accuracy.value >= PERFECT };
  }
  const { value, name } = mainNumber(measure, masks);
  if (value === null) {
    return null;
  }
  return { text: t("ui.evaluate.verdict.score", { model, metric: t(name), value: formatDecimal(value), n: formatNumber(n) }), perfect: value >= PERFECT };
}

/**
 * Write the verdict of the version shown: its result and, when some images kept to measure were left out as
 * near-copies of examples, how many, so the count measured on adds up to the images kept.
 * @param {Object} card - the version card (`number`, `measure`).
 * @param {boolean} [masks=false] - the type draws masks of objects.
 * @returns {{text: string, perfect: boolean}|null} the sentence and whether the result is perfect; null when the version
 *   has no numbers (the next step says why).
 */
export function verdictOf(card, masks = false) {
  const result = resultOf(card, masks);
  const left = similarText(card.measure, "ui.evaluate.verdict.left_out");
  return result && left ? { ...result, text: `${result.text} ${left}` } : result;
}
