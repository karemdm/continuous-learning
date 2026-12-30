/**
 * Reading what a model measured on the reference images (the `measure` of a version card) and what a comparison says
 * (`GET .../models/compare`): how to word a number with its interval and n, where a difference sits on its scale, the points of the
 * learning curve and the rows of the confusion matrix. Pure functions with no page and no request, tested alone.
 * @module shell/measure
 */

import { localized } from "./families.js";
import { formatDecimal, formatList, formatNumber } from "./format.js";
import { t } from "./i18n.js";

/** The Normal images a threshold of the anomaly type needs (`MIN_NORMAL` of `ml/anomaly/anomaly.py`). */
export const MIN_NORMAL_IMAGES = 5;

/**
 * Count the suggestions of a version by level, the one way Runs, Versions and Evaluate all count them: the ones
 * that are neither Likely nor Uncertain are Don't know, so the parts add up to the total.
 * @param {Object|null|undefined} suggested - the `suggested` of a card (`likely`, `uncertain`, `dont_know`, and
 *   `boxes`, `masks` or `n` for the total).
 * @returns {{likely: number, uncertain: number, dontKnow: number}} the counts.
 */
export function levelCounts(suggested) {
  const likely = suggested?.likely ?? 0;
  const uncertain = suggested?.uncertain ?? 0;
  const total = suggested?.boxes ?? suggested?.masks ?? suggested?.n ?? 0;
  return { likely, uncertain, dontKnow: suggested?.dont_know ?? Math.max(0, total - likely - uncertain) };
}

/**
 * Say how the suggestions of a version split by level, as Runs and Evaluate show them.
 * @param {Object|null|undefined} suggested - the `suggested` of a card.
 * @returns {string} for example "Suggestions (Likely: 0 · Uncertain: 0 · Don't know: 8)", with the unit ("in boxes",
 *   "in masks") when the counts are of boxes or masks, or "" when it made none (every image was labeled or kept to
 *   measure).
 */
export function suggestionsLine(suggested) {
  const counts = levelCounts(suggested);
  if (counts.likely + counts.uncertain + counts.dontKnow === 0) {
    return "";
  }
  const key = suggested?.boxes != null ? "ui.models.runs.levels_boxes" : suggested?.masks != null ? "ui.models.runs.levels_masks" : "ui.models.runs.levels";
  return t(key, { a: formatNumber(counts.likely), b: formatNumber(counts.uncertain), c: formatNumber(counts.dontKnow) });
}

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
 * @returns {string} for example "+0.04 (from −0.01 to +0.07)": words, as a dash between two signs reads badly.
 */
export function signedRange(estimate) {
  return t("ui.models.compare.signed_range", { value: signedValue(estimate.value), low: signedValue(estimate.low), high: signedValue(estimate.high) });
}

/**
 * Write a number with its sign (a true minus sign; zero has none).
 * @param {number} value - the number.
 * @param {number} [digits=2] - decimals.
 * @returns {string} for example "+0.06", "−0.01" or "0.00".
 */
export function signedValue(value, digits = 2) {
  const rounded = Number(value.toFixed(digits));
  return `${rounded > 0 ? "+" : rounded < 0 ? "−" : ""}${formatDecimal(Math.abs(value), digits)}`;
}

/** The half width of the scale of a difference: fixed, so two comparisons read side by side. */
const DIFFERENCE_SCALE = 0.2;

/**
 * Give the half width of the scale of differences: 0.2, widened to the next step of 0.1 when a bound goes past it, so
 * a bar is never clipped.
 * @param {Array<{low: number, high: number}>} estimates - the differences drawn on the scale.
 * @returns {number} the half width (0.2, 0.3, ...).
 */
export function differenceScale(estimates) {
  const reach = Math.max(DIFFERENCE_SCALE, ...estimates.flatMap((item) => [Math.abs(item.low), Math.abs(item.high)]));
  return reach <= DIFFERENCE_SCALE ? DIFFERENCE_SCALE : Math.ceil(Math.round(reach * 1000) / 100) / 10;
}

/**
 * Place a difference on its scale.
 * @param {number} value - the difference.
 * @param {number} scale - the half width of the scale.
 * @returns {number} its position from 0 (minus the scale) to 1 (plus the scale), clamped.
 */
export function placeOnScale(value, scale) {
  return Math.min(1, Math.max(0, (value + scale) / (2 * scale)));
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
 * Pick the one line a section built on the measure (threshold, groups, Likely level) shows instead of its content
 * while the measure has no number: the measure and the summary above already say what is missing and what to do.
 * @param {Object|null|undefined} measure - the `measure` of the version shown.
 * @param {string} noneKey - the line of the section for a version with no measure.
 * @returns {string|null} the i18n key of the line, or null when the measure has numbers.
 */
export function waitingKey(measure, noneKey) {
  const status = measureStatus(measure);
  if (status === "measured") {
    return null;
  }
  return status === "none" ? noneKey : "ui.evaluate.waits_for_measure";
}

/**
 * Tell whether images were kept to measure a version but none of them could be scored (a measure of regions with
 * no reference pixel of a class the version learned), so asking to keep images would not help.
 * @param {Object} measure - the `measure` of a version card.
 * @returns {boolean} true when the status is `none` although images were counted.
 */
export function isUnscored(measure) {
  return measureStatus(measure) === "none" && (measure?.n?.images ?? 0) > 0;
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

/** The main metrics whose n counts images and objects or pixels (boxes, masks, regions), as `primary` names them. */
const IMAGE_METRICS = new Set(["map50", "miou"]);

/**
 * Tell whether a measure counts images and objects (mAP50 of boxes or masks, mIoU of regions) by its `primary`.
 * @param {Object|null|undefined} measure - the `measure` of a card.
 * @returns {boolean} true when its `n` counts images and boxes, masks or pixels.
 */
export function isBoxMeasure(measure) {
  return IMAGE_METRICS.has(measure?.primary);
}

/**
 * Give the n of a measure in images (or in examples for a classification and the anomaly type).
 * @param {Object|null|undefined} measure - the `measure` of a card.
 * @returns {number} the n, 0 when there is none.
 */
export function measureN(measure) {
  return (isBoxMeasure(measure) ? measure.n?.images : measure?.n) ?? 0;
}

/**
 * Give a score with no interval (the multi-label measure has none) the shape of a point of the curve.
 * @param {number} score - the score.
 * @returns {{value: number, low: number, high: number}} the score as value, low and high.
 */
function plainValue(score) {
  return { value: score, low: score, high: score };
}

/**
 * Give the main value of a measured version with its interval: the metric its measure names in `primary`, or the
 * micro-F1 of a version of several classes per image (a plain number, so its interval is the number itself).
 * @param {Object} card - a measured version card.
 * @returns {{value: number, low: number, high: number}} the value and its 95% interval.
 */
function primaryEstimate(card) {
  return card.measure.multi_label ? plainValue(card.measure.micro_f1) : card.measure[card.measure.primary];
}

/**
 * Tell whether the measure of a version can be weighed against another one: measured, with a main value that has an
 * interval (the micro-F1 of several classes per image has none) and not measured before the images kept to measure
 * changed.
 * @param {Object|undefined} card - a version card.
 * @returns {boolean} true when it can.
 */
function comparableMeasure(card) {
  const measured = measureStatus(card?.measure) === "measured" && !card.measure.multi_label;
  return measured && (card.measure_not_comparable ?? []).length === 0 && typeof primaryEstimate(card)?.low === "number";
}

/**
 * Name what a measure was taken on, as far as the card tells: its main metric, its reference images and the ones left
 * out as nearly the same as an example.
 * @param {Object} card - a measured version card.
 * @returns {string} for example "macro_f1:36:0": two versions with the same one were measured on the same images.
 */
function measureBasis(card) {
  return `${card.measure.primary}:${measureN(card.measure)}:${card.measure.similar_to_example ?? 0}`;
}

/**
 * Find a version that measures clearly better than a given one on the same images kept to measure: both measured
 * with the same main metric on the same reference images (the same count, the same near-duplicates left out, neither
 * measured before those images changed), and the whole interval of the other above the whole interval of this one.
 * @param {Array<Object>} cards - the version cards of the type.
 * @param {number|null} number - the version to weigh (the one that suggests), or null for none.
 * @returns {{number: number, value: number, own: number}|null} the best such version with its value and the value of
 *   the one weighed, or null when none is clearly better.
 */
export function betterVersion(cards, number) {
  const own = cards.find((card) => card.number === number);
  if (!comparableMeasure(own)) {
    return null;
  }
  const ceiling = primaryEstimate(own).high;
  const better = cards
    .filter((card) => card.number !== number && comparableMeasure(card) && measureBasis(card) === measureBasis(own) && primaryEstimate(card).low > ceiling)
    .sort((a, b) => primaryEstimate(b).value - primaryEstimate(a).value || b.number - a.number);
  return better.length === 0 ? null : { number: better[0].number, value: primaryEstimate(better[0]).value, own: primaryEstimate(own).value };
}

/**
 * Pick the points of the learning curve: the versions that were measured, with their examples per class and their
 * model family (one line per family). The value is the main metric the measure names in `primary` (one type per
 * curve). Each point says what it was measured on: `n` reference images with `left` of them left out as nearly the
 * same as an example, and `stale` when the images kept to measure changed since (`measure_not_comparable` of the
 * card). Two points share a `basis` only when they were measured on the same reference images as far as the cards
 * tell; a stale point has a basis of its own.
 * @param {Array<Object>} cards - the version cards.
 * @param {number|null} current - the current version number.
 * @param {Array<Object>} [families=[]] - the family catalogue, to name the families.
 * @returns {Array<{number: number, family: string, familyName: string, x: number, value: number, low: number, high: number, current: boolean, n: number, left: number, stale: boolean, basis: string}>}
 *   the points from the fewest examples per class to the most, ties by version number.
 */
export function curvePoints(cards, current, families = []) {
  return cards
    .filter((card) => measureStatus(card.measure) === "measured")
    .map((card) => {
      const family = families.find((item) => item.id === card.family);
      const value = primaryEstimate(card);
      const n = measureN(card.measure);
      const left = card.measure.similar_to_example ?? 0;
      const stale = (card.measure_not_comparable ?? []).length > 0;
      const basis = stale ? `stale:${card.number}` : `${n}:${left}`;
      return { number: card.number, family: card.family ?? "", familyName: localized(family?.name) || card.family || "", x: examplesPerClass(card), ...value, current: card.number === current, n, left, stale, basis };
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

/**
 * Say how many images kept to measure were left out of a measure (or a comparison) because each is nearly the same as
 * an example the version learned from: they share its near-duplicate group, so measuring on them would grade the
 * version on what it was shown (docs/models/evaluation.md 4).
 * @param {{similar_to_example?: number}|null|undefined} measure - a measure of a card, or a comparison.
 * @param {string} [key] - the text: the measure of one version, or `ui.models.compare.similar` for a comparison.
 * @returns {string} the sentence, or "" when none was left out (or the measure was made before they were).
 */
export function similarText(measure, key = "ui.evaluate.similar") {
  const count = measure?.similar_to_example ?? 0;
  return count > 0 ? t(key, { count, shown: formatNumber(count) }) : "";
}

/**
 * Tell whether a version has no measure only because every image kept to measure was left out: it learned from each
 * of them, or from a near copy, so keeping more of the same images would change nothing.
 * @param {Object|null|undefined} measure - the `measure` of a version card.
 * @returns {boolean} true for a measure with no image left but some left out as nearly the same as an example.
 */
export function allLeftOut(measure) {
  return measureStatus(measure) === "none" && (measure?.similar_to_example ?? 0) > 0;
}

/**
 * Tell whether images were kept to measure after a classification or anomaly version was measured: the images kept now
 * outnumber the ones it measured on, the ones it left out as nearly the same as an example and the ones with no
 * embedding (an anomaly measure counts all those it did not score as `without_score`).
 * @param {Object|null|undefined} measure - the `measure` of a version card.
 * @param {number|null} reference - the images kept to measure now, or null when unknown.
 * @returns {boolean} true when a new version would be measured on more images.
 */
export function keptSince(measure, reference) {
  const apart = measure?.without_score ?? (measure?.similar_to_example ?? 0) + (measure?.without_embedding ?? 0);
  const counted = measureN(measure) + apart;
  return (reference ?? 0) > counted;
}

/**
 * Give the classes a measure has too few images of only because the ones nearly the same as an example are left out:
 * the class keeps enough images to measure, but fewer than the floor are left once those are taken away.
 * @param {Object|null|undefined} measure - the `measure` of a version card (`classes`, `floor`, `similar_to_example`).
 * @param {Object<string, number>} kept - the images kept to measure now, by class id.
 * @returns {string[]} the ids of those classes; none when no image was left out as nearly the same.
 */
export function shortByNearCopies(measure, kept) {
  if ((measure?.similar_to_example ?? 0) === 0 || measureStatus(measure) !== "not_enough_data") {
    return [];
  }
  const floor = measure.floor ?? 0;
  return classesBelowFloor(measure.classes ?? [], floor).filter((id) => (kept[id] ?? 0) >= floor);
}

/**
 * Say how many more images (or reference boxes) of each class a measure needs to reach its floor.
 * @param {Object|null|undefined} measure - the `measure` of a version card: `classes` (`n` images, or `instances` of
 *   boxes), or the `normal` and `abnormal` counts of an anomaly measure, with `floor`.
 * @param {Object<string, string>} names - the name of each class by id.
 * @returns {string} for example "2 more Defect images and 3 more Normal images", or "" when no class is known to be short.
 */
export function missingText(measure, names) {
  const floor = measure?.floor ?? 0;
  const parts = [];
  for (const item of measure?.classes ?? []) {
    const boxes = item.instances !== undefined;
    const lack = floor - (boxes ? item.instances : item.n ?? floor);
    if (lack > 0) {
      parts.push(t(boxes ? "ui.evaluate.next.missing_boxes" : "ui.evaluate.next.missing_class", { count: lack, name: names[item.class] ?? item.class }));
    }
  }
  if (!parts.length && measure?.normal !== undefined && measure.abnormal !== undefined) {
    if (measure.normal < floor) {
      parts.push(t("ui.evaluate.next.missing_class", { count: floor - measure.normal, name: "Normal" }));
    }
    if (measure.abnormal < floor) {
      parts.push(t("ui.evaluate.next.missing_defect", { count: floor - measure.abnormal }));
    }
  }
  return formatList(parts);
}

/**
 * Say why a version has no measure: all the images kept to measure were left out because it learned from them, or
 * there are none.
 * @param {Object|null|undefined} measure - the `measure` of a version card.
 * @param {string} key - the sentence when no image is kept to measure.
 * @returns {string} the sentence.
 */
export function noMeasureText(measure, key) {
  const count = measure?.similar_to_example ?? 0;
  return allLeftOut(measure) ? t("ui.evaluate.all_left_out", { count, shown: formatNumber(count) }) : t(key);
}

/**
 * Say how many difficult reference boxes a measure (or a comparison) of boxes left out.
 * @param {{left_out?: number}|null|undefined} measure - a measure of a card, or a comparison.
 * @param {string} key - the text, with `.one` and `.other` forms.
 * @returns {string} the sentence, or "" when none was left out (or the measure was made before the choice existed).
 */
export function leftOutText(measure, key) {
  const count = measure?.left_out ?? 0;
  return count > 0 ? t(key, { count, shown: formatNumber(count) }) : "";
}

/**
 * Tell whether an interval of a measure is the Wilson interval: every draw of the bootstrap gave the same number
 * (every answer right, for example), so the range comes from the number of groups instead (`bound` of an estimate,
 * `steady_interval` of `ml/measure/measure.py`).
 * @param {Object|null|undefined} measure - the measure of a card.
 * @returns {boolean} true when the measure, or the row of one of its classes, has such an interval.
 */
export function usesWilson(measure) {
  const wilson = (item) => Object.values(item ?? {}).some((value) => value?.bound === "wilson");
  return wilson(measure) || (Array.isArray(measure?.classes) && measure.classes.some(wilson));
}

/**
 * Say in words how an anomaly version chose its threshold and what is missing for a Likely level (never a score).
 * @param {{threshold: number|null, normal_images: number, likely_abnormal: number|null, missing_images?: {defect: number|null}, separation?: {status: string}|null}|null|undefined} levels - the `levels` of the card.
 * @returns {string[]} the lines: the threshold (automatic from N Normal images, or why there is none) and, when no
 *   answer can be Likely abnormal, "No Likely yet" with about how many defect images are missing, and, when the
 *   scores of the labelled Normal and defect images overlap, the note that those defects are not told apart yet;
 *   empty without levels.
 */
export function anomalyLevelNotes(levels) {
  if (!levels) {
    return [];
  }
  if (levels.threshold === null || levels.threshold === undefined) {
    return [t("ui.models.card.anomaly_no_threshold", { needed: formatNumber(MIN_NORMAL_IMAGES) })];
  }
  const notes = [t("ui.models.card.anomaly_threshold", { n: formatNumber(levels.normal_images ?? 0) })];
  if (levels.separation?.status === "overlap") {
    notes.push(t("ui.models.card.anomaly_overlap"));
  }
  if (levels.likely_abnormal === null || levels.likely_abnormal === undefined) {
    const missing = levels.missing_images?.defect ?? null;
    notes.push(missing ? t("ui.models.card.anomaly_no_likely_missing", { n: formatNumber(missing) }) : t("ui.models.card.anomaly_no_likely"));
  }
  return notes;
}

/** The sentence of each reason the measure of a version no longer grades the images kept to measure of now. */
const CHANGED_SINCE = { roles: "ui.evaluate.changed.roles", exclusions: "ui.evaluate.changed.exclusions" };

/**
 * Say why the measure of a version counts other images than the ones kept to measure now: images changed role
 * (taught or kept to measure) or were excluded since it was measured.
 * @param {Object|null|undefined} card - the version card (`measure_not_comparable`, the reasons).
 * @returns {string} the sentences, or "" when the measure still grades the images of now.
 */
export function changedSinceText(card) {
  return (card?.measure_not_comparable ?? []).filter((reason) => CHANGED_SINCE[reason]).map((reason) => t(CHANGED_SINCE[reason])).join(" ");
}

/**
 * Say that a block of Evaluate measured other images than the card of its version, and why: images changed role or
 * were excluded since the version was measured, or (with no such change) the version is older than the record of
 * the images it measured, so the block reads the images and groups of now and its n differs from the card's.
 * @param {Object|null|undefined} measure - the measure of the card (`n`, a number of images).
 * @param {number} measured - the images the block measured.
 * @param {string[]} [changed] - `measure_not_comparable` of the card: what changed since it was measured.
 * @returns {string} the sentence, or "" when both count the same images (or the card counts no images).
 */
export function setDiffersText(measure, measured, changed = []) {
  const n = measure?.n;
  if (typeof n !== "number" || n === measured) {
    return "";
  }
  return t(changed.length > 0 ? "ui.evaluate.set_changed" : "ui.evaluate.set_differs", { n });
}
