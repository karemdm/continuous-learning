/**
 * The measure of an anomaly version in Evaluate, led by what its threshold catches on the images kept to measure:
 * the defect images it finds and the Normal images it flags, each with its 95% interval written and drawn. How well its scores rank
 * the images (the image AUROC) is a detail below, since a version can rank well and still miss most defects at its
 * threshold.
 * @module components/evaluate-anomaly
 */

import { el } from "../shell/dom.js";
import { formatDecimal, formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { intervalBar } from "./interval-bar.js";

/** Below this share of defect images found at the threshold, the version is said to miss most defects. */
const MISSES_MOST = 0.5;

/**
 * Write a share with its interval.
 * @param {{hits: number, n: number, value: number|null, low: number|null, high: number|null}} found - a share.
 * @returns {string} for example "8% (1%–35%)", or "–" without images.
 */
export function shareRange(found) {
  if (found?.value === null || found?.value === undefined) {
    return "–";
  }
  return t("ui.evaluate.anomaly.range", { value: formatPercent(found.value), low: formatPercent(found.low), high: formatPercent(found.high) });
}

/**
 * Say whether a version misses most defect images at its threshold.
 * @param {Object|undefined} measure - the measure of a card.
 * @returns {boolean} true when the share of defect images found is below `MISSES_MOST`.
 */
export function missesMost(measure) {
  const found = measure?.at_threshold?.defects_found;
  return typeof found?.value === "number" && found.value < MISSES_MOST;
}

/**
 * Draw one tile of a share at the threshold.
 * @param {string} label - the name of the share.
 * @param {Object} found - the share.
 * @param {string} total - the sentence under it ("of 12 defect images").
 * @returns {HTMLElement} the tile.
 */
function shareTile(label, found, total) {
  return el("div", { class: "metric" }, el("span", { class: "metric-label", text: label }), el("span", { class: "metric-value", text: formatNumber(found.hits) }), el("span", { class: "metric-note muted", text: total }), el("span", { class: "metric-range", text: shareRange(found) }), typeof found.value === "number" ? intervalBar(found) : null);
}

/**
 * Draw the details: the image AUROC with its interval and what it means.
 * @param {Object} measure - the measure (`auroc`, `n`).
 * @param {Array<HTMLElement|null>} notes - the lines that say where the intervals come from.
 * @returns {HTMLElement} the `details` element, closed.
 */
function rankDetails(measure, notes) {
  const auroc = measure.auroc;
  const tile = el("div", { class: "metric" }, el("span", { class: "metric-label", text: t("ui.models.compare.auroc") }), el("span", { class: "metric-value", text: formatDecimal(auroc.value) }), el("span", { class: "metric-range", text: t("ui.models.measure.interval", { low: formatDecimal(auroc.low), high: formatDecimal(auroc.high) }) }), intervalBar(auroc), el("span", { class: "metric-note muted", text: t("ui.models.measure.images_n", { n: formatNumber(measure.n) }) }));
  return el("details", { class: "anomaly-rank" }, el("summary", { text: t("ui.evaluate.anomaly.rank") }), el("p", { class: "muted", text: t("ui.evaluate.anomaly.rank_gloss") }), el("div", { class: "metrics" }, tile), ...notes);
}

/**
 * Draw the measure of an anomaly version.
 * @param {Object} card - the version card, measured, with `measure.auroc`.
 * @param {Array<HTMLElement|null>} notes - the lines on the intervals and on the images left out.
 * @returns {HTMLElement} the shares at the threshold, the line when most defects are missed, and the details.
 */
export function drawAnomalyMeasure(card, notes) {
  const measure = card.measure;
  const shares = measure.at_threshold;
  if (!shares) {
    return el("div", { class: "eval-measure" }, el("p", { class: "notice-inline", role: "status", text: t("ui.evaluate.anomaly.no_threshold") }), rankDetails(measure, notes));
  }
  const found = shares.defects_found;
  const flagged = shares.normal_flagged;
  const tiles = el("div", { class: "metrics" }, shareTile(t("ui.evaluate.anomaly.found"), found, t("ui.evaluate.anomaly.of_defects", { n: formatNumber(found.n) })), shareTile(t("ui.evaluate.anomaly.flagged"), flagged, t("ui.evaluate.anomaly.of_normal", { n: formatNumber(flagged.n) })));
  const missed = missesMost(measure) ? el("p", { class: "notice-inline", role: "status", text: t("ui.evaluate.anomaly.misses", { found: formatNumber(found.hits), defects: formatNumber(found.n) }) }) : null;
  const apart = shares.counted === "cross_fitted" ? el("p", { class: "muted", "data-anomaly-counted": "cross_fitted", text: t("ui.evaluate.anomaly.cross_fitted") }) : null;
  return el("div", { class: "eval-measure" }, el("p", { class: "muted", text: t("ui.evaluate.anomaly.gloss") }), tiles, apart, missed, rankDetails(measure, notes));
}

/**
 * Give the counts of defect images found at the threshold, as the parameters of a sentence.
 * @param {Object} card - a version card.
 * @returns {{found: string, defects: string}|{}} the counts, or nothing without shares at the threshold.
 */
export function foundOf(card) {
  const found = card.measure?.at_threshold?.defects_found;
  return found ? { found: formatNumber(found.hits), defects: formatNumber(found.n) } : {};
}
