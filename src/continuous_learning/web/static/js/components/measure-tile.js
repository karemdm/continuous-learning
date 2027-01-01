/**
 * The tile of one measured number of a version (Macro-F1, mAP50, mIoU...), the same in Evaluate, in the detail of a
 * version (Models > Versions) and in the detail of a run (Models > Runs): its name, the value, the 95% interval in
 * words and as a bar, the n it was measured on and, for the scores of classification, one line that says what it is.
 * The value comes right under the name, so the values of a row of tiles sit on one line.
 * @module components/measure-tile
 */

import { el } from "../shell/dom.js";
import { formatDecimal } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { intervalBar } from "./interval-bar.js";

/** The line that says what a score of classification is, by the key of the score in a measure. */
export const METRIC_HINTS = {
  macro_f1: "ui.evaluate.hint.macro",
  accuracy: "ui.evaluate.hint.accuracy",
  balanced_accuracy: "ui.evaluate.hint.balanced_accuracy",
};

/**
 * Make the tile of one measured number.
 * @param {string} label - the name of the number.
 * @param {{value: number, low: number, high: number}} estimate - the value and its 95% interval.
 * @param {string} n - what it was measured on, for example "36 images".
 * @param {Object} [options] - `key`: the key of the number in the measure, which picks the line that says what it is.
 * @returns {HTMLElement} the tile.
 */
export function measureTile(label, estimate, n, { key = "" } = {}) {
  const hint = METRIC_HINTS[key];
  return el(
    "div",
    { class: "metric" },
    el("span", { class: "metric-label", text: label }),
    el("span", { class: "metric-value", text: formatDecimal(estimate.value) }),
    el("span", { class: "metric-range", text: t("ui.models.measure.interval", { low: formatDecimal(estimate.low), high: formatDecimal(estimate.high) }) }),
    intervalBar(estimate),
    el("span", { class: "metric-note muted", text: n }),
    hint ? el("span", { class: "metric-note metric-hint muted", text: t(hint) }) : null,
  );
}
