/**
 * The parts of Evaluate that read the reference images: the summary of the reference set (how many images per
 * class), and the measure of a version on them (accuracy, macro-F1 and balanced accuracy with their intervals, the
 * recall of each class, the confusion matrix). Every number says its n. When the reference is too small the part says
 * "Not enough data" and shows only the counts, never a number that looks like a measure.
 * @module components/evaluate-measure
 */

import { el } from "../shell/dom.js";
import { formatDecimal, formatList, formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { cellText, confusionRows, measureN, measureStatus, noMeasureText, rangeText, suggestionsLine, usesWilson } from "../shell/measure.js";
import { classChip, classOf, classSwatch } from "./class-chip.js";
import { drawAnomalyMeasure } from "./evaluate-anomaly.js";
import { glossNote } from "./evaluate-gloss.js";
import { intervalBar } from "./interval-bar.js";
import { percentDown, percentUp, targetPercent } from "./likely-choice.js";
import { drawMultiMeasure } from "./evaluate-multi.js";
import { reserveLink } from "./reserve-link.js";
import { hiddenHead } from "./table-head.js";
import { similarNote } from "./version-card.js";

/**
 * Draw the progress of a class to the floor of the measure: full once the class has `floor` images, in the warning
 * colour while below it.
 * @param {number} count - the reference images of the class.
 * @param {number} floor - the least reference images a class needs to be measured.
 * @param {string} name - the class name, the label of the bar.
 * @returns {HTMLElement} the `progress` element.
 */
function floorBar(count, floor, name) {
  const below = count < floor;
  return el("progress", { class: `mini-bar${below ? " is-below" : ""}`, max: String(floor), value: String(Math.min(count, floor)), "aria-label": name, "aria-valuetext": t("ui.evaluate.reference.value", { count: formatNumber(count), floor: formatNumber(floor) }) });
}

/**
 * Draw the summary of the reference set.
 * @param {Object|null} reference - `reference` of the label summary (`total`, `per_class`, `seen`, `paired`,
 *   `agree` and `floor`, the least reference images a class needs to be measured).
 * @param {Array<Object>} classes - the classes of the type.
 * @returns {HTMLElement} the section.
 */
export function drawReferenceSet(reference, classes) {
  if (!reference || reference.total === 0) {
    return el("p", { class: "muted" }, t("ui.evaluate.reference.none"), " ", reserveLink());
  }
  const { floor } = reference;
  // the note column shows only when a class is below the floor
  const noted = classes.some((item) => (reference.per_class[item.id] ?? 0) < floor);
  const rows = classes.map((item) => {
    const count = reference.per_class[item.id] ?? 0;
    return el("tr", {}, el("td", {}, classChip(item)), el("td", { class: "num", text: formatNumber(count) }), el("td", { class: "bar-cell" }, floorBar(count, floor, item.name)), noted ? el("td", { text: count < floor ? t("ui.evaluate.reference.below", { floor }) : "" }) : null);
  });
  const table = el("div", { class: "table-frame" }, el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.evaluate.reference.caption") }), el("thead", {}, el("tr", {}, el("th", { scope: "col", text: t("ui.evaluate.class") }), el("th", { scope: "col", class: "num", text: t("ui.evaluate.images") }), hiddenHead("ui.table.bar"), noted ? hiddenHead() : null)), el("tbody", {}, ...rows)));
  const agree = reference.paired > 0 ? el("p", { class: "muted", text: t("ui.evaluate.reference.agree", { percent: formatPercent(reference.agree / reference.paired), n: formatNumber(reference.paired) }) }) : null;
  return el("div", { class: "eval-reference" }, el("p", { text: t("ui.evaluate.reference.total", { count: reference.total, shown: formatNumber(reference.total) }) }), table, agree);
}

/**
 * Write one score of a class with its interval in a cell, or a dash when there is none (a precision of a class the
 * model never answered).
 * @param {{value: (number|null), low: (number|null), high: (number|null)}|undefined} estimate - the score.
 * @returns {HTMLElement} the cell.
 */
function scoreCell(estimate) {
  return el("td", { class: "num", text: estimate && estimate.value !== null ? rangeText(estimate) : "–" });
}

/**
 * Draw the recall, precision and F1 of each class.
 * @param {Object} measure - a measure with `classes` (`class`, `n`, `enough`, `recall`, `precision`, `f1`).
 * @param {Array<Object>} classes - the classes of the type.
 * @returns {HTMLElement} the table.
 */
function drawPerClass(measure, classes) {
  // the note column shows only when a class is below the floor
  const noted = measure.classes.some((item) => !item.enough);
  const rows = measure.classes.map((item) => el("tr", {}, el("td", {}, classChip(classOf(classes, item.class))), el("td", { class: "num", text: formatNumber(item.n) }), scoreCell(item.recall), scoreCell(item.precision), scoreCell(item.f1), noted ? el("td", { text: item.enough ? "" : t("ui.evaluate.not_enough_class", { floor: measure.floor }) }) : null));
  const heads = [t("ui.evaluate.recall"), t("ui.evaluate.precision"), t("ui.evaluate.f_score")].map((text) => el("th", { scope: "col", class: "num", text }));
  return el("div", { class: "table-frame" }, el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.evaluate.perclass.caption") }), el("thead", {}, el("tr", {}, el("th", { scope: "col", text: t("ui.evaluate.class") }), el("th", { scope: "col", class: "num", text: t("ui.evaluate.images") }), ...heads, noted ? hiddenHead() : null)), el("tbody", {}, ...rows)));
}

/**
 * Make one button of the mode toggle of the matrix.
 * @param {{mode: string}} view - the mode of the matrix; set when the button is pressed.
 * @param {Function} redraw - called after the mode changed.
 * @param {string} mode - `counts` or `rows`.
 * @param {string} label - the text of the button.
 * @returns {HTMLElement} the button, pressed when it is the current mode.
 */
function modeButton(view, redraw, mode, label) {
  return el("button", { type: "button", "aria-pressed": String(view.mode === mode), text: label, onclick: () => chooseMode(view, redraw, mode) });
}

/**
 * Set the mode of the matrix and draw it again.
 * @param {{mode: string}} view - the mode of the matrix.
 * @param {Function} redraw - draws the matrix again.
 * @param {string} mode - `counts` or `rows`.
 */
function chooseMode(view, redraw, mode) {
  view.mode = mode;
  redraw();
}

/**
 * Draw the confusion matrix as a table: the truth in the rows, the answer of the model in the columns.
 * @param {Object|undefined} confusion - `confusion` of a measure (`classes`, `counts`), absent in an old card.
 * @param {Array<Object>} classes - the classes of the type.
 * @param {{mode: string}} view - `counts` or `rows` (the share of each row); kept across redraws.
 * @param {Function} redraw - called after the mode changed.
 * @returns {HTMLElement} the matrix with its toggle, or the sentence that says it was not kept.
 */
function drawConfusion(confusion, classes, view, redraw) {
  if (!confusion) {
    return el("p", { class: "muted", text: t("ui.evaluate.matrix.missing") });
  }
  const rows = confusionRows(confusion);
  const modes = [["counts", t("ui.evaluate.matrix.counts")], ["rows", t("ui.evaluate.matrix.rows")]];
  const toggle = el("div", { class: "segmented", role: "group", "aria-label": t("ui.evaluate.matrix.mode") }, ...modes.map(([mode, label]) => modeButton(view, redraw, mode, label)));
  const head = el("tr", {}, el("th", { scope: "col", class: "matrix-corner" }, el("span", { class: "sr-only", text: t("ui.evaluate.matrix.corner") })), ...confusion.classes.map((id) => el("th", { scope: "col", class: "matrix-head", title: classOf(classes, id).name }, el("span", { class: "class-chip" }, classSwatch(classOf(classes, id)), el("span", { class: "class-chip-name", text: classOf(classes, id).name })))), el("th", { scope: "col", class: "num", text: t("ui.evaluate.images") }));
  const body = rows.map((row) => el("tr", {}, el("th", { scope: "row" }, el("span", { class: "class-chip" }, classSwatch(classOf(classes, row.truth)), el("span", { class: "class-chip-name", text: classOf(classes, row.truth).name }))), ...row.cells.map((cell) => el("td", { class: `matrix-cell ${cell.right ? "matrix-right" : "matrix-wrong"}`, style: `--share: ${(cell.count === 0 ? 0 : view.mode === "rows" ? cell.share : Math.max(cell.share, 0.05)).toFixed(2)}`, "aria-label": t("ui.evaluate.matrix.cell", { truth: classOf(classes, row.truth).name, answer: classOf(classes, cell.answer).name, n: formatNumber(cell.count), percent: formatPercent(cell.share) }) }, cellText(cell, view.mode))), el("td", { class: "num", text: formatNumber(row.total) })));
  return el("div", { class: "eval-matrix" }, toggle, el("div", { class: "table-frame" }, el("table", { class: "table matrix" }, el("caption", { class: "sr-only", text: t("ui.evaluate.matrix.caption") }), el("thead", {}, head), el("tbody", {}, ...body))), el("p", { class: "muted", text: t("ui.evaluate.matrix.help") }));
}

/**
 * Say where the intervals come from: the draws among the groups (among the images when no image was grouped with
 * another) and, when every draw gave the same number, the Wilson interval on the groups instead.
 * @param {Object} measure - the measure of a card (`groups`, `resamples`, the estimates).
 * @returns {HTMLElement} the paragraph.
 */
export function intervalHow(measure) {
  const images = measureN(measure);
  const groups = measure.groups ?? 0;
  // as many groups as images: no image was grouped with another, so the draws are among images, not groups
  const how = groups > 0 && groups === images ? t("ui.evaluate.measure.how_images", { images: formatNumber(images), resamples: formatNumber(measure.resamples ?? 0) }) : t("ui.evaluate.measure.how", { groups: formatNumber(groups), resamples: formatNumber(measure.resamples ?? 0) });
  return el("p", { class: "muted", text: usesWilson(measure) ? `${how} ${t("ui.evaluate.measure.wilson")}` : how });
}

/**
 * Choose the next step Evaluate suggests for the version shown, by a fixed rule (never automatic): a version that
 * could not be measured asks for more images kept to measure, or to learn again when more are kept now than it was
 * measured on and its type cannot measure a version again (classification); a version that is not the current one asks whether to
 * make it current; with one measured version only, more examples and another version show whether they help; with
 * several, Compare tells two of them apart. An anomaly version that misses most defects at its threshold says so
 * first, with what to try.
 * @param {{status: string, shown: number, current: number|null, measured: number, missed?: boolean, newer?: boolean}} state -
 *   the measure status of the version shown, its number, the current version, how many versions have a measure,
 *   whether it misses most defects at its threshold and whether more images are kept to measure now than it was
 *   measured on (for a type with no Measure again).
 * @returns {"reserve"|"learn_again"|"missed"|"current"|"label"|"compare"} the step.
 */
export function evaluateNext({ status, shown, current, measured, missed = false, newer = false }) {
  if (status === "not_enough_data" || status === "none") {
    return newer ? "learn_again" : "reserve";
  }
  if (missed) {
    return "missed";
  }
  if (shown !== current) {
    return "current";
  }
  return measured < 2 ? "label" : "compare";
}

/**
 * Give the sentence about the Likely answers: how many, their share of the images kept to measure, how many of them are
 * right and how many are Don't know, rounded as everywhere else (`likely-choice.js`): the share right and the low end
 * down (199 of 200 is 99%, never 100%), the high end up. The share right comes only with enough Likely answers,
 * with its 95% interval and whether that interval reaches the target; with fewer answers only the counts, as on the
 * coverage curve. A measure written before the interval existed keeps its plain sentence.
 * @param {{n: number, share: number, right?: number, min_answers?: number, accuracy: number|{value: number, low: number, high: number}|null}} likely - the `likely` of a measure.
 * @param {number} dont - the Don't know answers.
 * @param {number} target - the share right the Likely level aims at.
 * @returns {{key: string, params: Object<string, string>}} the i18n key and its parameters.
 */
export function likelyText(likely, dont, target) {
  const accuracy = likely.accuracy;
  const base = { n: formatNumber(likely.n), share: formatPercent(likely.share), dont: formatNumber(dont) };
  if (typeof accuracy === "number") {
    return { key: "ui.evaluate.measure.likely", params: { ...base, right: formatNumber(Math.round(accuracy * likely.n)), accuracy: percentDown(accuracy) } };
  }
  const right = formatNumber(likely.right ?? 0);
  if (!accuracy) {
    return { key: "ui.evaluate.measure.likely_few", params: { ...base, right, min: formatNumber(likely.min_answers ?? 10) } };
  }
  const verdict = accuracy.low >= target ? "ui.evaluate.measure.likely_reaches" : accuracy.high < target ? "ui.evaluate.measure.likely_below" : "ui.evaluate.measure.likely_unsure";
  return { key: verdict, params: { ...base, right, accuracy: percentDown(accuracy.value), low: percentDown(accuracy.low), high: percentUp(accuracy.high), target: targetPercent(target) } };
}

/**
 * Draw the measure of a version.
 * @param {Object} card - the version card.
 * @param {Array<Object>} classes - the classes of the type.
 * @param {{mode: string}} view - the mode of the matrix.
 * @param {Function} redraw - called after the mode of the matrix changed.
 * @returns {HTMLElement} the tiles, the likely line, the per-class table and the matrix; or the honest sentence (for the
 *   anomaly type, which measures Normal against abnormal and has no list of classes, the sentence with both counts,
 *   and once measured what its threshold catches; for a multi-label version the scores of each class and of the set).
 */
export function drawMeasure(card, classes, view, redraw) {
  const measure = card.measure ?? { status: "none", n: 0, classes: [] };
  const status = measureStatus(measure);
  if (status === "none") {
    return el("p", { class: "muted" }, noMeasureText(measure, "ui.evaluate.measure.none"), " ", reserveLink());
  }
  if (measure.multi_label) {
    // several classes per image: plain scores per class and for the whole set, no intervals and no matrix
    return drawMultiMeasure(card, classes, similarNote(measure));
  }
  if (status === "not_enough_data" && !Array.isArray(measure.classes)) {
    // the anomaly type measures two sides (Normal and abnormal), not a list of classes
    return el("div", { class: "eval-measure" }, el("p", { class: "notice-inline", role: "status", text: t("ui.models.versions.not_enough_anomaly", { normal: formatNumber(measure.normal ?? 0), abnormal: formatNumber(measure.abnormal ?? 0), floor: formatNumber(measure.floor ?? 0) }) }), similarNote(measure));
  }
  if (status === "not_enough_data") {
    const below = measure.classes.filter((item) => !item.enough);
    return el("div", { class: "eval-measure" }, el("p", { class: "notice-inline", role: "status", text: t("ui.evaluate.measure.not_enough", { n: formatNumber(measure.n), floor: measure.floor, classes: formatList(below.map((item) => classOf(classes, item.class).name)) }) }), similarNote(measure), drawPerClass(measure, classes));
  }
  if (measure.auroc) {
    // the anomaly type leads with what its threshold catches; how well it ranks (the AUROC) is a detail
    return drawAnomalyMeasure(card, [intervalHow(measure), similarNote(measure)]);
  }
  const n = t("ui.models.measure.images_n", { n: formatNumber(measure.n) });
  // each score says in one line what it is, where it first appears
  const tile = (label, key, hint) => el("div", { class: "metric" }, el("span", { class: "metric-label", text: label }), el("span", { class: "metric-note muted", text: t(hint) }), el("span", { class: "metric-value", text: formatDecimal(measure[key].value) }), el("span", { class: "metric-range", text: t("ui.models.measure.interval", { low: formatDecimal(measure[key].low), high: formatDecimal(measure[key].high) }) }), intervalBar(measure[key]), el("span", { class: "metric-note muted", text: n }));
  const likely = measure.likely;
  const target = card.likely_level?.source === "target" ? card.likely_level.target : (likely?.target ?? 0.9);
  const sentence = likely && likely.n > 0 ? likelyText(likely, measure.dont_know?.n ?? 0, target) : null;
  const kept = likely && likely.n === 0 ? t("ui.evaluate.measure.no_likely", { dont: formatNumber(measure.dont_know?.n ?? 0) }) : sentence ? t(sentence.key, sentence.params) : "";
  // the counts of the images kept to measure, and apart the suggestions counted as Runs and Versions count them
  const levels = [likely ? kept : "", suggestionsLine(card.suggested)].filter(Boolean).map((text) => el("p", { class: "muted", text }));
  return el("div", { class: "eval-measure" }, el("div", { class: "metrics" }, tile(t("ui.evaluate.macro"), "macro_f1", "ui.evaluate.hint.macro"), tile(t("ui.evaluate.accuracy"), "accuracy", "ui.evaluate.hint.accuracy"), tile(t("ui.evaluate.balanced"), "balanced_accuracy", "ui.evaluate.hint.balanced_accuracy")), ...levels, glossNote("ui.evaluate.gloss.metrics", intervalHow(measure)), similarNote(measure), el("h3", { text: t("ui.evaluate.perclass.title") }), el("p", { class: "muted", text: t("ui.evaluate.gloss.recall") }), drawPerClass(measure, classes), el("h3", { text: t("ui.evaluate.matrix.title") }), drawConfusion(measure.confusion, classes, view, redraw));
}
