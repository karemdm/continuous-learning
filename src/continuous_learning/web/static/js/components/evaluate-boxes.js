/**
 * The measure of a version of boxes in Evaluate: where the reference comes from and its n, at most one notice, the
 * four tiles (mAP50, mAP50-95, recall, precision) with their interval written and drawn, the table per class beside
 * the precision-recall curve, and the strip that says when the reference changed since the measure. When a class
 * has fewer reference boxes than the floor the tiles give way to one card that says which and how many, and the
 * table keeps the numbers of the classes that have enough. Nothing here promotes a version or a box: reference
 * images are reserved in Data.
 * @module components/evaluate-boxes
 */

import { el, svg } from "../shell/dom.js";
import { formatDecimal, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { leftOutText, measureStatus, noMeasureText } from "../shell/measure.js";
import { classChip, classOf } from "./class-chip.js";
import { glossNote } from "./evaluate-gloss.js";
import { intervalHow } from "./evaluate-measure.js";
import { tableToggle } from "./learning-curve.js";
import { similarNote } from "./version-card.js";

/** The size of the interval bar of a tile. */
const BAR = { width: 96, height: 8 };
/** The size and margins of the precision-recall curve. */
const CURVE = { width: 320, height: 240, left: 36, right: 12, top: 12, bottom: 32 };
/** The tiles, in order: the key of the measure and its label. */
const TILES = [["map50", "ui.evaluate.box.map"], ["map50_95", "ui.evaluate.box.map_strict"], ["recall", "ui.evaluate.box.recall"], ["precision", "ui.evaluate.box.precision"]];

/**
 * Write a value with its interval in words.
 * @param {{value: number, low: number, high: number}} estimate - the value and its 95% interval.
 * @returns {string} for example "0.41 (0.30 to 0.52)".
 */
export function boxRange(estimate) {
  return t("ui.evaluate.box.range", { value: formatDecimal(estimate.value), low: formatDecimal(estimate.low), high: formatDecimal(estimate.high) });
}

/**
 * Place an interval on the bar of a tile.
 * @param {{value: number, low: number, high: number}} estimate - the value and its interval, in 0..1.
 * @param {number} [width] - the width of the bar in pixels.
 * @returns {{low: number, high: number, point: number}} the x of the band ends and of the point.
 */
export function barPlaces(estimate, width = BAR.width) {
  const at = (value) => Math.round(Math.min(1, Math.max(0, value)) * width * 10) / 10;
  return { low: at(estimate.low), high: at(estimate.high), point: at(estimate.value) };
}

/**
 * Find the class that keeps the headline from being shown: the one with the fewest reference boxes under the floor.
 * @param {Object} measure - a measure of boxes (`classes` with `instances` and `enough`).
 * @returns {{class: string, instances: number}|null} the class, or null when every class has enough.
 */
export function shortClass(measure) {
  const below = (measure.classes ?? []).filter((row) => !row.enough).sort((a, b) => a.instances - b.instances);
  return below.length === 0 ? null : { class: below[0].class, instances: below[0].instances };
}

/**
 * Tell how much of the reference is left since the version was measured.
 * @param {Object} measure - the measure of the card (`subset.total`: the reference images when it was made).
 * @param {number|null} now - the reference images now (`labels/summary` `reference.total`), or null when unknown.
 * @returns {{made: number, left: number}|null} the two counts, or null when nothing changed.
 */
export function referenceLeft(measure, now) {
  const made = measure?.subset?.total;
  if (typeof made !== "number" || typeof now !== "number" || now >= made) {
    return null;
  }
  return { made, left: now };
}

/**
 * Say how much of the reference lists every object.
 * @param {{images: number, of: number}|undefined} complete - the `complete` of a measure.
 * @returns {"all"|"some"|"none"} the word of the chip.
 */
export function completeWord(complete) {
  if (!complete || complete.images === 0) {
    return "none";
  }
  return complete.images >= complete.of ? "all" : "some";
}

/**
 * Work out the drawing of the precision-recall curve.
 * @param {{recall: number[], precision: number[]}} curve - the curve of the measure.
 * @param {{value: number}|null} recall - the recall at the saved threshold.
 * @param {{value: number}|null} precision - the precision at the saved threshold.
 * @param {Object} [box] - the size and margins.
 * @returns {{line: string, point: {x: number, y: number}|null, ticks: Array<{at: number, x: number, y: number}>}}
 *   the `points` of the polyline, the operating point and the ticks of both axes (y grows downwards).
 */
export function curveDrawing(curve, recall, precision, box = CURVE) {
  const width = box.width - box.left - box.right;
  const height = box.height - box.top - box.bottom;
  const x = (value) => Math.round((box.left + value * width) * 10) / 10;
  const y = (value) => Math.round((box.top + (1 - value) * height) * 10) / 10;
  const line = curve.recall.map((value, index) => `${x(value)},${y(curve.precision[index])}`).join(" ");
  const point = recall && precision ? { x: x(recall.value), y: y(precision.value) } : null;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((at) => ({ at, x: x(at), y: y(at) }));
  return { line, point, ticks };
}

/**
 * Draw the interval bar of a tile (decoration: its text is in the tile).
 * @param {{value: number, low: number, high: number}} estimate - the value and its interval.
 * @returns {SVGElement} the bar.
 */
function intervalBar(estimate) {
  const place = barPlaces(estimate);
  const root = svg("svg", { class: "interval-bar", width: BAR.width + 12, height: 14, viewBox: `-6 -3 ${BAR.width + 12} 14`, "aria-hidden": "true", focusable: "false" });
  root.append(svg("rect", { class: "interval-track", x: 0, y: 2, width: BAR.width, height: 4, rx: 2 }), svg("rect", { class: "interval-band", x: place.low, y: 2, width: Math.max(1, place.high - place.low), height: 4, rx: 2 }), svg("circle", { class: "interval-point", cx: place.point, cy: 4, r: 5 }));
  return root;
}

/**
 * Draw one tile.
 * @param {string} label - the name of the number.
 * @param {{value: number, low: number, high: number}|null} estimate - the number, or null when it is not available.
 * @param {string} note - the n, or why it is not available.
 * @param {boolean} wide - the tile is the primary number (mAP50); it is marked, not drawn wider.
 * @returns {HTMLElement} the tile.
 */
function boxTile(label, estimate, note, wide) {
  if (!estimate) {
    return el("li", { class: "metric box-tile box-tile-off" }, el("span", { class: "metric-label", text: label }), el("span", { class: "metric-note", text: note }));
  }
  return el("li", { class: `metric box-tile${wide ? " box-tile-main" : ""}` }, el("span", { class: "metric-label", text: label }), el("span", { class: "metric-value", text: formatDecimal(estimate.value) }), el("span", { class: "metric-range", text: t("ui.models.measure.interval", { low: formatDecimal(estimate.low), high: formatDecimal(estimate.high) }) }), intervalBar(estimate), el("span", { class: "metric-note muted", text: note }));
}

/**
 * Draw the four tiles, or the card that says which class has too few reference boxes.
 * @param {Object} measure - the measure of the card.
 * @param {Array<Object>} classes - the classes of the type.
 * @param {string} dataHref - where reference images are reserved.
 * @returns {HTMLElement} the tiles or the card.
 */
function drawTiles(measure, classes, dataHref) {
  const short = shortClass(measure);
  if (short) {
    return el("div", { class: "box-short", role: "status" }, el("span", { class: "ring-dashed ring-lg", "aria-hidden": "true" }), el("p", { text: t("ui.evaluate.box.not_enough", { class: classOf(classes, short.class).name, count: short.instances, n: formatNumber(short.instances), floor: measure.floor }) }), el("a", { class: "btn btn-secondary btn-sm", href: dataHref, text: t("ui.models.boxrun.reserve") }));
  }
  const n = t("ui.models.measure.box_n", { images: formatNumber(measure.n.images), boxes: formatNumber(measure.n.instances) });
  const precisionNote = measure.precision ? t("ui.evaluate.box.complete_n", { images: formatNumber(measure.complete?.images ?? 0) }) : t("ui.evaluate.box.precision_off");
  return el("ul", { class: "box-tiles", "aria-label": t("ui.evaluate.box.tiles") }, ...TILES.map(([key, label]) => boxTile(t(label), measure[key] ?? null, key === "precision" ? precisionNote : n, key === "map50")));
}

/**
 * Draw the table per class: images, boxes, AP50 with its interval and recall; a class under the floor says how many
 * boxes it has of the ones it needs, with no number.
 * @param {Object} measure - the measure of the card.
 * @param {Array<Object>} classes - the classes of the type.
 * @param {Function|null} onErrors - opens the errors view for a class id (null: no link at the end of the rows).
 * @param {Array<string>|null} trained - the class ids the version learned (null: not known, every class counts); a
 *   class it did not learn says so instead of showing the zero it scores.
 * @returns {HTMLElement} the table.
 */
function drawBoxClasses(measure, classes, onErrors, trained) {
  const rows = (measure.classes ?? []).map((row) => {
    if (trained && !trained.includes(row.class)) {
      return el("tr", {}, el("td", {}, classChip(classOf(classes, row.class))), el("td", { class: "num", text: formatNumber(row.images) }), el("td", { class: "num", text: formatNumber(row.instances) }), el("td", { class: "num", colspan: 2, text: t("ui.evaluate.box.row_untrained") }), onErrors ? el("td", {}) : null);
    }
    const ap = row.ap50 ? el("td", { class: "num", text: boxRange(row.ap50) }) : el("td", { class: "num" }, el("span", { class: "short-cell" }, el("span", { class: "ring-dashed", "aria-hidden": "true" }), el("span", { text: t("ui.evaluate.box.row_short", { n: formatNumber(row.instances), floor: measure.floor }) })));
    return el("tr", {}, el("td", {}, classChip(classOf(classes, row.class))), el("td", { class: "num", text: formatNumber(row.images) }), el("td", { class: "num", text: formatNumber(row.instances) }), ap, el("td", { class: "num", text: row.recall ? boxRange(row.recall) : "–" }), onErrors ? el("td", { class: "num" }, row.instances > 0 ? el("button", { type: "button", class: "btn btn-ghost btn-sm", text: t("ui.evaluate.errors.see"), onclick: () => onErrors(row.class) }) : null) : null);  // a class with no boxes kept to measure has no errors to see
  });
  const head = ["ui.evaluate.class", "ui.evaluate.images", "ui.evaluate.box.boxes", "ui.evaluate.box.ap", "ui.evaluate.box.recall"];
  return el("div", { class: "table-frame" }, el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.evaluate.box.classes_caption") }), el("thead", {}, el("tr", {}, ...head.map((key, index) => el("th", { scope: "col", class: index === 0 ? null : "num", text: t(key) })), onErrors ? el("th", { scope: "col", class: "num" }, el("span", { class: "sr-only", text: t("ui.evaluate.errors.show") })) : null)), el("tbody", {}, ...rows)));
}

/**
 * Draw the precision-recall curve at IoU 0.5 with the saved operating point, its sentence and its table, in a
 * disclosure that starts open from 768 px and closed on a phone.
 * @param {Object} measure - the measure of the card (`curve`, `recall`, `precision`).
 * @returns {HTMLElement|null} the disclosure, or null when the measure has no curve.
 */
function drawCurve(measure) {
  if (!measure.curve) {
    return null;
  }
  const drawing = curveDrawing(measure.curve, measure.recall, measure.precision);
  const said = measure.precision ? t("ui.evaluate.box.curve_point", { recall: formatDecimal(measure.recall.value), precision: formatDecimal(measure.precision.value) }) : "";
  const root = svg("svg", { class: "chart pr-svg", viewBox: `0 0 ${CURVE.width} ${CURVE.height}`, role: "img", "aria-label": `${t("ui.evaluate.box.curve")}. ${said}` });
  const bottom = CURVE.height - CURVE.bottom;
  for (const tick of drawing.ticks) {
    root.append(svg("line", { class: "chart-grid", x1: CURVE.left, x2: CURVE.width - CURVE.right, y1: tick.y, y2: tick.y }));
    const left = svg("text", { class: "chart-tick", x: CURVE.left - 6, y: tick.y + 4, "text-anchor": "end" });
    left.textContent = formatDecimal(tick.at);
    const under = svg("text", { class: "chart-tick", x: tick.x, y: bottom + 14, "text-anchor": "middle" });
    under.textContent = formatDecimal(tick.at);
    root.append(left, under);
  }
  const xName = svg("text", { class: "chart-tick", x: CURVE.left + (CURVE.width - CURVE.left - CURVE.right) / 2, y: CURVE.height - 2, "text-anchor": "middle" });
  xName.textContent = t("ui.evaluate.box.recall");
  root.append(xName, svg("polyline", { class: "pr-line", points: drawing.line, fill: "none" }));
  if (drawing.point) {
    const label = svg("text", { class: "pr-point-label", x: Math.min(drawing.point.x + 8, CURVE.width - 90), y: Math.max(drawing.point.y - 8, 12) });
    label.textContent = t("ui.evaluate.box.saved_point");
    root.append(svg("circle", { class: "pr-point", cx: drawing.point.x, cy: drawing.point.y, r: 5 }), label);
  }
  const rows = measure.curve.recall.filter((_, index) => index % 10 === 0).map((recall, index) => el("tr", {}, el("td", { class: "num", text: formatDecimal(recall) }), el("td", { class: "num", text: formatDecimal(measure.curve.precision[index * 10]) })));
  const table = el("div", { class: "table-frame chart-table" }, el("table", { class: "table" }, el("thead", {}, el("tr", {}, el("th", { scope: "col", class: "num", text: t("ui.evaluate.box.recall") }), el("th", { scope: "col", class: "num", text: t("ui.evaluate.box.precision") }))), el("tbody", {}, ...rows)));
  const figure = el("figure", { class: "pr-figure" }, root, said ? el("p", { class: "muted", text: said }) : null, tableToggle(table, t("ui.evaluate.box.curve")), table);
  const wide = typeof window === "undefined" || window.matchMedia?.("(min-width: 768px)").matches !== false;
  return el("details", { class: "pr-disclosure", open: wide }, el("summary", { class: "chart-title", text: t("ui.evaluate.box.curve") }), figure);
}

/**
 * Draw the source chip, the chips of the measure and the one notice.
 * @param {Object} measure - the measure of the card.
 * @returns {HTMLElement} the head of the measure.
 */
function drawSource(measure) {
  const subset = measure.subset ?? { total: measure.n.images, used: measure.n.images };
  const source = subset.used < subset.total ? t("ui.evaluate.box.source_sample", { total: formatNumber(subset.total), used: formatNumber(subset.used), boxes: formatNumber(measure.n.instances) }) : t("ui.evaluate.box.source", { total: formatNumber(subset.total), boxes: formatNumber(measure.n.instances) });
  const word = completeWord(measure.complete);
  const chips = el("div", { class: "box-chips" }, el("span", { class: "badge", text: source }), el("span", { class: "badge", text: t(`ui.evaluate.box.complete.${word}`) }), measure.left_out > 0 ? el("span", { class: "badge", text: leftOutText(measure, "ui.evaluate.left_out") }) : null, measure.small_sample ? el("span", { class: "badge badge-warn", title: t("ui.evaluate.box.few_tip"), tabindex: "0" }, icon("warning"), el("span", { text: t("ui.evaluate.box.few") }), el("span", { class: "sr-only", text: t("ui.evaluate.box.few_tip") })) : null);
  const notice = el("div", { class: "box-caption" }, el("p", { text: word === "all" ? t("ui.evaluate.box.range_help") : `${t("ui.evaluate.box.range_help")} ${t("ui.evaluate.box.incomplete")}` }), el("details", {}, el("summary", { text: t("ui.evaluate.box.more") }), intervalHow(measure), measure.small_sample ? el("p", { text: t("ui.evaluate.box.few_tip") }) : null));
  return el("div", { class: "box-source" }, chips, notice);
}

/**
 * Draw the measure of a version of boxes.
 * @param {Object} card - the version card.
 * @param {Array<Object>} classes - the classes of the type.
 * @param {{reference: number|null, dataHref: string, onErrors: Function|null, onMeasure: Function|null, leaveOut: boolean}} options - the
 *   reference images now, where they are reserved, what "See errors" does (called with a class id, or with nothing for all), what "Measure again" does (null: no
 *   button) and the saved choice to leave difficult boxes out (a measure made with the other choice says so).
 * @returns {HTMLElement} the measure, or the honest sentence when there is none.
 */
export function drawBoxMeasure(card, classes, { reference, dataHref, onErrors = null, onMeasure = null, leaveOut = false }) {
  const measure = card.measure ?? { status: "none" };
  if (measureStatus(measure) === "none") {
    return el("div", { class: "eval-measure" }, el("p", { class: "muted", text: noMeasureText(measure, "ui.models.boxrun.no_reference") }), el("a", { class: "btn btn-secondary btn-sm", href: dataHref, text: t("ui.models.boxrun.reserve") }));
  }
  const left = referenceLeft(measure, reference);
  const changed = left ? el("div", { class: "notice notice-info", role: "status" }, el("p", { text: t("ui.evaluate.box.changed", { n: formatNumber(left.made), m: formatNumber(left.left) }) }), el("span", { class: "badge", text: t("ui.evaluate.box.as_measured") }), onMeasure ? el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.evaluate.box.measure_again"), onclick: onMeasure }) : null) : null;
  const stale = (measure.leave_out_difficult ?? false) === leaveOut ? null : el("div", { class: "notice notice-info", role: "status" }, el("p", { text: t(leaveOut ? "ui.evaluate.options.stale_on" : "ui.evaluate.options.stale_off") }), onMeasure ? el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.evaluate.box.measure_again"), onclick: onMeasure }) : null);
  const tiles = drawTiles(measure, classes, dataHref);
  const gloss = glossNote("ui.evaluate.box.gloss", ...(shortClass(measure) ? [] : ["ui.evaluate.box.threshold_note"]));
  const body = el("div", { class: "box-classes" }, el("div", { class: "box-classes-table" }, el("h3", { text: t("ui.evaluate.box.classes_title") }), drawBoxClasses(measure, classes, onErrors, Array.isArray(card.classes) ? card.classes : null)), drawCurve(measure));
  return el("div", { class: "eval-measure" }, drawSource(measure), changed, stale, similarNote(measure), tiles, gloss, body);
}
