/**
 * The ROC curve of the Threshold card of Evaluate for the anomaly type: for every threshold, the share of the defect
 * images found against the share of the Normal images flagged, on the images kept to measure, with the threshold of
 * the version and the one the goal previews marked on it, and a table that says the same in numbers. Drawn in a card
 * at the width of its container like the other charts of Evaluate, so the text keeps its size.
 * @module components/evaluate-roc
 */

import { el, svg } from "../shell/dom.js";
import { formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { tableToggle } from "./learning-curve.js";

/** The size and margins of the curve before it knows the width of its container. */
const BOX = { width: 560, height: 280, left: 56, right: 16, top: 16, bottom: 40 };
/** The height of the curve: a share of its width, between these two. */
const HEIGHT = { low: 240, high: 360, share: 0.55 };
/** The most rows the table shows: points spread over the curve, its two ends included. */
const ROWS = 11;
/** The size of the name of a marked threshold: about the width of a letter, the height of a line, the gap to the point. */
const LABEL = { letter: 6.5, line: 14, gap: 8 };

/**
 * Give the box of the curve for the width of its container.
 * @param {number} width - the width in pixels.
 * @returns {{width: number, height: number, left: number, right: number, top: number, bottom: number}} the box.
 */
export function rocBox(width) {
  const height = Math.round(Math.min(HEIGHT.high, Math.max(HEIGHT.low, width * HEIGHT.share)));
  return { ...BOX, width: Math.round(width), height };
}

/**
 * Place the curve, the marked thresholds and the ticks in the box.
 * @param {{flagged: number[], found: number[]}} roc - the curve, shares from 0 to 1.
 * @param {Array<{flagged: number, found: number}>} marks - the thresholds to mark.
 * @param {Object} [box] - the box of the curve (`rocBox`).
 * @returns {{line: string, marks: Array<{x: number, y: number}>, ticks: Array<{at: number, x: number, y: number}>}} the drawing.
 */
export function rocDrawing(roc, marks, box = BOX) {
  const width = box.width - box.left - box.right;
  const height = box.height - box.top - box.bottom;
  const x = (value) => Math.round((box.left + value * width) * 10) / 10;
  const y = (value) => Math.round((box.top + (1 - value) * height) * 10) / 10;
  const line = roc.flagged.map((value, index) => `${x(value)},${y(roc.found[index])}`).join(" ");
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((at) => ({ at, x: x(at), y: y(at) }));
  return { line, marks: marks.map((mark) => ({ x: x(mark.flagged), y: y(mark.found) })), ticks };
}

/**
 * Place the name of a marked threshold where the curve never runs. The curve only goes up and to the right, so the
 * corner above and to the left of a point and the one below and to the right of it are always free: the name goes
 * above-left when it fits, else below-right, else above-left kept inside the box. A name that would cover the one
 * placed before moves one line further from the curve.
 * @param {{x: number, y: number}} point - the point.
 * @param {string} text - the name.
 * @param {Object} box - the box of the curve.
 * @param {Array<{x: number, y: number, width: number}>} placed - the names placed already (their left, baseline, width).
 * @returns {{x: number, y: number, width: number}} the left end and the baseline of the name, and its width.
 */
export function rocLabelPlace(point, text, box, placed = []) {
  const width = text.length * LABEL.letter;
  const above = { x: point.x - LABEL.gap - width, y: point.y - LABEL.gap, width };
  const below = { x: point.x + LABEL.gap, y: point.y + LABEL.gap + LABEL.line - 3, width };
  const fitsAbove = above.x >= box.left + 4 && above.y - LABEL.line >= box.top;
  const fitsBelow = below.x + width <= box.width - box.right && below.y <= box.height - box.bottom - 4;
  const place = fitsAbove ? above : fitsBelow ? below : { x: Math.max(box.left + 4, above.x), y: Math.max(box.top + LABEL.line, above.y), width };
  const step = place === below ? LABEL.line : -LABEL.line;
  while (placed.some((other) => Math.abs(other.y - place.y) < LABEL.line && place.x < other.x + other.width && other.x < place.x + width)) {
    place.y += step;
  }
  return place;
}

/**
 * Pick the rows of the table: at most `ROWS` points spread over the curve, the first and the last always.
 * @param {{flagged: number[], found: number[]}} roc - the curve.
 * @returns {Array<[number, number]>} the shares flagged and found of each row.
 */
export function rocRows(roc) {
  const last = roc.flagged.length - 1;
  const step = Math.max(1, last / (ROWS - 1));
  const picked = new Set();
  for (let at = 0; at < last; at += step) {
    picked.add(Math.round(at));
  }
  picked.add(last);
  return [...picked].map((index) => [roc.flagged[index], roc.found[index]]);
}

/**
 * Make a text of the chart.
 * @param {string} content - the text.
 * @param {Object} attributes - its class, place and anchor.
 * @returns {SVGElement} the text.
 */
function chartText(content, attributes) {
  const node = svg("text", { class: "chart-tick", ...attributes });
  node.textContent = content;
  return node;
}

/**
 * Draw the axes and their names: the name of x under its ticks, the name of y along the left edge.
 * @param {Array<{at: number, x: number, y: number}>} ticks - the ticks.
 * @param {Object} box - the box of the curve.
 * @returns {Array<SVGElement>} the grid lines and the texts.
 */
function drawAxes(ticks, box) {
  const bottom = box.height - box.bottom;
  const parts = [];
  for (const tick of ticks) {
    parts.push(svg("line", { class: "chart-grid", x1: box.left, x2: box.width - box.right, y1: tick.y, y2: tick.y }));
    parts.push(chartText(formatPercent(tick.at), { x: box.left - 6, y: tick.y + 4, "text-anchor": "end" }));
    parts.push(chartText(formatPercent(tick.at), { x: tick.x, y: bottom + 16, "text-anchor": "middle" }));
  }
  const middle = box.top + (bottom - box.top) / 2;
  parts.push(chartText(t("ui.evaluate.anomaly.flagged"), { x: box.left + (box.width - box.left - box.right) / 2, y: box.height - 4, "text-anchor": "middle" }));
  parts.push(chartText(t("ui.evaluate.anomaly.found"), { x: 14, y: middle, "text-anchor": "middle", transform: `rotate(-90 14 ${middle})` }));
  return parts;
}

/**
 * Draw the curve for a width: the viewBox is that width in pixels, so the text keeps its size.
 * @param {Object} c - the chart: `root` (the svg), `roc`, `shown` (the marks with shares), `painted` (the last width).
 * @param {number} width - the width of the container in pixels.
 */
function paintRoc(c, width) {
  const next = Math.round(width);
  if (next <= 0 || next === c.painted) {
    return;
  }
  c.painted = next;
  const box = rocBox(next);
  const drawing = rocDrawing(c.roc, c.shown.map((mark) => ({ flagged: mark.at.normal_flagged.value, found: mark.at.defects_found.value })), box);
  const chance = svg("line", { class: "chart-grid roc-chance", x1: box.left, y1: box.height - box.bottom, x2: box.width - box.right, y2: box.top });
  const parts = [...drawAxes(drawing.ticks, box), chance, svg("polyline", { class: "pr-line", points: drawing.line, fill: "none" })];
  const placed = [];
  drawing.marks.forEach((point, index) => {
    const place = rocLabelPlace(point, c.shown[index].label, box, placed);
    placed.push(place);
    const label = svg("text", { class: "pr-point-label roc-point-label", x: place.x, y: place.y });
    label.textContent = c.shown[index].label;
    parts.push(svg("circle", { class: `pr-point${index > 0 ? " roc-point-preview" : ""}`, cx: point.x, cy: point.y, r: 5 }), label);
  });
  c.root.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
  c.root.replaceChildren(...parts);
}

/**
 * Draw the ROC curve with the thresholds marked on it, in a disclosure that starts open from 768 px.
 * @param {{flagged: number[], found: number[]}} roc - `roc` of `GET .../threshold`.
 * @param {Array<{label: string, at: {defects_found: Object, normal_flagged: Object}|null|undefined}>} marks - the
 *   thresholds to mark (the one of the version, the previewed one) and their names; one without shares is skipped.
 * @returns {HTMLElement} the disclosure.
 */
export function drawRoc(roc, marks) {
  const shown = marks.filter((mark) => mark.at?.defects_found?.value != null && mark.at?.normal_flagged?.value != null);
  const root = svg("svg", { class: "chart curve-svg roc-svg", role: "img", "aria-label": t("ui.threshold.roc") });
  const chart = el("div", { class: "curve-chart" }, root);
  const c = { root, roc, shown, painted: 0 };
  paintRoc(c, BOX.width);
  if (typeof ResizeObserver === "function") {
    new ResizeObserver((entries) => paintRoc(c, entries[0].contentRect.width)).observe(chart);
  }
  const rows = rocRows(roc).map(([flagged, found]) => el("tr", {}, el("td", { class: "num", text: formatPercent(flagged) }), el("td", { class: "num", text: formatPercent(found) })));
  const table = el("div", { class: "table-frame chart-table" }, el("table", { class: "table" }, el("thead", {}, el("tr", {}, el("th", { scope: "col", class: "num", text: t("ui.evaluate.anomaly.flagged") }), el("th", { scope: "col", class: "num", text: t("ui.evaluate.anomaly.found") }))), el("tbody", {}, ...rows)));
  const side = el("div", { class: "roc-side" }, el("p", { class: "muted", text: t("ui.threshold.roc_help") }), tableToggle(table, t("ui.threshold.roc")), table);
  const figure = el("figure", { class: "chart-figure roc-figure" }, chart, side);
  const wide = typeof window === "undefined" || window.matchMedia?.("(min-width: 768px)").matches !== false;
  return el("details", { class: "pr-disclosure", open: wide }, el("summary", { class: "chart-title", text: t("ui.threshold.roc") }), figure);
}
