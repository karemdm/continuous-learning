/**
 * The ROC curve of the Threshold card of Evaluate for the anomaly type: for every threshold, the share of the defect
 * images found against the share of the Normal images flagged, on the images kept to measure, with the threshold of
 * the version and the one the goal previews marked on it, and a table that says the same in numbers.
 * @module components/evaluate-roc
 */

import { el, svg } from "../shell/dom.js";
import { formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { tableToggle } from "./learning-curve.js";

/** The size and margins of the curve, as the precision-recall curve of boxes. */
const BOX = { width: 320, height: 240, left: 40, right: 12, top: 12, bottom: 32 };
/** The most rows the table shows: points spread over the curve, its two ends included. */
const ROWS = 11;

/**
 * Place the curve, the marked thresholds and the ticks in the box.
 * @param {{flagged: number[], found: number[]}} roc - the curve, shares from 0 to 1.
 * @param {Array<{flagged: number, found: number}>} marks - the thresholds to mark.
 * @returns {{line: string, marks: Array<{x: number, y: number}>, ticks: Array<{at: number, x: number, y: number}>}} the drawing.
 */
export function rocDrawing(roc, marks) {
  const width = BOX.width - BOX.left - BOX.right;
  const height = BOX.height - BOX.top - BOX.bottom;
  const x = (value) => Math.round((BOX.left + value * width) * 10) / 10;
  const y = (value) => Math.round((BOX.top + (1 - value) * height) * 10) / 10;
  const line = roc.flagged.map((value, index) => `${x(value)},${y(roc.found[index])}`).join(" ");
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((at) => ({ at, x: x(at), y: y(at) }));
  return { line, marks: marks.map((mark) => ({ x: x(mark.flagged), y: y(mark.found) })), ticks };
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
 * Draw the axes and their names.
 * @param {SVGElement} root - the chart.
 * @param {Array<{at: number, x: number, y: number}>} ticks - the ticks.
 */
function drawAxes(root, ticks) {
  const bottom = BOX.height - BOX.bottom;
  for (const tick of ticks) {
    root.append(svg("line", { class: "chart-grid", x1: BOX.left, x2: BOX.width - BOX.right, y1: tick.y, y2: tick.y }));
    const left = svg("text", { class: "chart-tick", x: BOX.left - 6, y: tick.y + 4, "text-anchor": "end" });
    left.textContent = formatPercent(tick.at);
    const under = svg("text", { class: "chart-tick", x: tick.x, y: bottom + 14, "text-anchor": "middle" });
    under.textContent = formatPercent(tick.at);
    root.append(left, under);
  }
  const xName = svg("text", { class: "chart-tick", x: BOX.left + (BOX.width - BOX.left - BOX.right) / 2, y: BOX.height - 2, "text-anchor": "middle" });
  xName.textContent = t("ui.evaluate.anomaly.flagged");
  const yName = svg("text", { class: "chart-tick", x: BOX.left + 4, y: BOX.top + 10 });
  yName.textContent = t("ui.evaluate.anomaly.found");
  root.append(xName, yName);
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
  const drawing = rocDrawing(roc, shown.map((mark) => ({ flagged: mark.at.normal_flagged.value, found: mark.at.defects_found.value })));
  const root = svg("svg", { class: "chart pr-svg", viewBox: `0 0 ${BOX.width} ${BOX.height}`, role: "img", "aria-label": t("ui.threshold.roc") });
  drawAxes(root, drawing.ticks);
  root.append(svg("line", { class: "chart-grid roc-chance", x1: BOX.left, y1: BOX.height - BOX.bottom, x2: BOX.width - BOX.right, y2: BOX.top }));
  root.append(svg("polyline", { class: "pr-line", points: drawing.line, fill: "none" }));
  drawing.marks.forEach((point, index) => {
    const label = svg("text", { class: "pr-point-label", x: Math.min(point.x + 8, BOX.width - 70), y: Math.min(point.y + 4 + index * 14, BOX.height - BOX.bottom - 4) });
    label.textContent = shown[index].label;
    root.append(svg("circle", { class: `pr-point${index > 0 ? " roc-point-preview" : ""}`, cx: point.x, cy: point.y, r: 5 }), label);
  });
  const rows = rocRows(roc).map(([flagged, found]) => el("tr", {}, el("td", { class: "num", text: formatPercent(flagged) }), el("td", { class: "num", text: formatPercent(found) })));
  const table = el("div", { class: "table-frame chart-table" }, el("table", { class: "table" }, el("thead", {}, el("tr", {}, el("th", { scope: "col", class: "num", text: t("ui.evaluate.anomaly.flagged") }), el("th", { scope: "col", class: "num", text: t("ui.evaluate.anomaly.found") }))), el("tbody", {}, ...rows)));
  const figure = el("figure", { class: "pr-figure" }, root, el("p", { class: "muted", text: t("ui.threshold.roc_help") }), tableToggle(table, t("ui.threshold.roc")), table);
  const wide = typeof window === "undefined" || window.matchMedia?.("(min-width: 768px)").matches !== false;
  return el("details", { class: "pr-disclosure", open: wide }, el("summary", { class: "chart-title", text: t("ui.threshold.roc") }), figure);
}
