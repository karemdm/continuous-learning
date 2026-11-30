/**
 * The learning curve: the macro-F1 of each version on the reference images (with its 95% interval as a band) against
 * the examples per class it learned from, so a person sees whether more examples still help. Inline SVG, no library,
 * with a text summary and a table of the same numbers. All versions share the reference images, so the points are
 * correlated: the note under the chart says that overlapping bands do not tell two versions apart (Compare does).
 * @module components/learning-curve
 */

import { el } from "../shell/dom.js";
import { formatDecimal } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { rangeText } from "../shell/measure.js";

const SVG = "http://www.w3.org/2000/svg";
const BOX = { width: 560, height: 220, left: 40, right: 16, top: 12, bottom: 30 };

/**
 * Work out where the points, the band and the ticks of the curve go.
 * @param {Array<{x: number, value: number, low: number, high: number}>} points - the versions, by examples per class.
 * @param {{width: number, height: number, left: number, right: number, top: number, bottom: number}} [box] - the size
 *   of the drawing and its margins.
 * @returns {{points: Array<Object>, band: string, xTicks: Array<{x: number, value: number}>, yTicks: Array<{y: number, value: number}>}}
 *   the coordinates (y grows downwards); `band` is the `points` attribute of the polygon of the intervals.
 */
export function curveLayout(points, box = BOX) {
  const xs = points.map((point) => point.x);
  const low = Math.min(...xs, Infinity);
  const high = Math.max(...xs, -Infinity);
  const span = high - low || 1;
  const width = box.width - box.left - box.right;
  const height = box.height - box.top - box.bottom;
  // versions with the same examples per class sit side by side, in the order they were made
  const x = (value, index) => (high === low ? box.left + (width * (index + 1)) / (points.length + 1) : box.left + (width * (value - low)) / span);
  const y = (value) => box.top + height - height * Math.min(1, Math.max(0, value));
  const placed = points.map((point, index) => ({ ...point, px: x(point.x, index), py: y(point.value), pLow: y(point.low), pHigh: y(point.high) }));
  const upper = placed.map((point) => `${point.px.toFixed(1)},${point.pHigh.toFixed(1)}`);
  const lower = [...placed].reverse().map((point) => `${point.px.toFixed(1)},${point.pLow.toFixed(1)}`);
  return {
    points: placed,
    band: placed.length > 1 ? [...upper, ...lower].join(" ") : "",
    xTicks: placed.map((point) => ({ x: point.px, value: point.x })),
    yTicks: [0, 0.5, 1].map((value) => ({ y: y(value), value })),
  };
}

/**
 * Make an SVG element.
 * @param {string} name - the tag.
 * @param {Object} attributes - its attributes.
 * @returns {SVGElement} the element.
 */
function svg(name, attributes = {}) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) {
    node.setAttribute(key, String(value));
  }
  return node;
}

/**
 * Draw the learning curve with its table.
 * @param {Array<{number: number, x: number, value: number, low: number, high: number, current: boolean}>} points - the
 *   measured versions (`curvePoints`).
 * @returns {HTMLElement} the figure, the table toggle and the note.
 */
export function drawLearningCurve(points) {
  const layout = curveLayout(points);
  const summary = t("ui.evaluate.curve.summary", { count: points.length });
  const root = svg("svg", { class: "chart", viewBox: `0 0 ${BOX.width} ${BOX.height}`, role: "img", "aria-label": summary });
  for (const tick of layout.yTicks) {
    root.append(svg("line", { class: "chart-grid", x1: BOX.left, x2: BOX.width - BOX.right, y1: tick.y, y2: tick.y }));
    const label = svg("text", { class: "chart-tick", x: BOX.left - 5, y: tick.y + 4, "text-anchor": "end" });
    label.textContent = formatDecimal(tick.value, 1);
    root.append(label);
  }
  if (layout.band) {
    root.append(svg("polygon", { class: "chart-band", points: layout.band }));
  }
  if (layout.points.length > 1) {
    root.append(svg("polyline", { class: "chart-line chart-line-curve", points: layout.points.map((point) => `${point.px.toFixed(1)},${point.py.toFixed(1)}`).join(" ") }));
  }
  for (const point of layout.points) {
    root.append(svg("circle", { class: "chart-dot chart-line-curve", cx: point.px.toFixed(1), cy: point.py.toFixed(1), r: point.current ? 6 : 4 }));
    const label = svg("text", { class: "chart-tick", x: point.px, y: BOX.height - 14, "text-anchor": "middle" });
    label.textContent = formatDecimal(point.x, point.x % 1 === 0 ? 0 : 1);
    root.append(label);
    const name = svg("text", { class: "chart-tick", x: point.px, y: BOX.height - 3, "text-anchor": "middle" });
    name.textContent = `m${point.number}`;
    root.append(name);
  }
  const rows = points.map((point) => el("tr", {}, el("td", {}, `m${point.number}`), el("td", { class: "num", text: formatDecimal(point.x, 1) }), el("td", { class: "num", text: rangeText(point) }), el("td", { text: point.current ? t("ui.models.versions.current") : "" })));
  const table = el("div", { class: "table-frame chart-table", hidden: true }, el("table", { class: "table" }, el("thead", {}, el("tr", {}, el("th", { scope: "col", text: t("ui.models.versions.col_version") }), el("th", { scope: "col", class: "num", text: t("ui.evaluate.curve.x") }), el("th", { scope: "col", class: "num", text: t("ui.evaluate.macro") }), el("th", { scope: "col", text: "" }))), el("tbody", {}, ...rows)));
  const toggle = el("button", { type: "button", class: "btn btn-ghost btn-sm", "aria-expanded": "false", text: t("ui.models.chart.table"), onclick: () => {
    table.hidden = !table.hidden;
    toggle.setAttribute("aria-expanded", String(!table.hidden));
    toggle.textContent = table.hidden ? t("ui.models.chart.table") : t("ui.models.chart.hide_table");
  } });
  const figure = el("figure", { class: "chart-figure curve-figure" }, el("figcaption", { class: "chart-title" }, el("span", { text: t("ui.evaluate.curve.title") }), el("span", { class: "muted", text: t("ui.evaluate.curve.axis") })), root);
  return el("div", { class: "curves" }, figure, points.length === 1 ? el("p", { class: "muted", text: t("ui.evaluate.curve.single") }) : null, toggle, table, el("p", { class: "muted", text: t("ui.evaluate.curve.note") }));
}
