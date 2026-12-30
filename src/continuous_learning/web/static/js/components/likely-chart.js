/**
 * The chart of the Likely level card of Evaluate: x is the share of the images kept to measure answered as Likely, y
 * the share of those that are right, with its 95% interval as a band. One series, so no legend: the markers are named
 * on the chart ("Now", the target) and in the table. A dashed line marks the share asked for. Inline SVG, no library,
 * drawn at the width of its container like the learning curve, with a table of the same numbers behind "View as a
 * table". Every point has a hit area larger than its mark and a tooltip with its count.
 * @module components/likely-chart
 */

import { el, svg } from "../shell/dom.js";
import { formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { tableToggle } from "./learning-curve.js";
import { coverText, rightText, targetPercent } from "./likely-choice.js";

const BOX = { width: 560, height: 240, left: 44, right: 16, top: 18, bottom: 30 };

/**
 * Give the lowest share the y axis shows: a tenth under the lowest interval, so the band is never cut, and never under 0.
 * @param {Array<Object>} rows - the rows of the curve with an accuracy.
 * @param {number|null} target - the share asked for, or null.
 * @returns {number} the bottom of the axis, a multiple of 0.1.
 */
export function axisFloor(rows, target) {
  const lows = rows.map((row) => row.accuracy.low);
  const lowest = Math.min(...lows, target ?? 1, 1);
  return Math.max(0, Math.floor(lowest * 10 - 1e-9) / 10);
}

/**
 * Work out where the points, the band and the marks go.
 * @param {Array<Object>} curve - the rows of the curve (`coverage`, `accuracy`, `enough`).
 * @param {{width: number, height: number, left: number, right: number, top: number, bottom: number}} box - the size.
 * @param {number|null} [target] - the share asked for.
 * @returns {{points: Array<Object>, line: string, band: string, floor: number, x: Function, y: Function, yTicks: Array<Object>, xTicks: Array<Object>}}
 *   the points from the fewest images Likely to the most, the `points` attributes of the line and of the band.
 */
export function likelyLayout(curve, box, target = null) {
  const rows = curve.filter((row) => row.enough && row.accuracy).sort((a, b) => a.coverage - b.coverage);
  const floor = axisFloor(rows, target);
  const width = box.width - box.left - box.right;
  const height = box.height - box.top - box.bottom;
  const x = (share) => box.left + width * share;
  const y = (share) => box.top + height * (1 - (Math.min(1, Math.max(floor, share)) - floor) / (1 - floor || 1));
  const points = rows.map((row) => ({ row, px: x(row.coverage), py: y(row.accuracy.value), pLow: y(row.accuracy.low), pHigh: y(row.accuracy.high) }));
  const pair = (px, py) => `${px.toFixed(1)},${py.toFixed(1)}`;
  const upper = points.map((point) => pair(point.px, point.pHigh));
  const lower = [...points].reverse().map((point) => pair(point.px, point.pLow));
  return {
    points,
    line: points.map((point) => pair(point.px, point.py)).join(" "),
    band: points.length > 1 ? [...upper, ...lower].join(" ") : "",
    floor,
    x,
    y,
    yTicks: [floor, (floor + 1) / 2, 1].map((value) => ({ y: y(value), value })),
    xTicks: [0, 0.25, 0.5, 0.75, 1].map((value) => ({ x: x(value), value })),
  };
}

/**
 * Make a text of the chart.
 * @param {string} content - the text.
 * @param {Object} attributes - its place and anchor.
 * @returns {SVGElement} the text.
 */
function chartText(content, attributes) {
  const node = svg("text", { class: "chart-tick", ...attributes });
  node.textContent = content;
  return node;
}

/**
 * Anchor the name of a marker so it stays inside the drawing near either edge.
 * @param {number} x - the place of the marker.
 * @param {{width: number, left: number, right: number}} box - the size.
 * @returns {string} `start`, `middle` or `end`.
 */
export function edgeAnchor(x, box) {
  if (x > box.width - box.right - 40) {
    return "end";
  }
  return x < box.left + 40 ? "start" : "middle";
}

/**
 * Place the name of a marker under it, inside the drawing.
 * @param {number} y - the place of the marker.
 * @param {{height: number, bottom: number}} box - the size.
 * @returns {number} the baseline of the name.
 */
export function belowMark(y, box) {
  return Math.min(box.height - box.bottom - 4, y + 20);
}

/** How close two names of markers may come, in pixels, before the name of the target level moves a line away. */
const NAME_ROOM = { x: 96, y: 14 };

/**
 * Place the name of the target level: above its mark, or under it when the mark sits on the top line (a name never
 * crosses a line of the grid), and one line away from the name "Now" when both would draw over each other.
 * @param {{x: number, y: number}} goal - the place of the mark of the target level.
 * @param {{x: number, y: number}|null} now - the place of the name "Now", or null when it is not drawn.
 * @param {{top: number, height: number, bottom: number}} box - the size.
 * @returns {number} the baseline of the name.
 */
export function levelNameY(goal, now, box) {
  const above = goal.y - 12 >= box.top + 14;
  const y = above ? goal.y - 12 : belowMark(goal.y, box);
  if (!now || Math.abs(now.x - goal.x) >= NAME_ROOM.x || Math.abs(now.y - y) >= NAME_ROOM.y) {
    return y;
  }
  const over = now.y - NAME_ROOM.y;  // stacked over "Now", or under it when there is no room above
  return over >= box.top + 14 ? over : now.y + NAME_ROOM.y;
}

/**
 * Draw the axes, the grid and the band and line of the curve.
 * @param {Object} layout - `likelyLayout`.
 * @param {Object} box - the size.
 * @returns {Array<SVGElement>} the parts.
 */
function drawFrame(layout, box) {
  const parts = [];
  for (const tick of layout.yTicks) {
    parts.push(svg("line", { class: "chart-grid", x1: box.left, x2: box.width - box.right, y1: tick.y, y2: tick.y }));
    parts.push(chartText(formatPercent(tick.value), { x: box.left - 5, y: tick.y + 4, "text-anchor": "end" }));
  }
  for (const tick of layout.xTicks) {
    const anchor = tick.value === 0 ? "start" : tick.value === 1 ? "end" : "middle";
    parts.push(chartText(formatPercent(tick.value), { x: tick.x, y: box.height - 10, "text-anchor": anchor }));
  }
  const series = svg("g", { class: "curve-tone-0" });
  if (layout.band) {
    series.append(svg("polygon", { class: "chart-band", points: layout.band }));
  }
  series.append(svg("polyline", { class: "chart-line chart-line-curve", points: layout.line }));
  parts.push(series);
  return parts;
}

/**
 * Draw the points with their hit area and tooltip, the line of the target and the markers of now and of the target.
 * @param {Object} layout - `likelyLayout`.
 * @param {Object} box - the size.
 * @param {Object} found - the coverage answer (`n`, `current`, `target`).
 * @returns {Array<SVGElement>} the parts.
 */
function drawMarks(layout, box, found) {
  const parts = [];
  const target = found.target ?? null;
  if (target) {
    const ty = layout.y(target.target);
    parts.push(svg("line", { class: "likely-target-line", x1: box.left, x2: box.width - box.right, y1: ty, y2: ty }));
    parts.push(chartText(t("ui.likely.chart.wanted", { target: targetPercent(target.target) }), { x: box.left + 6, y: ty - 5, "text-anchor": "start" }));
  }
  for (const point of layout.points) {
    const hit = svg("circle", { class: "likely-hit", cx: point.px, cy: point.py, r: 10 });
    const tip = svg("title");
    tip.textContent = `${coverText(point.row, found.n)} · ${rightText(point.row.accuracy)}`;
    hit.append(tip);
    parts.push(hit);  // no dot on each level: the line carries them, the hit area gives each its tooltip
  }
  const now = found.current?.enough && found.current.accuracy ? found.current : null;
  const level = target?.reachable ? target.level : null;
  const nx = now ? layout.x(now.coverage) : 0;
  const ny = now ? layout.y(now.accuracy.value) : 0;
  const gx = level ? layout.x(level.coverage) : 0;
  const gy = level ? layout.y(level.accuracy.value) : 0;
  const same = Boolean(now && level) && Math.hypot(nx - gx, ny - gy) < 14;  // marks on one spot: one name, "Now = target level"
  if (level) {
    parts.push(svg("circle", { class: "likely-goal", cx: gx, cy: gy, r: 7 }));
  }
  const nowName = now ? { x: nx, y: belowMark(ny, box) } : null;
  if (now) {
    parts.push(svg("polygon", { class: "likely-now", points: `${nx},${ny - 7} ${nx + 7},${ny} ${nx},${ny + 7} ${nx - 7},${ny}` }));
    parts.push(chartText(t(same ? "ui.likely.chart.now_level" : "ui.likely.chart.now"), { x: nx, y: nowName.y, "text-anchor": edgeAnchor(nx, box) }));
  }
  if (level && !same) {
    parts.push(chartText(t("ui.likely.chart.level"), { x: gx, y: levelNameY({ x: gx, y: gy }, nowName, box), "text-anchor": edgeAnchor(gx, box) }));
  }
  return parts;
}

/**
 * Give the rows of the table: the levels of the curve and, when it is not one of them, the level now, in its place.
 * @param {Array<Object>} curve - the rows of the curve, from the fewest images Likely to the most.
 * @param {Object|null} now - the row of the level now, or null when no answer is Likely.
 * @returns {Array<Object>} the rows, from the fewest images Likely to the most.
 */
export function tableRows(curve, now) {
  if (!now || curve.some((row) => row.level === now.level)) {
    return [...curve];
  }
  return [...curve, now].sort((a, b) => a.coverage - b.coverage);
}

/**
 * Draw the table of the curve, the accessible view of the same numbers.
 * @param {Object} found - the coverage answer.
 * @returns {HTMLElement} the table in its frame.
 */
function likelyTable(found) {
  const chosen = found.target?.reachable ? found.target.level.level : null;
  const now = found.current?.n > 0 ? found.current : null;
  const rows = tableRows(found.curve, now);
  const lines = rows.map((row) => {
    const marks = [row === now || row.level === now?.level ? t("ui.likely.chart.now") : "", row.level === chosen ? t("ui.likely.chart.level") : ""].filter(Boolean).join(", ");
    return el("tr", {}, el("td", { class: "num", text: coverText(row, found.n) }), el("td", { class: "num", text: row.enough && row.accuracy ? rightText(row.accuracy) : t("ui.likely.short_row") }), el("td", { text: marks }));
  });
  const head = ["ui.likely.table.cover", "ui.likely.table.right"].map((key) => el("th", { scope: "col", class: "num", text: t(key) }));
  return el("div", { class: "table-frame chart-table", hidden: true }, el("table", { class: "table" }, el("caption", { class: "sr-only", text: t("ui.likely.table.caption") }), el("thead", {}, el("tr", {}, ...head, el("th", { scope: "col", text: t("ui.likely.table.mark") }))), el("tbody", {}, ...lines)));
}

/**
 * Draw the chart for a width: the viewBox is that width in pixels, so the text keeps its size.
 * @param {Object} c - the chart: `root` (the svg), `found` (the coverage answer), `painted` (the last width).
 * @param {number} width - the width of the container in pixels.
 */
function paintChart(c, width) {
  const next = Math.round(width);
  if (next <= 0 || next === c.painted) {
    return;
  }
  c.painted = next;
  const box = { ...BOX, width: next };
  const layout = likelyLayout(c.found.curve, box, c.found.target?.target ?? null);
  c.root.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
  c.root.replaceChildren(...drawFrame(layout, box), ...drawMarks(layout, box, c.found));
}

/**
 * Draw the chart of the curve with its table toggle.
 * @param {Object} found - `GET .../coverage` with status `measured`.
 * @returns {HTMLElement} the figure, the toggle and the table.
 */
export function drawLikelyChart(found) {
  const root = svg("svg", { class: "chart curve-svg likely-svg", role: "img", "aria-label": t("ui.likely.chart.summary", { count: found.curve.length }) });
  const chart = el("div", { class: "curve-chart" }, root);
  const c = { root, found, painted: 0 };
  paintChart(c, BOX.width);
  if (typeof ResizeObserver === "function") {
    new ResizeObserver((entries) => paintChart(c, entries[0].contentRect.width)).observe(chart);
  }
  const table = likelyTable(found);
  const toggle = tableToggle(table, t("ui.likely.chart.title"));
  const caption = el("figcaption", { class: "chart-title" }, el("span", { text: t("ui.likely.chart.title") }), el("span", { class: "muted", text: t("ui.likely.chart.axis") }));
  return el("div", { class: "curves" }, el("figure", { class: "chart-figure curve-figure" }, caption, chart), toggle, table);
}
