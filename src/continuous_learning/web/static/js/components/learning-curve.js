/**
 * The learning curve: the macro-F1 (the image AUROC for the anomaly type) of each version on the reference images (with its 95% interval as a band) against
 * the examples per class it learned from, so a person sees whether more examples still help. There is one line per
 * model family (its colour and marker come from the chart tokens, never from the class palette) and a legend names
 * them; versions that learned from the same number of examples sit side by side. The drawing takes the width of its
 * container. Inline SVG, no library, with a table of the same numbers. A line joins only the versions of a family that
 * were measured on the same reference images (the same `basis`, see `curvePoints`); a version measured on others
 * stands alone and a sentence under the chart names it. Joined versions share their reference images, so the points
 * are correlated: the note under the chart says that overlapping bands do not tell two versions apart (Compare does).
 * When every version learned from the same number of examples there is no curve to draw: the versions are ranked
 * best first instead, each named, with its family, its value and its interval on one scale from 0 to 1.
 * @module components/learning-curve
 */

import { el, svg } from "../shell/dom.js";
import { formatDecimal, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { measureStatus, rangeText } from "../shell/measure.js";
import { hiddenHead } from "./table-head.js";

const BOX = { width: 560, height: 240, left: 40, right: 16, top: 16, bottom: 28 };
/** The distance in pixels between two points that learned from the same number of examples. */
const SIDE = 12;
/**
 * The families take the colours `curve-tone-0` to `curve-tone-7` (the chart series of tokens.css) in order, and each
 * one its own marker shape too, so a ninth family that takes the first colour again still has another marker.
 */
const TONES = 8;
const SHAPES = ["circle", "square", "diamond", "triangle"];
/** The texts of the curve of a type of boxes (mAP50 against boxes per class). */
export const BOX_CURVE = { title: "ui.evaluate.curve.box_title", axis: "ui.evaluate.curve.box_axis", x: "ui.evaluate.curve.box_x", metric: "ui.evaluate.box.map", stale: "ui.evaluate.curve.stale" };
/** The texts of the curve of classification (macro-F1 against images per class). */
const IMAGE_CURVE = { title: "ui.evaluate.curve.title", axis: "ui.evaluate.curve.axis", x: "ui.evaluate.curve.x", metric: "ui.evaluate.macro", stale: "ui.evaluate.curve.stale_learn" };
/** The texts of the curve of a multi-label classification (micro-F1 against images per class). */
export const MULTI_CURVE = { title: "ui.evaluate.multi.curve_title", axis: "ui.evaluate.curve.axis", x: "ui.evaluate.curve.x", metric: "ui.evaluate.multi.micro", stale: "ui.evaluate.curve.stale_learn" };
/** The texts of the curve of the anomaly type (the image AUROC against the Normal images learned, a whole count). */
export const ANOMALY_CURVE = { title: "ui.evaluate.curve.anomaly_title", axis: "ui.evaluate.curve.anomaly_axis", x: "ui.evaluate.curve.anomaly_x", metric: "ui.models.compare.auroc", stale: "ui.evaluate.curve.stale_learn", whole: true };
/** The texts of the curve of regions (mIoU against objects per class). */
const REGION_CURVE = { title: "ui.evaluate.curve.region_title", axis: "ui.evaluate.curve.object_axis", x: "ui.evaluate.curve.object_x", metric: "ui.evaluate.region.miou", stale: "ui.evaluate.curve.stale" };
/** The texts of the curve of masks (mask mAP50 against objects per class). */
const MASK_CURVE = { title: "ui.evaluate.curve.mask_title", axis: "ui.evaluate.curve.object_axis", x: "ui.evaluate.curve.object_x", metric: "ui.evaluate.mask.map", stale: "ui.evaluate.curve.stale" };
/** The least distance, in pixels, between two version names on the chart so that they do not overlap. */
const NAME_GAP = { x: 26, y: 12 };
/** About how many whole numbers of examples the x axis labels. */
const X_TICKS = 6;
/** How many chart tables were drawn, for their ids. */
let tables = 0;

/**
 * Choose the versions of a type of polygons and masks that share one curve: regions are measured by mIoU and masks
 * by mask mAP50, two numbers that cannot sit on one axis, so the curve follows the output of the current version
 * (else of the newest measured one).
 * @param {Array<Object>} cards - the version cards.
 * @param {number|null} current - the number of the current version.
 * @returns {{cards: Array<Object>, texts: Object}} the measured cards of that output and the texts of its curve.
 */
export function shapeCurve(cards, current) {
  const measured = cards.filter((card) => measureStatus(card.measure) === "measured");
  const newest = measured.reduce((found, card) => (found === null || card.number > found.number ? card : found), null);
  const lead = measured.find((card) => card.number === current) ?? newest;
  const regions = lead === null || lead.measure.primary === "miou";
  return { cards: measured.filter((card) => (card.measure.primary === "miou") === regions), texts: regions ? REGION_CURVE : MASK_CURVE };
}

/**
 * Group the points by model family: one series per family, in the order of the versions that started each one.
 * @param {Array<{number: number, family?: string, familyName?: string}>} points - the measured versions.
 * @returns {Array<{family: string, name: string, points: Array<Object>, index: number, tone: number, shape: string}>}
 *   the series, with the colour (`tone`) and the marker (`shape`) of the family.
 */
export function curveSeries(points) {
  const groups = new Map();
  for (const point of [...points].sort((a, b) => a.number - b.number)) {
    const family = point.family ?? "";
    if (!groups.has(family)) {
      groups.set(family, { family, name: point.familyName || family, points: [] });
    }
    groups.get(family).points.push(point);
  }
  return [...groups.values()].map((series, index) => ({ ...series, index, tone: index % TONES, shape: SHAPES[(index + Math.floor(index / TONES)) % SHAPES.length] }));
}

/**
 * Give a round step for the ticks of an axis: the smallest of 1, 2 or 5 times a power of ten that is at least the
 * step asked for, and never below one example.
 * @param {number} wanted - the step that would give the number of ticks wanted.
 * @returns {number} the step, a whole number.
 */
export function roundStep(wanted) {
  if (!(wanted > 1)) {
    return 1;
  }
  const power = 10 ** Math.floor(Math.log10(wanted));
  return [1, 2, 5, 10].map((factor) => factor * power).find((step) => step >= wanted - 1e-9);
}

/**
 * Cut the points of a family into runs of neighbours measured on the same reference images.
 * @param {Array<{basis?: string}>} points - the points of one family, from left to right.
 * @returns {Array<Array<Object>>} the runs, in order; a point without a `basis` joins its neighbours.
 */
function runsOf(points) {
  const runs = [];
  for (const point of points) {
    const last = runs.at(-1);
    if (last && (last.at(-1).basis ?? "") === (point.basis ?? "")) {
      last.push(point);
    } else {
      runs.push([point]);
    }
  }
  return runs;
}

/**
 * Give the line and the band of a run of placed points.
 * @param {Array<{number: number, px: number, py: number, pLow: number, pHigh: number}>} run - the points, left to right.
 * @returns {{numbers: number[], line: string, band: string}} the versions, the polyline and the polygon ("" for one point).
 */
function segmentOf(run) {
  const upper = run.map((point) => `${point.px.toFixed(1)},${point.pHigh.toFixed(1)}`);
  const lower = [...run].reverse().map((point) => `${point.px.toFixed(1)},${point.pLow.toFixed(1)}`);
  return { numbers: run.map((point) => point.number), line: run.map((point) => `${point.px.toFixed(1)},${point.py.toFixed(1)}`).join(" "), band: run.length > 1 ? [...upper, ...lower].join(" ") : "" };
}

/**
 * Name the versions the curve leaves unjoined, and why.
 * @param {Array<{number: number, family?: string, basis?: string, stale?: boolean, x: number}>} points - the measured versions.
 * @returns {{stale: number[], apart: number[]}} the versions measured before the images kept to measure changed, and
 *   the others that stand alone among the versions of their family measured on the images of now because they were
 *   measured on other images (a version is never apart only from a stale one).
 */
export function unjoined(points) {
  const stale = points.filter((point) => point.stale).map((point) => point.number);
  const apart = [];
  for (const item of curveSeries(points)) {
    const own = item.points.filter((point) => !point.stale).sort((a, b) => a.x - b.x || a.number - b.number);
    const runs = runsOf(own);
    if (runs.length > 1) {
      apart.push(...runs.filter((run) => run.length === 1).map((run) => run[0].number));
    }
  }
  return { stale: stale.sort((a, b) => a - b), apart: apart.sort((a, b) => a - b) };
}

/**
 * Work out where the points, the bands and the ticks of the curve go.
 * @param {Array<{number: number, family?: string, x: number, value: number, low: number, high: number}>} points - the
 *   versions, by examples per class.
 * @param {{width: number, height: number, left: number, right: number, top: number, bottom: number}} [box] - the size
 *   of the drawing and its margins.
 * @returns {{points: Array<Object>, series: Array<Object>, xTicks: Array<{x: number, value: number}>, yTicks: Array<{y: number, value: number}>}}
 *   the coordinates (y grows downwards), `points` in the order given; each series has its `segments`, from left to
 *   right: the runs of neighbouring points measured on the same reference images (`basis`), each with its `numbers`,
 *   its `line` (the `points` attribute of its polyline) and its `band` (of the polygon of its intervals, "" for a
 *   point alone).
 */
export function curveLayout(points, box = BOX) {
  const series = curveSeries(points);
  const order = new Map(series.map((item) => [item.family, item.index]));
  const xs = points.map((point) => point.x);
  // whole examples per class on the axis, with half a step of room on each side so no point sits on the edge. With
  // one number of examples only (one version, or versions that learned from as many) the axis runs from 0 to twice
  // that number, so the point sits in the middle at its true place and the ticks are round (0, 50, 100... for 120),
  // not one example either side of it
  const single = new Set(xs).size === 1;
  const low = single ? 0 : Math.max(0, Math.floor(Math.min(...xs, Infinity) - 0.5));
  const high = single ? Math.max(2, 2 * xs[0]) : Math.max(low + 2, Math.ceil(Math.max(...xs, -Infinity) + 0.5));
  const span = high - low;
  const width = box.width - box.left - box.right;
  const height = box.height - box.top - box.bottom;
  const x = (value) => box.left + (width * (value - low)) / span;
  const y = (value) => box.top + height - height * Math.min(1, Math.max(0, value));
  // the points with the same examples per class take one slot each, in the order of the families
  const same = new Map();
  for (const point of points) {
    same.set(point.x, [...(same.get(point.x) ?? []), point]);
  }
  const offset = new Map();
  for (const group of same.values()) {
    group.sort((a, b) => (order.get(a.family ?? "") ?? 0) - (order.get(b.family ?? "") ?? 0) || a.number - b.number);
    group.forEach((point, rank) => offset.set(point, (rank - (group.length - 1) / 2) * SIDE));
  }
  const placed = points.map((point) => ({ ...point, px: x(point.x) + (offset.get(point) ?? 0), py: y(point.value), pLow: y(point.low), pHigh: y(point.high) }));
  const lines = series.map((item) => {
    const own = placed.filter((point) => (point.family ?? "") === item.family).sort((a, b) => a.px - b.px);
    return { ...item, points: own, segments: runsOf(own).map(segmentOf) };
  });
  // whole, round numbers of examples (1, 2 or 5 times a power of ten), about six of them along the axis
  const step = roundStep(span / X_TICKS);
  const xTicks = [];
  for (let value = Math.ceil(low / step) * step; value <= high; value += step) {
    xTicks.push({ x: x(value), value });
  }
  return {
    points: placed,
    series: lines,
    xTicks,
    yTicks: [0, 0.5, 1].map((value) => ({ y: y(value), value })),
  };
}

/**
 * Make the marker of a point or of a legend entry, coloured by its family through the classes of the chart.
 * @param {string} shape - `circle`, `square`, `diamond` or `triangle`.
 * @param {number} x - the centre.
 * @param {number} y - the centre.
 * @param {number} radius - the half size.
 * @returns {SVGElement} the marker.
 */
function marker(shape, x, y, radius) {
  const attributes = { class: "chart-dot chart-line-curve" };
  if (shape === "square") {
    return svg("rect", { ...attributes, x: x - radius, y: y - radius, width: radius * 2, height: radius * 2 });
  }
  if (shape === "diamond") {
    return svg("polygon", { ...attributes, points: `${x},${y - radius} ${x + radius},${y} ${x},${y + radius} ${x - radius},${y}` });
  }
  if (shape === "triangle") {
    return svg("polygon", { ...attributes, points: `${x},${y - radius} ${x + radius},${y + radius} ${x - radius},${y + radius}` });
  }
  return svg("circle", { ...attributes, cx: x, cy: y, r: radius });
}

/**
 * Draw the curve for a width: the viewBox is that width in pixels, so the text keeps its size.
 * @param {{root: SVGElement, points: Array<Object>, painted: number}} curve - the figure, its points and the
 *   width drawn last.
 * @param {number} width - the width of the container in pixels.
 */
function paintCurve(curve, width) {
  const next = Math.round(width);
  if (next <= 0 || next === curve.painted) {
    return;
  }
  curve.painted = next;
  const box = { ...BOX, width: next };
  const layout = curveLayout(curve.points, box);
  curve.root.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
  const parts = [];
  for (const tick of layout.yTicks) {
    parts.push(svg("line", { class: "chart-grid", x1: box.left, x2: box.width - box.right, y1: tick.y, y2: tick.y }));
    const label = svg("text", { class: "chart-tick", x: box.left - 5, y: tick.y + 4, "text-anchor": "end" });
    label.textContent = formatDecimal(tick.value, 1);
    parts.push(label);
  }
  // a number of examples whose label would touch the one before it is left off the axis (the table has every one)
  let previous = -Infinity;
  for (const tick of layout.xTicks) {
    if (tick.x - previous < 40) {
      continue;
    }
    previous = tick.x;
    const label = svg("text", { class: "chart-tick", x: tick.x, y: box.height - 8, "text-anchor": "middle" });
    label.textContent = formatDecimal(tick.value, tick.value % 1 === 0 ? 0 : 1);
    parts.push(label);
  }
  const named = [];  // where the version names are written: a name that would sit on another is left off (the table has every one)
  for (const line of layout.series) {
    const group = svg("g", { class: `curve-tone-${line.tone}` });
    for (const segment of line.segments) {
      if (segment.band) {
        group.append(svg("polygon", { class: "chart-band", points: segment.band }), svg("polyline", { class: "chart-line chart-line-curve", points: segment.line }));
      }
    }
    for (const point of line.points) {
      group.append(marker(line.shape, point.px, point.py, point.current ? 6 : 4));
      const at = { x: point.px, y: Math.max(10, point.py - 9) };
      if (named.some((other) => Math.abs(other.x - at.x) < NAME_GAP.x && Math.abs(other.y - at.y) < NAME_GAP.y)) {
        continue;
      }
      named.push(at);
      const name = svg("text", { class: "chart-tick", ...at, "text-anchor": "middle" });
      name.textContent = `m${point.number}`;
      group.append(name);
    }
    parts.push(group);
  }
  curve.root.replaceChildren(...parts);
}

/**
 * Tell whether every version learned from the same whole number of examples, so a curve would have one x only.
 * @param {Array<{x: number}>} points - the measured versions.
 * @returns {boolean} true for two versions or more at one number of examples.
 */
export function sameExamples(points) {
  return points.length > 1 && new Set(points.map((point) => Math.round(point.x))).size === 1;
}

/**
 * Draw one version of the ranking: its marker, name and family, its interval and value on a scale from 0 to 1.
 * @param {Object} point - a measured version.
 * @param {Object} line - its series (`tone`, `shape`, `name`).
 * @returns {HTMLElement} the row.
 */
function rankRow(point, line) {
  const key = svg("svg", { class: "curve-key", viewBox: "0 0 14 14", "aria-hidden": "true" });
  key.append(marker(line.shape, 7, 7, point.current ? 6 : 5));
  const at = (value) => `${(100 * Math.min(1, Math.max(0, value))).toFixed(1)}%`;
  const track = el(
    "span",
    { class: "curve-rank-track", "aria-hidden": "true", style: `--low: ${at(point.low ?? point.value)}; --high: ${at(point.high ?? point.value)}; --at: ${at(point.value)}` },
    el("span", { class: "curve-rank-band" }),
    el("span", { class: "curve-rank-dot" }),
  );
  return el(
    "li",
    { class: `curve-rank-row curve-tone-${line.tone}` },
    key,
    el("span", { class: "curve-rank-name", text: `m${point.number}` }),
    el("span", { class: "curve-rank-family muted", text: line.name }),
    track,
    el("span", { class: "num curve-rank-value", text: rangeText(point) }),
    point.current ? el("span", { class: "badge", text: t("ui.models.versions.current") }) : null,
  );
}

/**
 * Rank the versions that learned from the same number of examples, best first: a curve would stack them on one x.
 * @param {Array<Object>} points - the measured versions.
 * @param {string} title - the name of the chart, for the list.
 * @returns {HTMLElement} the list.
 */
function drawRanking(points, title) {
  const series = curveSeries(points);
  const lineOf = new Map(series.map((line) => [line.family, line]));
  const ranked = [...points].sort((a, b) => b.value - a.value || a.number - b.number);
  return el("ol", { class: "curve-rank", "aria-label": title }, ...ranked.map((point) => rankRow(point, lineOf.get(point.family ?? ""))));
}

/**
 * Say on the button of a chart table whether the table is shown; its name ends with the chart, so two buttons of a
 * page differ.
 * @param {HTMLElement} toggle - the button.
 * @param {boolean} open - whether the table is shown.
 * @param {string} title - the name of the chart.
 */
function nameToggle(toggle, open, title) {
  const text = open ? t("ui.models.chart.hide_table") : t("ui.models.chart.table");
  toggle.textContent = text;
  toggle.setAttribute("aria-expanded", String(open));
  toggle.setAttribute("aria-label", `${text}: ${title}`);
}

/**
 * Show or hide the table of a chart and say so on its button.
 * @param {{open: boolean}} view - whether the table is shown.
 * @param {HTMLElement} table - the table frame.
 * @param {HTMLElement} toggle - the button.
 * @param {string} title - the name of the chart.
 */
function flipTable(view, table, toggle, title) {
  view.open = !view.open;
  table.hidden = !view.open;
  nameToggle(toggle, view.open, title);
}

/**
 * Make the button that shows and hides the table of the numbers of a chart (the learning curve, the Likely chart and
 * the charts of a training).
 * @param {HTMLElement} table - the table frame; it gets an id for `aria-controls` when it has none.
 * @param {string} title - the name of the chart, at the end of the name of the button.
 * @param {{open: boolean}} [view] - whether the table is shown; kept by a caller that redraws, so the table stays open.
 * @returns {HTMLButtonElement} the button.
 */
export function tableToggle(table, title, view = { open: false }) {
  tables += 1;
  table.id ||= `chart-table-${tables}`;
  table.hidden = !view.open;
  const toggle = el("button", { type: "button", class: "btn btn-secondary btn-sm chart-table-toggle", "aria-controls": table.id });
  nameToggle(toggle, view.open, title);
  toggle.addEventListener("click", () => flipTable(view, table, toggle, title));
  return toggle;
}

/**
 * Draw the learning curve with its legend, its table and its note.
 * @param {Array<{number: number, family?: string, familyName?: string, x: number, value: number, low: number, high: number, current: boolean}>} points - the
 *   measured versions (`curvePoints`).
 * @param {{title: string, axis: string, x: string, metric: string, stale: string, whole?: boolean}} [texts] - the
 *   text keys of the title, the axis, the x column, the metric and the note of the versions measured before the images
 *   kept to measure changed (`BOX_CURVE` for a type of boxes); `whole` when x is a count, not an average per class.
 * @returns {HTMLElement} the figure, the table toggle and the note.
 */
export function drawLearningCurve(points, texts = IMAGE_CURVE) {
  if (sameExamples(points)) {
    return drawRanked(points, texts);
  }
  const series = curveSeries(points);
  const summary = t("ui.evaluate.curve.summary", { count: points.length });
  const root = svg("svg", { class: "chart curve-svg", role: "img", "aria-label": summary });
  const chart = el("div", { class: "curve-chart" }, root);
  const curve = { root, points, painted: 0 };
  paintCurve(curve, BOX.width);
  if (typeof ResizeObserver === "function") {
    new ResizeObserver((entries) => paintCurve(curve, entries[0].contentRect.width)).observe(chart);
  }
  const legend = el("ul", { class: "curve-legend", "aria-label": t("ui.evaluate.curve.legend") }, ...series.map((item) => {
    const key = svg("svg", { class: "curve-key", viewBox: "0 0 28 14", "aria-hidden": "true" });
    key.append(svg("line", { class: "chart-line chart-line-curve", x1: 0, x2: 28, y1: 7, y2: 7 }), marker(item.shape, 14, 7, 5));
    return el("li", { class: `curve-tone-${item.tone}` }, key, el("span", { text: item.name }));
  }));
  const table = curveTable(points, texts);
  const toggle = tableToggle(table, t(texts.title));
  const figure = el("figure", { class: "chart-figure curve-figure" }, el("figcaption", { class: "chart-title" }, el("span", { text: t(texts.title) }), el("span", { class: "muted", text: t(texts.axis) })), legend, chart);
  return el("div", { class: "curves" }, figure, points.length === 1 ? el("p", { class: "muted", text: t("ui.evaluate.curve.single") }) : null, ...unjoinedNotes(points, texts.stale), toggle, table, el("p", { class: "muted", text: t("ui.evaluate.curve.note") }));
}

/**
 * Draw the versions that all learned from the same number of examples: ranked best first, not as a curve.
 * @param {Array<Object>} points - the measured versions, two or more at one number of examples.
 * @param {Object} texts - the text keys of the chart (see `drawLearningCurve`).
 * @returns {HTMLElement} the ranking, the table toggle and the notes.
 */
function drawRanked(points, texts) {
  const table = curveTable(points, texts);
  const toggle = tableToggle(table, t(texts.title));
  const examples = formatNumber(Math.round(points[0].x));
  const caption = el("figcaption", { class: "chart-title" }, el("span", { text: t(texts.title) }), el("span", { class: "muted", text: t("ui.evaluate.curve.same_x", { x: t(texts.x), value: examples }) }));
  const figure = el("figure", { class: "chart-figure curve-figure" }, caption, drawRanking(points, t(texts.title)));
  return el("div", { class: "curves" }, figure, ...unjoinedNotes(points, texts.stale), toggle, table);
}

/**
 * Build the table of the same numbers as the chart: one row per version.
 * @param {Array<Object>} points - the measured versions.
 * @param {Object} texts - the text keys of the chart (see `drawLearningCurve`).
 * @returns {HTMLElement} the frame of the table.
 */
function curveTable(points, texts) {
  const rows = points.map((point) => el("tr", {}, el("td", {}, `m${point.number}`), el("td", { text: point.familyName || point.family || "" }), el("td", { class: "num", text: texts.whole ? formatNumber(Math.round(point.x)) : formatDecimal(point.x, 1) }), el("td", { class: "num", text: rangeText(point) }), el("td", { class: "num", text: measuredOnText(point) }), el("td", { text: point.current ? t("ui.models.versions.current") : "" })));
  return el("div", { class: "table-frame chart-table" }, el("table", { class: "table" }, el("thead", {}, el("tr", {}, el("th", { scope: "col", text: t("ui.models.versions.col_version") }), el("th", { scope: "col", text: t("ui.evaluate.curve.family") }), el("th", { scope: "col", class: "num", text: t(texts.x) }), el("th", { scope: "col", class: "num", text: t(texts.metric) }), el("th", { scope: "col", class: "num", text: t("ui.evaluate.curve.measured_on") }), hiddenHead())), el("tbody", {}, ...rows)));
}

/**
 * Say what a point was measured on, for the table.
 * @param {{n?: number, left?: number, stale?: boolean}} point - a measured version.
 * @returns {string} the reference images, the ones left out as near an example, and whether they changed since.
 */
function measuredOnText(point) {
  const parts = [formatNumber(point.n ?? 0)];
  if (point.left) {
    parts.push(t("ui.evaluate.curve.left_out", { count: point.left, shown: formatNumber(point.left) }));
  }
  if (point.stale) {
    parts.push(t("ui.evaluate.curve.older"));
  }
  return parts.join(" · ");
}

/**
 * Write the sentences that name the versions the curve does not join.
 * @param {Array<Object>} points - the measured versions.
 * @param {string} staleKey - the sentence of the versions measured before the images kept to measure changed: measure
 *   them again (boxes and shapes) or learn again (classification and anomaly, which measure only while learning).
 * @returns {HTMLElement[]} one note per reason, none when every version is joined.
 */
function unjoinedNotes(points, staleKey) {
  const { stale, apart } = unjoined(points);
  const names = (numbers) => numbers.map((number) => `m${number}`).join(", ");
  return [
    stale.length > 0 ? el("p", { class: "muted", role: "note", "data-curve-note": "stale", text: t(staleKey, { count: stale.length, versions: names(stale) }) }) : null,
    apart.length > 0 ? el("p", { class: "muted", role: "note", "data-curve-note": "apart", text: t("ui.evaluate.curve.apart", { count: apart.length, versions: names(apart) }) }) : null,
  ].filter(Boolean);
}
