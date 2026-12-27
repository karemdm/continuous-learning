/**
 * Small inline charts of a training, with no library: one line per measure over the epochs (the loss and the
 * validation macro-F1), drawn as SVG that follows the theme through the tokens. Each chart has a text summary for
 * screen readers and a table of the same numbers one click away, so no number lives only in a line. The x axis runs
 * to the planned number of epochs, so the line grows from the left while the training goes on.
 * @module components/run-chart
 */

import { el, svg } from "../shell/dom.js";
import { formatDecimal } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { DETECTION, SEGMENTATION } from "../shell/types.js";
import { tableToggle } from "./learning-curve.js";

/** The validation measure each kind of run writes per epoch, the first one a run has is the one it is judged by. */
const METRICS = [
  { key: "val_miou", title: "ui.models.chart.miou", best: "ui.models.run.best_miou" },
  { key: "val_ap50", title: "ui.models.chart.mask_ap", best: "ui.models.run.best_mask_ap" },
  { key: "val_map50", title: "ui.models.chart.box_map", best: "ui.models.run.best_box_map" },
  { key: "val_macro_f1", title: "ui.models.chart.macro", best: "ui.models.run.best_macro" },
];

const BOX = { width: 400, height: 150, left: 36, right: 10, top: 10, bottom: 24 };

/**
 * Work out where the points of a chart go.
 * @param {Array<{epoch: number, value: number}>} points - the measure at each epoch.
 * @param {number} epochs - how many epochs the x axis spans (at least the points).
 * @param {[number, number]} domain - the lowest and the highest value of the y axis.
 * @param {{width: number, height: number, left: number, right: number, top: number, bottom: number}} [box] - the
 *   size of the drawing and its margins.
 * @returns {{points: Array<{x: number, y: number, epoch: number, value: number}>, xTicks: Array<{x: number, epoch: number}>,
 *   yTicks: Array<{y: number, value: number}>}} the coordinates (y grows downwards, as in SVG).
 */
export function chartLayout(points, epochs, domain, box = BOX) {
  const span = Math.max(1, epochs - 1);
  const width = box.width - box.left - box.right;
  const height = box.height - box.top - box.bottom;
  const [low, high] = domain;
  const x = (epoch) => box.left + (width * (epoch - 1)) / span;
  const y = (value) => box.top + height - (height * (value - low)) / (high - low || 1);
  const every = Math.max(1, Math.ceil(epochs / 8));
  const xTicks = Array.from({ length: epochs }, (_, index) => index + 1).filter((epoch) => epoch === 1 || epoch === epochs || (epoch % every === 0 && epochs - epoch >= every / 2)).map((epoch) => ({ x: x(epoch), epoch }));
  const yTicks = [low, (low + high) / 2, high].map((value) => ({ y: y(value), value }));
  return { points: points.map((point) => ({ x: x(point.epoch), y: y(point.value), ...point })), xTicks, yTicks };
}

/**
 * Give the measure of a run before its first epoch: mAP50 for boxes, mIoU or mask AP50 for shapes (as its family makes
 * regions or objects), the macro-F1 for classes.
 * @param {string} type - the annotation type of the run.
 * @param {Object|null} family - the family of the run (`produces`).
 * @returns {{key: string, title: string, best: string}} an entry of `METRICS`.
 */
function firstMetric(type, family) {
  if (type === DETECTION) {
    return METRICS[2];
  }
  if (type === SEGMENTATION) {
    return (family?.produces ?? []).includes("region_probs") ? METRICS[0] : METRICS[1];
  }
  return METRICS[3];
}

/**
 * Find the measure a run is judged by: mIoU for regions (U-Net), mask AP50 for objects, mAP50 for boxes, the
 * macro-F1 for the classification runs. RF-DETR writes `val_map50` for boxes and for masks alike, so a segmentation
 * run names it mask AP50. A run with no epoch yet is named by its type (and, for shapes, by what its family makes).
 * @param {Array<Object>} history - the epochs of the run.
 * @param {string} [type] - the annotation type of the run.
 * @param {Object|null} [family] - the family of the run (`produces`), for a segmentation run with no epoch yet.
 * @returns {{key: string, title: string, best: string}} the field of the epoch, and the text keys of the name of
 *   the measure and of "best" for it.
 */
export function metricOf(history, type = "", family = null) {
  const rows = history ?? [];
  const found = METRICS.find((metric) => rows.some((row) => row[metric.key] !== undefined)) ?? firstMetric(type, family);
  return type === SEGMENTATION && found.key === "val_map50" ? { key: found.key, title: METRICS[1].title, best: METRICS[1].best } : found;
}

/**
 * Round the top of the loss axis up to a tidy number.
 * @param {number[]} values - the losses.
 * @returns {number} a value at least as high as the biggest one.
 */
export function niceMax(values) {
  const top = Math.max(0.1, ...values);
  const step = 10 ** Math.floor(Math.log10(top));
  return Math.ceil(top / step) * step;
}

/**
 * Draw one chart.
 * @param {Object} options - what to draw.
 * @param {string} options.title - the (translated) name of the measure.
 * @param {Array<{epoch: number, value: number}>} options.points - the values so far.
 * @param {number} options.epochs - the planned number of epochs.
 * @param {[number, number]} options.domain - the y range.
 * @param {string} options.tone - the CSS class of the line (`chart-line-loss` or `chart-line-f1`).
 * @param {number|null} [options.best] - the epoch to mark as the best one.
 * @returns {HTMLElement} a figure with the chart and its text alternative.
 */
function drawChart({ title, points, epochs, domain, tone, best = null }) {
  const layout = chartLayout(points, epochs, domain);
  const last = points[points.length - 1];
  const summary = last ? t("ui.models.chart.summary", { title, epoch: last.epoch, value: formatDecimal(last.value) }) : t("ui.models.chart.empty", { title });
  const root = svg("svg", { class: "chart", viewBox: `0 0 ${BOX.width} ${BOX.height}`, role: "img", "aria-label": summary, preserveAspectRatio: "xMidYMid meet" });
  for (const tick of layout.yTicks) {
    root.append(svg("line", { class: "chart-grid", x1: BOX.left, x2: BOX.width - BOX.right, y1: tick.y, y2: tick.y }));
    const label = svg("text", { class: "chart-tick", x: BOX.left - 5, y: tick.y + 4, "text-anchor": "end" });
    label.textContent = formatDecimal(tick.value, domain[1] > 1.5 ? 1 : 2);
    root.append(label);
  }
  for (const tick of layout.xTicks) {
    const label = svg("text", { class: "chart-tick", x: tick.x, y: BOX.height - 6, "text-anchor": "middle" });
    label.textContent = String(tick.epoch);
    root.append(label);
  }
  if (layout.points.length > 1) {
    root.append(svg("polyline", { class: `chart-line ${tone}`, points: layout.points.map((point) => `${point.x.toFixed(1)},${point.y.toFixed(1)}`).join(" ") }));
  }
  for (const point of layout.points) {
    root.append(svg("circle", { class: `chart-dot ${tone}`, cx: point.x.toFixed(1), cy: point.y.toFixed(1), r: point.epoch === best ? 5 : 3 }));
  }
  const caption = el("figcaption", { class: "chart-title" }, el("span", { text: title }), last ? el("span", { class: "chart-last", text: formatDecimal(last.value) }) : null);
  return el("figure", { class: "chart-figure" }, caption, root);
}

/**
 * Draw the two charts of a training (the loss and the measure the run is judged by) and the table of the same numbers.
 * @param {Object} run - a run of `GET .../runs` (`history`, `params`, `epochs`).
 * @param {number|null} best - the epoch with the best value of the measure of the run (`metricOf`).
 * @param {{open: boolean}} view - whether the table is shown; kept by the caller, so a redraw while the training
 *   goes on does not close it.
 * @returns {HTMLElement} the charts, a toggle and the (initially hidden) table.
 */
export function drawCurves(run, best, view = { open: false }) {
  const history = run.history ?? [];
  const epochs = Math.max(Number(run.epochs ?? run.params?.epochs ?? 1), history.length, 2);
  const loss = history.map((row) => ({ epoch: row.epoch, value: row.loss }));
  const metric = metricOf(history, run.type);
  const f1 = history.map((row) => ({ epoch: row.epoch, value: row[metric.key] }));
  const accuracy = history.some((row) => row.val_accuracy !== undefined);
  const charts = el("div", { class: "chart-row" }, drawChart({ title: t("ui.models.chart.loss"), points: loss, epochs, domain: [0, niceMax(loss.map((point) => point.value))], tone: "chart-line-loss" }), drawChart({ title: t(metric.title), points: f1, epochs, domain: [0, 1], tone: "chart-line-f1", best }));
  const table = el("div", { class: "table-frame chart-table" }, el("table", { class: "table" }, el("thead", {}, el("tr", {}, el("th", { class: "num", text: t("ui.models.chart.epoch") }), el("th", { class: "num", text: t("ui.models.chart.loss") }), el("th", { class: "num", text: t(metric.title) }), accuracy ? el("th", { class: "num", text: t("ui.models.chart.accuracy") }) : null)), el("tbody", {}, ...history.map((row) => el("tr", {}, el("td", { class: "num", text: String(row.epoch) }), el("td", { class: "num", text: formatDecimal(row.loss) }), el("td", { class: "num", text: formatDecimal(row[metric.key]) }), accuracy ? el("td", { class: "num", text: row.val_accuracy === undefined ? "–" : formatDecimal(row.val_accuracy) }) : null)))));
  return el("div", { class: "curves" }, charts, history.length > 0 ? tableToggle(table, `${t("ui.models.chart.loss")}, ${t(metric.title)}`, view) : null, table);
}
