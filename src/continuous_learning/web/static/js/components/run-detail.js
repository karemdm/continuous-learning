/**
 * The card of one training: its state, the epoch it is on, the time it still needs, the live charts of the loss and
 * of the validation macro-F1, and what it used (parameters and the split of the examples). A running training has
 * a Cancel button; a cancelled one keeps what it finished. The numbers are the ones of the run log, so the card can
 * be drawn again at every poll.
 * @module components/run-detail
 */

import { el } from "../shell/dom.js";
import { bestEpoch, localized, secondsLeft } from "../shell/families.js";
import { formatDate, formatDecimal, formatDuration } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { drawCurves } from "./run-chart.js";

const STATE_TEXT = { running: "ui.models.state.running", done: "ui.models.state.done", cancelled: "ui.models.state.cancelled", failed: "ui.models.state.failed" };
const STATE_TONE = { running: "badge-info", done: "badge-ok", cancelled: "badge-warn", failed: "badge-danger" };
const STATE_ICON = { running: "sparkle", done: "check", cancelled: "stop", failed: "warning" };

/**
 * Make the badge of a state (an icon and a word, never colour alone).
 * @param {string} state - `running`, `done`, `cancelled` or `failed`.
 * @returns {HTMLElement} the badge.
 */
export function stateBadge(state) {
  return el("span", { class: `badge ${STATE_TONE[state] ?? ""}` }, icon(STATE_ICON[state] ?? "check"), el("span", { text: t(STATE_TEXT[state] ?? "ui.models.state.done") }));
}

/**
 * Write a value of a parameter as text.
 * @param {*} value - the value.
 * @returns {string} "yes" or "no" for a boolean, else the value.
 */
function paramText(value) {
  if (typeof value === "boolean") {
    return value ? t("ui.models.param.yes") : t("ui.models.param.no");
  }
  return String(value);
}

/**
 * List the parameters a run used with the names of the form.
 * @param {Object} run - the run.
 * @param {Object|undefined} family - its family (for the names).
 * @returns {Array<[string, string]>} name and value of each parameter.
 */
export function paramRows(run, family) {
  const props = family?.params?.properties ?? {};
  return Object.entries(run.params ?? {}).map(([name, value]) => [localized(props[name]?.["x-label"]) || name, paramText(value)]);
}

/**
 * Make one tile of numbers.
 * @param {string} label - what it is.
 * @param {string} value - the number or words.
 * @param {string} [note] - a muted line under it.
 * @returns {HTMLElement} the tile.
 */
export function tile(label, value, note = "") {
  return el("div", { class: "metric" }, el("span", { class: "metric-label", text: label }), el("span", { class: "metric-value", text: value }), note ? el("span", { class: "metric-note muted", text: note }) : null);
}

/**
 * Draw the card of a run.
 * @param {Object} run - a run of `GET .../runs`.
 * @param {Object} options - how to draw it.
 * @param {Object|undefined} options.family - the family of the run (names of the parameters and of the family).
 * @param {number} options.now - the time now in milliseconds (the time left is counted from it).
 * @param {{open: boolean}} options.view - whether the table of the numbers is shown (kept across redraws).
 * @param {boolean} options.stopping - a cancel was asked and the run has not stopped yet.
 * @param {Function|null} options.onCancel - called when Cancel is pressed (null: no button).
 * @param {Function|null} [options.onOpenModel] - called with the version number when "Open the version" is pressed.
 * @param {Function} [options.hasModel] - tells whether a version still exists (a deleted one is named, not linked).
 * @returns {HTMLElement} the card.
 */
export function drawRunDetail(run, { family, now, view, stopping, onCancel, onOpenModel = null, hasModel = () => true }) {
  const history = run.history ?? [];
  const total = Number(run.epochs ?? run.params?.epochs ?? 0);
  const best = bestEpoch(history);
  const last = history[history.length - 1];
  const left = run.state === "running" ? secondsLeft(run, now) : null;
  const bestRow = history.find((row) => row.epoch === best);
  const name = `${localized(family?.name) || run.family} · ${family?.variants.find((item) => item.id === run.variant)?.label ?? run.variant}`;
  const status = run.state === "running" ? (history.length === 0 ? t("ui.models.run.preparing") : left === null ? t("ui.models.run.finishing") : t("ui.models.run.left", { time: formatDuration(left) })) : "";
  const cancel = run.state === "running" && onCancel ? el("button", { type: "button", class: "btn btn-secondary", disabled: stopping, onclick: onCancel }, icon("stop"), el("span", { text: stopping ? t("ui.models.run.stopping") : t("ui.models.run.cancel") })) : null;
  const head = el("div", { class: "run-head" }, el("div", { class: "run-title" }, el("h3", { text: name }), stateBadge(run.state), status ? el("span", { class: "muted", text: status }) : null), cancel);
  const split = run.split ?? {};
  const tiles = el("div", { class: "metrics" }, tile(t("ui.models.run.epoch"), total > 0 ? t("ui.models.run.epoch_of", { done: history.length, total }) : String(history.length), run.state === "running" ? t("ui.models.run.at_most") : ""), tile(t("ui.models.chart.loss"), last ? formatDecimal(last.loss, 3) : "–"), tile(t("ui.models.run.best_macro"), bestRow ? formatDecimal(bestRow.val_macro_f1, 3) : "–", bestRow ? t("ui.models.run.at_epoch", { epoch: best }) : ""), tile(t("ui.models.run.examples"), split.train !== undefined ? String(split.train + split.validation) : "–", split.train !== undefined ? t("ui.models.run.split", { train: split.train, validation: split.validation }) : ""));
  const rows = paramRows(run, family);
  const facts = el("dl", { class: "facts" }, el("dt", { text: t("ui.models.run.device") }), el("dd", { text: run.device }), el("dt", { text: t("ui.models.run.started") }), el("dd", { text: formatDate(run.started) }), ...(run.model ? [el("dt", { text: t("ui.models.run.version") }), el("dd", {}, onOpenModel && hasModel(run.model) ? el("button", { type: "button", class: "btn btn-link", text: t("ui.models.run.open_version", { model: run.model }), onclick: () => onOpenModel(run.model) }) : el("span", { text: hasModel(run.model) ? `m${run.model}` : t("ui.models.run.version_deleted", { model: run.model }) }))] : []));
  const params = rows.length > 0 ? el("details", { class: "run-params" }, el("summary", { text: t("ui.models.run.params") }), el("dl", { class: "facts" }, ...rows.flatMap(([label, value]) => [el("dt", { text: label }), el("dd", { text: value })]))) : null;
  return el("section", { class: "run-card", "aria-label": name }, head, tiles, drawCurves(run, best, view), facts, params);
}
