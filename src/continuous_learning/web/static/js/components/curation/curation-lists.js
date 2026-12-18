/**
 * The row lists of Curation: possible mislabels, health findings with their thresholds, diverse picks and the
 * excluded images. Every row has a thumbnail, what the check says about the image and the actions that make sense.
 * @module components/curation/curation-lists
 */

import { el } from "../../shell/dom.js";
import { formatDecimal, formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { embedNote } from "./curation-embed.js";
import { measureLabel } from "./curation-text.js";
import { HEALTH_ISSUES, LIMIT_ISSUES, inScope, healthRows } from "./curation-state.js";

/**
 * Draw the thumbnail of a row.
 * @param {string} id - the image.
 * @param {string} name - its name.
 * @returns {HTMLElement} the picture.
 */
function rowThumb(id, name) {
  return el("img", { class: "cur-row-thumb", src: `/api/images/${id}/thumb`, alt: name, loading: "lazy", decoding: "async" });
}

/**
 * Draw one row.
 * @param {string} id - the image.
 * @param {string} name - its name.
 * @param {string} detail - what the check says about it.
 * @param {...HTMLElement} actions - the buttons of the row.
 * @returns {HTMLElement} the row.
 */
function row(id, name, detail, ...actions) {
  return el(
    "li",
    { class: "cur-row", "data-image": id },
    rowThumb(id, name),
    el("span", { class: "cur-row-text" }, el("span", { class: "cur-row-name", text: name }), el("span", { class: "muted", text: detail })),
    el("span", { class: "cur-row-actions" }, ...actions),
  );
}

/**
 * Draw a small button.
 * @param {string} text - its text.
 * @param {Function} onClick - what it does.
 * @returns {HTMLElement} the button.
 */
function small(text, onClick) {
  return el("button", { type: "button", class: "btn btn-secondary btn-sm", text, onclick: onClick });
}

/**
 * Draw the possible mislabels.
 * @param {Object} s - the state of the tab.
 * @param {Object} act - the actions of the tab (`select`).
 * @returns {HTMLElement} the list, or the sentence that says why there is none.
 */
export function drawMislabels(s, act) {
  const data = s.parts.labelCheck;
  if (data === null) {
    return el("p", { class: "muted", text: t("ui.curation.unavailable") });
  }
  if (!data.supported) {
    return el("p", { class: "muted", text: t("ui.curation.mislabels_unsupported") });
  }
  if (!data.ready) {
    return data.reason === "not_embedded" ? embedNote() : el("p", { class: "muted", text: t("ui.curation.mislabels_not_enough") });
  }
  const rows = data.suspects.filter((item) => inScope(item, s.task));
  if (rows.length === 0) {
    return el("p", { class: "muted", text: t("ui.curation.none_found") });
  }
  return el(
    "ul",
    { class: "cur-rows" },
    ...rows.map((item) => row(item.id, item.name, t("ui.curation.mislabel_detail", { label: item.label.name, suggested: item.suggested.name }), small(t("ui.curation.select"), () => act.select([item.id])))),
  );
}

/**
 * Describe the measures that flagged an image.
 * @param {Object<string, number>} measures - its measures.
 * @param {string} issue - the issue that listed it.
 * @returns {string} for example "Sharpness 4.2".
 */
function measureText(measures, issue) {
  if (issue === "blurry") {
    return `${measureLabel("sharpness")} ${formatDecimal(measures.sharpness ?? 0, 1)}`;
  }
  if (issue === "dark" || issue === "bright") {
    return `${measureLabel("brightness")} ${formatDecimal(measures.brightness ?? 0, 2)}`;
  }
  if (issue === "uniform") {
    return `${measureLabel("contrast")} ${formatDecimal(measures.contrast ?? 0, 3)}`;
  }
  if (issue === "odd_shape") {
    return `${measureLabel("aspect")} ${formatDecimal(measures.aspect ?? 0, 1)}`;
  }
  return measures.width ? `${formatNumber(measures.width)} × ${formatNumber(measures.height)}` : "";
}

/**
 * Give how many decimals a slider value needs: as many as its step has.
 * @param {number} step - the step of the slider.
 * @returns {number} the decimals.
 */
function decimalsOf(step) {
  return (String(step).split(".")[1] ?? "").length;
}

/**
 * Draw a slider for one threshold, with its value and the line that says how many images it finds at that value;
 * moving it asks for the list at the new value (after a pause, the line follows).
 * @param {string} text - the label of the threshold.
 * @param {string} name - the name of the threshold in the query.
 * @param {{min: number, max: number, step: number}} range - the slider range.
 * @param {Object} s - the state of the tab.
 * @param {Function} onChange - called with the name and the value.
 * @returns {HTMLElement} the control.
 */
function slider(text, name, range, s, onChange) {
  const decimals = decimalsOf(range.step);
  const value = el("output", { text: formatDecimal(s.limits[name], decimals) });
  const input = el("input", { type: "range", min: range.min, max: range.max, step: range.step, value: s.limits[name], "aria-label": text });
  input.addEventListener("input", () => {
    value.textContent = formatDecimal(Number(input.value), decimals);
  });
  input.addEventListener("change", () => onChange(name, Number(input.value)));
  const found = healthRows(s.parts.health, [LIMIT_ISSUES[name]], s.task).length;
  const line = el("span", { class: "muted cur-slider-count", text: t("ui.curation.limit_count", { limit: text, value: formatDecimal(s.limits[name], decimals), count: found, shown: formatNumber(found) }) });
  return el("label", { class: "cur-slider" }, el("span", { text }), input, value, line);
}

/**
 * Draw the thresholds of a health tile.
 * @param {string} check - `odd`, `exposure` or `blurry` (the others have none).
 * @param {Object} s - the state of the tab.
 * @param {Function} onChange - called with the threshold name and value.
 * @returns {HTMLElement[]} the sliders.
 */
function sliders(check, s, onChange) {
  if (check === "odd") {
    return [slider(t("ui.curation.limit.min_side"), "min_side", { min: 16, max: 512, step: 8 }, s, onChange), slider(t("ui.curation.limit.max_aspect"), "max_aspect", { min: 1.5, max: 10, step: 0.5 }, s, onChange), slider(t("ui.curation.limit.min_contrast"), "min_contrast", { min: 0, max: 0.2, step: 0.005 }, s, onChange)];
  }
  if (check === "exposure") {
    return [slider(t("ui.curation.limit.dark"), "dark", { min: 0, max: 0.5, step: 0.01 }, s, onChange), slider(t("ui.curation.limit.bright"), "bright", { min: 0.5, max: 1, step: 0.01 }, s, onChange)];
  }
  if (check === "blurry") {
    return [slider(t("ui.curation.limit.min_sharpness"), "min_sharpness", { min: 0, max: 300, step: 5 }, s, onChange)];
  }
  return [];
}

/**
 * Draw the health findings of one tile, with its thresholds.
 * @param {Object} s - the state of the tab.
 * @param {string} check - `unusable`, `odd`, `exposure` or `blurry`.
 * @param {Object} act - the actions of the tab (`select`, `runHealth`, `setLimit`).
 * @returns {HTMLElement} the panel body.
 */
export function drawHealth(s, check, act) {
  const health = s.parts.health;
  if (health === null) {
    return el("p", { class: "muted", text: t("ui.curation.unavailable") });
  }
  if (!health.ready) {
    return el("div", { class: "cur-run" }, el("p", { class: "muted", text: t("ui.curation.health_not_run") }), el("button", { type: "button", class: "btn btn-primary", text: t("ui.curation.health_run"), onclick: act.runHealth }));
  }
  const rows = healthRows(health, HEALTH_ISSUES[check], s.task);
  const list = rows.length === 0 ? el("p", { class: "muted", text: t("ui.curation.none_found") }) : el("ul", { class: "cur-rows" }, ...rows.map((item) => row(item.id, item.name, measureText(item.measures, item.issue), small(t("ui.curation.select"), () => act.select([item.id])))));
  return el("div", {}, el("div", { class: "cur-limits" }, ...sliders(check, s, act.setLimit)), list);
}

/**
 * Draw the diverse picks: the number to pick, the button and the picked images.
 * @param {Object} s - the state of the tab.
 * @param {Object} act - the actions of the tab (`select`, `pick`).
 * @returns {HTMLElement} the panel body.
 */
export function drawPicks(s, act) {
  const value = String(s.pickCount ?? 20);
  const count = el("input", { type: "number", class: "input", min: "1", max: "500", value });
  const form = el("div", { class: "cur-pick-form" }, el("label", {}, el("span", { text: t("ui.curation.picks_count") }), count), el("button", { type: "button", class: "btn btn-primary", text: t("ui.curation.picks_run"), onclick: () => act.pick(Math.max(1, Math.min(500, Number(count.value) || 20))) }));
  const picks = s.picks;
  if (picks === null) {
    return el("div", {}, form);
  }
  if (!picks.ready) {
    return el("div", {}, form, picks.reason === "not_embedded" ? embedNote() : el("p", { class: "muted", text: t("ui.curation.picks_none") }));
  }
  const ids = picks.picks.map((item) => item.id);
  const all = small(t("ui.curation.select_all", { count: ids.length }), () => act.select(ids));
  const scale = el("p", { class: "muted cur-picks-scale", text: t("ui.curation.picks_scale") });
  const rows = picks.picks.map((item, index) => {
    const text = pickDistanceText(item.distance, index, picks.taught > 0);
    return row(item.id, item.name, text, small(t("ui.curation.select"), () => act.select([item.id])));
  });
  return el("div", {}, form, scale, all, el("ul", { class: "cur-rows" }, ...rows));
}

/**
 * Say how far a pick is from what came before it: the taught images and the earlier picks, or only the
 * earlier picks when nothing is taught (the first pick then has nothing to be far from).
 * @param {number} distance - the cosine distance when it was picked.
 * @param {number} index - its place among the picks, from 0.
 * @param {boolean} taught - whether some images are taught.
 * @returns {string} the translated line.
 */
export function pickDistanceText(distance, index, taught) {
  const value = formatDecimal(distance, 2);
  if (taught) {
    return t("ui.curation.pick_distance", { value });
  }
  return index === 0 ? t("ui.curation.pick_first") : t("ui.curation.pick_distance_picks", { value });
}

/**
 * Draw the excluded images with the button that brings them back.
 * @param {Object} s - the state of the tab.
 * @param {Object} act - the actions of the tab (`select`, `restore`).
 * @returns {HTMLElement} the list, or a sentence when there is none.
 */
export function drawExcluded(s, act) {
  const data = s.parts.excluded;
  if (data === null) {
    return el("p", { class: "muted", text: t("ui.curation.unavailable") });
  }
  const rows = data.items.filter((item) => inScope(item, s.task));
  if (rows.length === 0) {
    return el("p", { class: "muted", text: t("ui.curation.none_excluded") });
  }
  return el("ul", { class: "cur-rows" }, ...rows.map((item) => row(item.id, item.name, "", small(t("ui.curation.restore"), () => act.restore([item.id])))));
}
