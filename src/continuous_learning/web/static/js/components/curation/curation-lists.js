/**
 * The row lists of Curation: possible mislabels, health findings with their thresholds and diverse picks. Every row
 * has a thumbnail, what the check says about the image and the actions that make sense.
 * @module components/curation/curation-lists
 */

import { el } from "../../shell/dom.js";
import { formatDecimal, formatNumber, formatPercent } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { pollJob } from "../../shell/poll.js";
import { showToast } from "../../shell/toast.js";
import { readHealth, readLabelCheck } from "./curation-api.js";
import { embedNote } from "./curation-embed.js";
import { healthProgressText } from "./curation-health.js";
import { measureLabel } from "./curation-text.js";
import { refreshFlags } from "./curation-selection.js";
import { LIMIT_ISSUES } from "./curation-state.js";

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
 * Say why an image may be mislabeled: how probable the check finds the suggested class and the given one, and in how
 * many of its most similar labeled images the suggested class is.
 * @param {Object} item - the possible mislabel (`label`, `suggested`, `shares`, `neighbours`).
 * @returns {string} the translated line.
 */
function mislabelDetail(item) {
  const suggested = item.suggested.name;
  const near = item.neighbours.filter((other) => other.class === suggested).length;
  return t("ui.curation.mislabel_detail", { label: item.label.name, suggested, share: formatPercent(item.shares.suggested), own: formatPercent(item.shares.label), near, shown: item.neighbours.length });
}

/**
 * Draw the possible mislabels of the scope, read a page at a time; while more remain, a marker at the end reads the
 * next page when it scrolls near. While the label check job runs, a line says so above the previous check.
 * @param {Object} s - the state of the tab.
 * @param {Object} act - the actions of the tab (`select`, `moreMislabels`).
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
    if (data.reason === "not_embedded") {
      return embedNote();
    }
    const text = data.reason === "checking" ? "ui.curation.mislabels_checking" : "ui.curation.mislabels_not_enough";
    return el("p", { class: "muted", role: "status", text: t(text) });
  }
  const notes = data.stale ? [el("p", { class: "muted", role: "status", text: t("ui.curation.mislabels_stale") })] : [];
  const listed = listedMislabels(s);
  if (listed.rows.length === 0) {
    return el("div", {}, ...notes, el("p", { class: "muted", text: t(listed.failed ? "ui.curation.unavailable" : "ui.curation.none_found") }));
  }
  const rows = listed.rows.map((item) => row(item.id, item.name, mislabelDetail(item), small(t("ui.curation.select"), () => act.select([item.id]))));
  const list = el("ul", { class: "cur-rows" }, ...rows);
  s.mislabelObserver?.disconnect();
  if (listed.rows.length < listed.total && !listed.failed) {
    const sentinel = el("li", { class: "cur-rows-more", "aria-hidden": "true" });
    list.append(sentinel);
    s.mislabelObserver = new IntersectionObserver((entries) => entries.some((entry) => entry.isIntersecting) && act.moreMislabels(), { rootMargin: "400px" });
    s.mislabelObserver.observe(sentinel);
  }
  return el("div", {}, ...notes, list);
}

/**
 * Give the suspects read so far for the answer of the label check, starting from its first page.
 * @param {Object} s - the state of the tab (`mislabelList` is set).
 * @returns {{labelCheck: Object, rows: Object[], total: number, failed: boolean, loading: boolean}} the list.
 */
function listedMislabels(s) {
  const data = s.parts.labelCheck;
  if (s.mislabelList?.labelCheck !== data) {
    s.mislabelList = { labelCheck: data, rows: [...data.suspects], total: data.count, failed: false, loading: false };
  }
  return s.mislabelList;
}

/**
 * Read the next page of the possible mislabels of the scope and draw.
 * @param {Object} s - the state of the tab.
 * @param {Function} paint - draws the panel again.
 * @returns {Promise<void>} resolves when drawn.
 */
export async function moreMislabels(s, paint) {
  const data = s.parts.labelCheck;
  const list = s.mislabelList;
  if (!data?.ready || list?.labelCheck !== data || list.loading || list.failed || list.rows.length >= list.total) {
    return;
  }
  list.loading = true;
  const answer = await readLabelCheck(s.project.id, s.project.type, s.task, list.rows.length);
  list.loading = false;
  if (s.mislabelList !== list || s.parts.labelCheck !== data) {
    return;  // another scope or answer meanwhile: its own reading draws
  }
  if (answer === null || !answer.ready) {
    list.failed = true;
  } else {
    list.rows.push(...answer.suspects);
    list.total = answer.count;
  }
  paint();
}

/**
 * Read the label check of the scope again (its count, its first page and the chips) and draw.
 * @param {Object} s - the state of the tab.
 * @param {Function} paint - draws the tiles and the panel of the active check.
 * @returns {Promise<void>} resolves when drawn.
 */
export async function reloadMislabels(s, paint) {
  const { task } = s;
  const labelCheck = await readLabelCheck(s.project.id, s.project.type, task);
  if (task !== s.task || s.signal.aborted) {
    return;  // the scope changed meanwhile: its own reading draws
  }
  s.parts = { ...s.parts, labelCheck };
  await refreshFlags(s);
  paint();
  followCheck(s, paint);
}

/**
 * Follow the label check job the last answer names, and read the check again when it is done.
 * @param {Object} s - the state of the tab (`checkRun` is the job followed).
 * @param {Function} paint - draws the tiles and the panel of the active check.
 */
export function followCheck(s, paint) {
  const job = s.parts.labelCheck?.job ?? null;
  if (job === null || s.checkRun === job || s.signal.aborted) {
    return;
  }
  s.checkRun = job;
  pollJob(job, () => null, s.signal)
    .catch(() => null)
    .then((ended) => {
      if (s.checkRun === job) {
        s.checkRun = null;
      }
      if (ended?.state === "done" && !s.signal.aborted) {
        reloadMislabels(s, paint);  // a failed or cancelled job is not asked again until the next visit
      }
    });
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
  const found = s.parts.health?.counts?.[LIMIT_ISSUES[name]] ?? 0;  // counted by the server in the scope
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
 * Read the health findings of the scope again (it changed) and draw; an answer for a scope left meanwhile is dropped.
 * @param {Object} s - the state of the tab.
 * @param {Function} paint - draws the tiles and the panel of the active check.
 * @returns {Promise<void>} resolves when drawn.
 */
export async function reloadHealth(s, paint) {
  const { task } = s;
  const health = await readHealth(s.project.id, s.limits, task);
  if (task !== s.task) {
    return;  // the scope changed meanwhile: its own reading draws
  }
  s.parts = { ...s.parts, health };
  await refreshFlags(s);  // the chips follow the thresholds
  paint();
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
    return runPanel(s, act);
  }
  const unchecked = health.total - health.measured;  // added since the check ran, or not reached yet
  const idle = t("ui.curation.health_unchecked", { count: unchecked, shown: formatNumber(unchecked) });
  const status = s.healthJob || unchecked > 0 ? runPanel(s, act, idle) : null;
  const limits = el("div", { class: "cur-limits" }, ...sliders(check, s, act.setLimit));
  const listed = listedRows(s, check);
  if (listed === null) {
    act.moreHealth(check);  // the first page of this tile, scope and answer
    return el("div", {}, status, limits, el("p", { class: "muted", text: t("ui.loading") }));
  }
  return el("div", {}, status, limits, healthList(s, listed, check, act));
}

/**
 * Draw the run of the health check: the button, or while the job runs how far it is.
 * @param {Object} s - the state of the tab (`healthJob` is the job that runs, if any).
 * @param {Object} act - the actions of the tab (`runHealth`).
 * @param {string} [idle] - what the line says while no job runs (by default, that the check has not run).
 * @returns {HTMLElement} the panel body.
 */
function runPanel(s, act, idle = t("ui.curation.health_not_run")) {
  const running = Boolean(s.healthJob);
  const line = running ? healthProgressText(s.healthJob) : idle;
  const label = running ? t("ui.curation.health_checking") : t("ui.curation.health_run");
  const attributes = { type: "button", class: "btn btn-primary", text: label, onclick: act.runHealth, disabled: running };
  return el("div", { class: "cur-run" }, el("p", { class: "muted", role: "status", text: line }), el("button", attributes));
}

/**
 * Give the rows of a health tile read so far, or null when none were read for this tile and this answer.
 * @param {Object} s - the state of the tab.
 * @param {string} check - the tile.
 * @returns {Object|null} the list (`rows`, `total`, `failed`).
 */
function listedRows(s, check) {
  const list = s.healthList ?? null;
  return list !== null && list.tile === check && list.health === s.parts.health && list.total !== null ? list : null;
}

/**
 * Draw the rows of a health tile; while more remain, a marker at the end reads the next page when it scrolls near.
 * @param {Object} s - the state of the tab.
 * @param {Object} listed - the rows read so far.
 * @param {string} check - the tile.
 * @param {Object} act - the actions of the tab (`select`, `moreHealth`).
 * @returns {HTMLElement} the list, or the sentence that says there is none.
 */
function healthList(s, listed, check, act) {
  if (listed.failed && listed.rows.length === 0) {
    return el("p", { class: "muted", text: t("ui.curation.unavailable") });
  }
  if (listed.rows.length === 0) {
    return el("p", { class: "muted", text: t("ui.curation.none_found") });
  }
  const rows = listed.rows.map((item) => row(item.id, item.name, measureText(item.measures, item.issue), small(t("ui.curation.select"), () => act.select([item.id]))));
  const list = el("ul", { class: "cur-rows" }, ...rows);
  s.healthObserver?.disconnect();
  if (listed.rows.length < listed.total && !listed.failed) {
    const sentinel = el("li", { class: "cur-rows-more", "aria-hidden": "true" });
    list.append(sentinel);
    s.healthObserver = new IntersectionObserver((entries) => entries.some((entry) => entry.isIntersecting) && act.moreHealth(check), { rootMargin: "400px" });
    s.healthObserver.observe(sentinel);
  }
  const count = s.parts.health.tiles?.[check] ?? listed.total;  // the number the tile shows, so the two never differ while a job runs
  return el("div", {}, small(t("ui.curation.select_all", { count }), () => selectAllHealth(s, check, act)), list);
}

/**
 * Select every image of a health tile under the current limits, not only the rows read so far: the server gives
 * their ids.
 * @param {Object} s - the state of the tab.
 * @param {string} check - the tile.
 * @param {Object} act - the actions of the tab (`select`).
 * @returns {Promise<void>} resolves when they are selected, or a toast says they cannot be read.
 */
async function selectAllHealth(s, check, act) {
  const answer = await readHealth(s.project.id, s.limits, s.task, check, 0, true);
  if (answer === null || !Array.isArray(answer.ids)) {
    showToast(t("ui.curation.unavailable"), { kind: "error" });
    return;
  }
  act.select(answer.ids);
}

/**
 * Read the next page of the rows of a health tile (the first one for another tile, scope or answer) and draw.
 * @param {Object} s - the state of the tab.
 * @param {string} check - the tile.
 * @param {Function} paint - draws the panel again.
 * @returns {Promise<void>} resolves when drawn.
 */
export async function moreHealth(s, check, paint) {
  const health = s.parts.health;
  const fresh = s.healthList?.tile === check && s.healthList.health === health ? s.healthList : null;
  const list = fresh ?? { tile: check, health, rows: [], total: null, failed: false, loading: false };
  if (list.loading || list.failed || (list.total !== null && list.rows.length >= list.total)) {
    return;
  }
  list.loading = true;
  s.healthList = list;
  const answer = await readHealth(s.project.id, s.limits, s.task, check, list.rows.length);
  list.loading = false;
  if (s.healthList !== list || s.parts.health !== health) {
    return;  // another tile, scope or answer meanwhile: its own reading draws
  }
  if (answer === null) {
    list.failed = true;
    list.total = list.rows.length;
  } else {
    list.rows.push(...answer.rows);
    list.total = answer.rows_total;
  }
  paint();
}

/**
 * Draw the diverse picks: the number to pick, the button and the picked images; before the embeddings exist, only
 * the note that asks for them.
 * @param {Object} s - the state of the tab.
 * @param {Object} act - the actions of the tab (`select`, `pick`).
 * @returns {HTMLElement} the panel body.
 */
export function drawPicks(s, act) {
  if (s.parts.findings?.ready === false) {
    return el("div", {}, embedNote());  // no embeddings yet: a count to pick from would only answer the same note
  }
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
