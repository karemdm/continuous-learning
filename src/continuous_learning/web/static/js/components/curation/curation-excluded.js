/**
 * The Excluded check of Curation: the excluded images of the scope, a page at a time with Previous and Next, with
 * a tick on each one and "Restore N" for the ticked ones. "Select all" ticks the images of the page; when the list
 * holds more, "Select all N excluded images" ticks every one of them, so restoring acts on the whole list of the
 * scope without reading it. The server keeps only the images of the task chosen as the scope.
 * @module components/curation/curation-excluded
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { createPager } from "../../shell/pager.js";
import { readExcludedPage } from "./curation-api.js";

/** The excluded images of a page. */
export const EXCLUDED_PAGE = 50;

/**
 * Read the page of the excluded images shown (the last page when this one is now empty).
 * @param {Object} s - the state of the tab (`project`, `task` and `excludedView`).
 * @returns {Promise<{total: number, items: Object[]}|null>} the page, or null when it could not be read.
 */
export async function readExcluded(s) {
  const view = s.excludedView;
  const answer = await readExcludedPage(s.project.id, s.project.type, s.task, view.offset, EXCLUDED_PAGE);
  if (answer === null || answer.items.length > 0 || view.offset === 0) {
    return answer;
  }
  view.offset = Math.max(0, Math.floor((answer.total - 1) / EXCLUDED_PAGE) * EXCLUDED_PAGE);
  return readExcludedPage(s.project.id, s.project.type, s.task, view.offset, EXCLUDED_PAGE);
}

/**
 * Read the excluded images of the scope again, keep them in the state and draw.
 * @param {Object} s - the state of the tab.
 * @param {Function} paint - draws the tiles and the panel of the active check.
 * @returns {Promise<void>} resolves when drawn.
 */
export async function reloadExcluded(s, paint) {
  const { task } = s;
  const excluded = await readExcluded(s);
  if (task !== s.task) {
    return;  // the scope changed meanwhile: its own reading draws
  }
  s.parts = { ...s.parts, excluded };
  paint();
}

/**
 * Show the previous or the next page of the excluded images (the ticks stay).
 * @param {Object} s - the state of the tab.
 * @param {number} step - -1 or 1.
 * @param {Function} paint - draws the tiles and the panel of the active check.
 * @returns {Promise<void>} resolves when drawn.
 */
export function turnExcluded(s, step, paint) {
  s.excludedView.offset = Math.max(0, s.excludedView.offset + step * EXCLUDED_PAGE);
  return reloadExcluded(s, paint);
}

/**
 * Count the ticked images.
 * @param {Object} view - the place and the ticks (`excludedView`).
 * @param {number} total - the images of the list.
 * @returns {number} the whole list while it is all chosen, else the ticked ids of every page.
 */
function chosenCount(view, total) {
  return view.every ? total : view.chosen.size;
}

/**
 * Give the images a restore acts on: the ticked ids, or null (the whole list of the scope) when every image of it
 * is ticked, so the images of the pages not shown come back too.
 * @param {Object} view - the place and the ticks (`excludedView`).
 * @param {number} total - the images of the list.
 * @returns {string[]|null} the ids, or null for the whole list.
 */
export function restoreChoice(view, total) {
  return view.every || (total > 0 && view.chosen.size === total) ? null : [...view.chosen];
}

/**
 * Draw the excluded images of the page with their ticks, "Select all", "Restore N" and the pager.
 * @param {Object} s - the state of the tab (`parts.excluded` and `excludedView`).
 * @param {Object} act - the actions of the tab (`restore(ids|null)`, `excludedPage(step)`).
 * @returns {HTMLElement} the list, or a sentence when there is none.
 */
export function drawExcluded(s, act) {
  const data = s.parts.excluded;
  if (data === null) {
    return el("p", { class: "muted", text: t("ui.curation.unavailable") });
  }
  if (data.total === 0) {
    return el("p", { class: "muted", text: t("ui.curation.none_excluded") });
  }
  const parts = { state: s.excludedView, data, boxes: new Map() };
  parts.summary = el("p", { class: "muted", role: "status" });
  parts.all = el("input", { type: "checkbox" });
  parts.all.addEventListener("change", () => chooseAll(parts, parts.all.checked));
  parts.every = el("button", { type: "button", class: "btn btn-link", onclick: () => chooseEvery(parts) });
  parts.restore = el("button", { type: "button", class: "btn btn-secondary btn-sm", onclick: () => restoreChosen(parts, act) });
  parts.pager = createPager({ labelKey: "ui.curation.excluded_list.pages", onStep: (step) => act.excludedPage(step) });
  const head = el("div", { class: "cur-excluded-head" }, el("label", { class: "cur-excluded-all" }, parts.all, el("span", { text: t("ui.curation.excluded_list.select_all") })), parts.every, parts.restore);
  const rows = data.items.map((item) => excludedRow(parts, item));
  paintChoice(parts);
  return el("div", { class: "cur-excluded" }, parts.summary, head, el("ul", { class: "cur-rows" }, ...rows), parts.pager.element);
}

/**
 * Draw one excluded image: its tick, its thumbnail and its name, the whole row ticking it.
 * @param {Object} parts - the parts of the list.
 * @param {{id: string, name: string}} item - the image.
 * @returns {HTMLElement} the row.
 */
function excludedRow(parts, item) {
  const box = el("input", { type: "checkbox", checked: isChosen(parts.state, item.id) });
  box.addEventListener("change", () => chooseOne(parts, item.id, box.checked));
  parts.boxes.set(item.id, box);
  const thumb = el("img", { class: "cur-row-thumb", src: `/api/images/${item.id}/thumb`, alt: "", loading: "lazy", decoding: "async" });
  return el("li", { "data-image": item.id }, el("label", { class: "cur-row cur-row-pick" }, box, thumb, el("span", { class: "cur-row-name", text: item.name })));
}

/**
 * Say whether an image is ticked (every image is while the whole list is chosen).
 * @param {Object} view - the place and the ticks.
 * @param {string} id - the image.
 * @returns {boolean} true when it is ticked.
 */
function isChosen(view, id) {
  return view.every || view.chosen.has(id);
}

/**
 * Tick every image of the page shown, or none.
 * @param {Object} parts - the parts of the list.
 * @param {boolean} on - true to tick them all.
 */
function chooseAll(parts, on) {
  parts.state.every = false;
  for (const item of parts.data.items) {
    parts.state.chosen[on ? "add" : "delete"](item.id);
  }
  paintChoice(parts);
}

/**
 * Tick every image of the list, the pages not shown included.
 * @param {Object} parts - the parts of the list.
 */
function chooseEvery(parts) {
  parts.state.every = true;
  paintChoice(parts);
}

/**
 * Tick or untick one image; unticking one while the whole list is chosen keeps the other images of the page ticked.
 * @param {Object} parts - the parts of the list.
 * @param {string} id - the image.
 * @param {boolean} on - true to tick it.
 */
function chooseOne(parts, id, on) {
  const { state } = parts;
  if (state.every && !on) {
    state.every = false;
    state.chosen = new Set(parts.data.items.map((item) => item.id));
  }
  state.chosen[on ? "add" : "delete"](id);
  paintChoice(parts);
}

/**
 * Restore the ticked images (the whole list of the scope when every one is ticked), then forget the ticks.
 * @param {Object} parts - the parts of the list.
 * @param {Object} act - the actions of the tab.
 */
function restoreChosen(parts, act) {
  const ids = restoreChoice(parts.state, parts.data.total);
  parts.state.chosen = new Set();
  parts.state.every = false;
  act.restore(ids);
}

/**
 * Write the summary line, the ticks, the state of "Select all", the offer to tick the whole list when it holds more
 * than the page, "Restore N" and the pager.
 * @param {Object} parts - the parts of the list.
 */
function paintChoice(parts) {
  const { state, data } = parts;
  const chosen = chosenCount(state, data.total);
  const picked = chosen === 0 ? "" : ` ${t("ui.curation.excluded_list.selected", { count: chosen })}`;
  parts.summary.textContent = t("ui.curation.excluded_list.count", { count: data.total }) + picked;
  for (const [id, box] of parts.boxes) {
    box.checked = isChosen(state, id);
  }
  const ticked = data.items.filter((item) => isChosen(state, item.id)).length;
  parts.all.checked = data.items.length > 0 && ticked === data.items.length;
  parts.all.indeterminate = ticked > 0 && ticked < data.items.length;
  parts.every.textContent = t("ui.curation.excluded_list.select_every", { count: data.total });
  parts.every.hidden = state.every || !parts.all.checked || data.total <= data.items.length;
  parts.restore.textContent = chosen === 0 ? t("ui.curation.restore") : t("ui.curation.restore_n", { count: chosen });
  parts.restore.disabled = chosen === 0;
  parts.pager.paint(state.offset, data.items.length, data.total);
}
