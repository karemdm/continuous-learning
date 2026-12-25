/**
 * The sort of the Data grid, next to Filters: what the images are sorted by (date added, file name, image size or
 * file size) and the arrow of the direction, as on the Projects list. The server sorts, so the paging of a large
 * project keeps the order; the address keeps it (`?sort=name&dir=desc`), so a reload, a link and Back show the same
 * order. The suggestions to review keep the review order (Uncertain first): the control is hidden there.
 * @module components/data/data-sort
 */

import { t } from "../../shell/i18n.js";
import { gridScope, routeWithOrder } from "./data-state.js";

/** The orders that start with the largest first (the others start with the oldest, or A). */
const FIRST_DESCENDING = new Set(["pixels", "bytes"]);

/**
 * Wire the sort control of the grid.
 * @param {Object} s - the state of the page.
 */
export function wireSort(s) {
  s.sort = { box: s.q("#data-sort"), menu: s.q("#data-sort-by"), flip: s.q("#data-sort-dir") };
  const { menu, flip } = s.sort;
  menu.addEventListener("change", () => chooseOrder(s, { key: menu.value, descending: FIRST_DESCENDING.has(menu.value) }));
  flip.addEventListener("click", () => chooseOrder(s, { ...s.order, descending: !s.order.descending }));
  paintSort(s);
}

/**
 * Take an order: keep it in the address (a new step, so Back goes to the order before) and read the grid again.
 * @param {Object} s - the state of the page.
 * @param {{key: string, descending: boolean}} order - the order chosen.
 * @returns {Promise<void>} resolves when the first page is shown.
 */
function chooseOrder(s, order) {
  s.order = order;
  const next = routeWithOrder(window.location.hash, order);
  if (next !== window.location.hash) {
    window.history.pushState(null, "", next);
  }
  paintSort(s);
  return s.grid.setScope(gridScope(s, s.scope));
}

/**
 * Sort the grid by date added, the newest first (the images of an import lead the list).
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the first page is shown.
 */
export async function showNewestFirst(s) {
  if (s.order.key !== "added" || !s.order.descending) {
    await chooseOrder(s, { key: "added", descending: true });
  }
}

/**
 * Show the order in use: the menu, the arrow and its name (texts again after a language change); hidden while the
 * list shows the suggestions to review, which keep their own order. Nothing happens before the control is wired.
 * @param {Object} s - the state of the page.
 */
export function paintSort(s) {
  if (!s.sort) {
    return;
  }
  const { box, menu, flip } = s.sort;
  box.hidden = s.filter.kind === "review";
  menu.value = s.order.key;
  flip.textContent = s.order.descending ? "↓" : "↑";
  flip.setAttribute("aria-label", t(s.order.descending ? "ui.projects.sort.desc" : "ui.projects.sort.asc"));
  flip.title = flip.getAttribute("aria-label");
}
