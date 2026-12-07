/**
 * The "images from a link" filter of the Data grid: the list is cut to the image ids in the address
 * (`?ids=i001,i002`, for example from the version card of an anomaly model), shown as one chip with the count
 * and a button that clears it. It composes with every other filter of the page.
 * @module components/ids-chip
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { readQuery, withQueryKey } from "../shell/routes.js";

/** The query key of the address that holds the ids. */
export const IDS_KEY = "ids";

/** The most ids the filter keeps (the server refuses more with 422). */
export const IDS_MAX = 500;

/**
 * Read the ids of the filter from the route query.
 * @param {string} hash - `window.location.hash`.
 * @returns {string[]} the ids without blanks or repeats, up to `IDS_MAX`; empty when there is no filter.
 */
export function idsFromRoute(hash) {
  const found = (readQuery(hash)[IDS_KEY] ?? "").split(",").map((id) => id.trim()).filter((id) => id !== "");
  return [...new Set(found)].slice(0, IDS_MAX);
}

/**
 * Turn the ids into the query parameter of the images list.
 * @param {string[]} ids - the ids of the filter.
 * @returns {Object<string, string>} `{ids: "a,b"}`, or nothing when there is no id.
 */
export function idsQuery(ids) {
  return ids.length === 0 ? {} : { [IDS_KEY]: ids.join(",") };
}

/**
 * Give the address that keeps (or drops) the ids of the filter.
 * @param {string} hash - `window.location.hash`.
 * @param {string[]} ids - the ids of the filter.
 * @returns {string} the same address with `ids=` set, or without the key when there is no id.
 */
export function routeWithIds(hash, ids) {
  return withQueryKey(hash, IDS_KEY, ids.join(","));
}

/**
 * Create the chip.
 * @param {Object} options - how it works.
 * @param {Function} options.onClear - called when the person clears the filter.
 * @returns {Object} the chip: `element`, `set(ids)` (show the ids, or hide it when there are none) and `refresh()`
 *   (write its texts again after a language change).
 */
export function createIdsChip({ onClear }) {
  let count = 0;
  const label = el("span", { class: "ids-chip-text" });
  const clear = el("button", { type: "button", class: "btn btn-ghost btn-sm ids-chip-clear" });
  const element = el("div", { class: "ids-chip", role: "group" }, el("span", { class: "chip" }, label), clear);
  element.hidden = true;
  clear.addEventListener("click", () => onClear());

  /**
   * Write the texts.
   */
  function refresh() {
    label.textContent = t("ui.data.ids.chip", { count });
    clear.textContent = t("ui.data.ids.clear");
  }

  return {
    element,
    set(ids) {
      count = ids.length;
      element.hidden = count === 0;
      refresh();
    },
    refresh,
  };
}
