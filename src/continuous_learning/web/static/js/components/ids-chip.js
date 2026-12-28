/**
 * The "images from a link" filter of the Data grid: the list is cut to the image ids in the address
 * (`?ids=i001,i002`, for example from the version card of an anomaly model), shown as one chip with the count
 * and a button that clears it. A search by text (`components/text-search.js`) uses the same filter with its ranked ids,
 * best first, and the text it searched (`&text=`), so the chip then names the search. A selection of Curation too long
 * for the address comes as a saved region (`?region=r3`), or as the selection Curation keeps for Images
 * (`?region=selection`): the list asks the server for the images it holds and the chip names the region or says
 * "Curation selection"; a shorter one comes as ids marked `&from=curation`, so the chip says the same. It composes
 * with every other filter of the page.
 * @module components/ids-chip
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { readQuery, withQueryKey } from "../shell/routes.js";

/** The query key of the address that holds the ids. */
export const IDS_KEY = "ids";

/** The query key of the address that holds the text of a search by text. */
export const TEXT_KEY = "text";

/** The query key of the address that holds the saved region whose images the list shows. */
export const REGION_KEY = "region";

/** The query key that says where the ids of the address come from, and its value for a selection of Curation. */
export const FROM_KEY = "from";
export const FROM_CURATION = "curation";

/** The region id of the selection Curation keeps for Images (one at a time, not a region of the list). */
export const KEPT_SELECTION = "selection";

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
 * Read the text of the search by text that gave the ids, from the route query.
 * @param {string} hash - `window.location.hash`.
 * @returns {string} the text, or "" when the ids came from a link.
 */
export function textFromRoute(hash) {
  return (readQuery(hash)[TEXT_KEY] ?? "").trim();
}

/**
 * Read the saved region of the filter from the route query.
 * @param {string} hash - `window.location.hash`.
 * @returns {string} the region id, or "" when the ids are not of a region.
 */
export function regionFromRoute(hash) {
  return (readQuery(hash)[REGION_KEY] ?? "").trim();
}

/**
 * Tell whether the ids of the address are a selection of Curation (`&from=curation`).
 * @param {string} hash - `window.location.hash`.
 * @returns {boolean} true when Curation sent them.
 */
export function curationFromRoute(hash) {
  return readQuery(hash)[FROM_KEY] === FROM_CURATION;
}

/**
 * Turn the filter into the query parameter of the images list.
 * @param {string[]} ids - the ids of the filter.
 * @param {string} [region] - the saved region they are the images of ("" for none): it goes instead of the ids.
 * @returns {Object<string, string>} `{region: "r3"}`, `{ids: "a,b"}`, or nothing when there is no id.
 */
export function idsQuery(ids, region = "") {
  if (region !== "") {
    return { [REGION_KEY]: region };
  }
  return ids.length === 0 ? {} : { [IDS_KEY]: ids.join(",") };
}

/**
 * Give the address that keeps (or drops) the ids of the filter.
 * @param {string} hash - `window.location.hash`.
 * @param {string[]} ids - the ids of the filter.
 * @param {string} [text] - the text of the search by text that gave them ("" for a link).
 * @returns {string} the same address with `ids=` (and `text=`) set, or without the keys when there is no id; the
 *   region of a link and the mark of a Curation selection go either way.
 */
export function routeWithIds(hash, ids, text = "") {
  const kept = withQueryKey(withQueryKey(hash, IDS_KEY, ids.join(",")), TEXT_KEY, ids.length > 0 ? text : "");
  return withQueryKey(withQueryKey(kept, REGION_KEY, ""), FROM_KEY, "");
}

/**
 * Give the sentence of an empty list while the filter is on.
 * @param {string} text - the text of the search by text that gave the ids ("" for a link).
 * @returns {string} the sentence.
 */
export function idsEmptyText(text) {
  return text === "" ? t("ui.data.ids.empty") : t("ui.text_search.nomatch", { query: text });
}

/**
 * Give the text of the chip: the search, the region or the kept selection the images come from, else a link.
 * @param {{count: number, query: string, region: {name: string|null}|null}} chip - the state of the chip.
 * @returns {string} the text.
 */
function chipText({ count, query, region }) {
  if (query !== "") {
    return t("ui.text_search.chip", { count, query });
  }
  if (region === null) {
    return t("ui.data.ids.chip", { count });
  }
  return region.name === null ? t("ui.data.ids.chip_selection", { count }) : t("ui.data.ids.chip_region", { count, name: region.name });
}

/**
 * Write the texts of the chip.
 * @param {{count: number, query: string, region: Object|null, label: HTMLElement, clear: HTMLElement}} chip - the
 *   state and the two elements that show it.
 */
function paintChip(chip) {
  chip.label.textContent = chipText(chip);
  chip.clear.textContent = t("ui.data.ids.clear");
}

/**
 * Create the chip.
 * @param {Object} options - how it works.
 * @param {Function} options.onClear - called when the person clears the filter.
 * @returns {Object} the chip: `element`, `set(ids, text, region)` (show the ids, named by the text of the search that
 *   gave them, or by the region they are the images of, `{name}` with a null name for a selection of Curation;
 *   hide it when there are none) and `refresh()`
 *   (write its texts again after a language change).
 */
export function createIdsChip({ onClear }) {
  const label = el("span", { class: "ids-chip-text" });
  const clear = el("button", { type: "button", class: "btn btn-ghost btn-sm ids-chip-clear" });
  const chip = { count: 0, query: "", region: null, label, clear };
  const element = el("div", { class: "ids-chip", role: "group" }, el("span", { class: "chip" }, label), clear);
  element.hidden = true;
  clear.addEventListener("click", () => onClear());
  return {
    element,
    set(ids, text = "", region = null) {
      chip.count = ids.length;
      chip.query = text;
      chip.region = region;
      element.hidden = chip.count === 0;
      paintChip(chip);
    },
    refresh: () => paintChip(chip),
  };
}
