/**
 * The image search by text in Curation: the box sits in the head beside the scope, and its best matches
 * become the selection ("Selection: Search “red flower” (20 images)"), best match first, so the line, the
 * action bar (Label N, View images, tags...) and the grid of the selection work on them as on a cluster or a
 * region. Only the best matches are taken: the search ranks every image, so acting on all of them would act
 * on everything.
 * @module components/curation/curation-search
 */

import { t } from "../../shell/i18n.js";
import { createTextSearch } from "../text-search.js";

/** How many of the ranked images become the selection. */
export const TOP_MATCHES = 20;

/**
 * Create the search of the tab.
 * @param {Object} s - the state of the tab.
 * @param {Function} select - makes images the selection: `(ids, source)`, resolves when the grid reads them.
 * @returns {Object} the search (see `createTextSearch`).
 */
export function createCurationSearch(s, select) {
  return createTextSearch({
    projectId: s.project.id,
    idPrefix: "cur-text",
    signal: s.signal,
    onResults: (ids, query) => showResults(s, select, ids, query),
    onClear: () => clearResults(s, select),
  });
}

/**
 * Give the source of the selection for a text, as the line above the grid names it.
 * @param {string} query - the text searched.
 * @returns {string} the source.
 */
export function searchSource(query) {
  return t("ui.text_search.source", { query });
}

/**
 * Make the best ranked images the selection and say so when none of them is in the scope.
 * @param {Object} s - the state of the tab.
 * @param {Function} select - makes images the selection.
 * @param {string[]} ids - the images, best first.
 * @param {string} query - the text searched.
 * @returns {Promise<void>} resolves when the selection is read.
 */
export async function showResults(s, select, ids, query) {
  s.searchQuery = query;
  await select(ids.slice(0, TOP_MATCHES), searchSource(query));
  if (ids.length > 0 && s.ids.length === 0) {
    s.search.say("ui.text_search.none_in_scope");
  }
}

/**
 * Clear the selection when it is the one of the search.
 * @param {Object} s - the state of the tab.
 * @param {Function} select - makes images the selection.
 */
function clearResults(s, select) {
  if (s.searchQuery && s.source === searchSource(s.searchQuery)) {
    select([], "");
  }
}

/**
 * Leave the search when another source takes the selection (a cluster, a region, a check), so the box never names
 * images that are no longer shown.
 * @param {Object} s - the state of the tab.
 * @param {string} source - the source of the new selection.
 */
export function leaveSearch(s, source) {
  const query = s.search.text();
  if (query !== "" && source !== searchSource(query)) {
    s.search.reset();
  }
}
