/**
 * The selection of Curation: what it holds in the scope (the images of other tasks leave it), the grid of its
 * images, and the images the actions touch.
 * @module components/curation/curation-selection
 */

import { ApiError } from "../../shell/api.js";
import {
  readFindingFlags, readHealthFlags, readLabelCheckFlags, readSelectionSummary,
} from "./curation-api.js";
import { SELECTION_GRID_MAX } from "./curation-state.js";

/**
 * Keep the images the server kept, in the order they were selected (a search by text gives them best first).
 * @param {string[]} asked - the ids of the selection, in its order.
 * @param {string[]} kept - the ids the server kept (in the scope, still in the project).
 * @returns {string[]} the kept ids in the order asked.
 */
export function keptInOrder(asked, kept) {
  const known = new Set(kept);
  return asked.filter((id) => known.has(id));
}

/**
 * Read the findings of the images the grid can show (the chips), only those images: their health tiles, the leaks
 * and duplicates they are part of, and the class the label check suggests.
 * @param {Object} s - the state of the tab (`ids`, `limits`, `parts`); `flagged`, `groupFlags` and `checkFlags`
 *   are set.
 * @returns {Promise<void>} resolves when read.
 */
export async function refreshFlags(s) {
  const ids = s.ids.slice(0, SELECTION_GRID_MAX);
  const { health, findings, labelCheck } = s.parts;
  const type = s.project.type;
  const [healthAnswer, groupAnswer, checkAnswer] = await Promise.all([
    ids.length > 0 && health?.ready ? readHealthFlags(s.project.id, s.limits, ids) : null,
    ids.length > 0 && findings?.ready ? readFindingFlags(s.project.id, type, ids) : null,
    ids.length > 0 && labelCheck?.ready ? readLabelCheckFlags(s.project.id, type, ids) : null,
  ]);
  s.flagged = healthAnswer?.flagged ?? {};
  s.groupFlags = groupAnswer?.flagged ?? {};
  s.checkFlags = checkAnswer?.flagged ?? {};
}

/**
 * Read what the selection holds in the scope (the images of other tasks leave it) and show its images in the grid
 * with the chips of their health findings.
 * @param {Object} s - the state of the tab.
 * @returns {Promise<void>} resolves when read.
 */
export async function refreshSelection(s) {
  if (s.ids.length === 0) {
    s.summary = null;
    s.flagged = {};
    s.groupFlags = {};
    s.checkFlags = {};
    s.gridHost.hidden = true;
    return;
  }
  try {
    const answer = await readSelectionSummary(s.project.id, s.project.type, s.ids, s.task);
    s.ids = keptInOrder(s.ids, answer.ids);
    s.summary = answer.summary;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    s.summary = null;
  }
  s.gridHost.hidden = s.ids.length === 0;
  await refreshFlags(s);
  if (s.ids.length > 0) {
    s.grid.setScope({ type: s.project.type, ids: s.ids.slice(0, SELECTION_GRID_MAX).join(",") });
    s.grid.reload();
  }
}

/**
 * Give the images the actions touch: the ones of the selection ticked in the grid, else the whole selection.
 * @param {Object} s - the state of the tab.
 * @returns {string[]} the ids.
 */
export function actionIds(s) {
  const selected = new Set(s.ids);  // a tick left from a selection cleared since never counts
  const ticked = s.grid.selectedIds().filter((id) => selected.has(id));
  return ticked.length > 0 ? ticked : s.ids;
}
