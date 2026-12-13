/**
 * The selection of Curation: what it holds in the scope (the images of other tasks leave it), the grid of its
 * images, and the images the actions touch.
 * @module components/curation/curation-selection
 */

import { ApiError } from "../../shell/api.js";
import { readSelection } from "./curation-api.js";
import { SELECTION_GRID_MAX } from "./curation-state.js";

/**
 * Read what the selection holds in the scope (the images of other tasks leave it) and show its images in the grid.
 * @param {Object} s - the state of the tab.
 * @returns {Promise<void>} resolves when read.
 */
export async function refreshSelection(s) {
  if (s.ids.length === 0) {
    s.summary = null;
    s.gridHost.hidden = true;
    return;
  }
  try {
    const answer = await readSelection(s.project.id, s.project.type, s.ids, s.task);
    s.ids = answer.ids;
    s.summary = answer.summary;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    s.summary = null;
  }
  s.gridHost.hidden = s.ids.length === 0;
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
