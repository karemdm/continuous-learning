/**
 * The way back from Label to the place of the Data grid an image was opened from: its filters (the saved
 * view, the segment, the classes, the tags, the file name search and the marks), the task or job shown and
 * the image itself, which comes back into view, focused and selected. It is kept in memory, once, for the
 * next Data page of that project (Back of the browser or the Data link of the sidebar).
 * @module components/data/data-return
 */

import { keepClassesInRoute, keepSegmentInRoute } from "../../shell/image-filter.js";
import { marksChosen } from "../image-flags.js";
import { setMarks } from "./data-flags.js";
import { gridScope } from "./data-state.js";
import { filterOfPage, putView } from "./data-views.js";

/**
 * The place kept, until the next Data page of its project takes it.
 * @type {{projectId: string, filter: Object, viewId: string|null, marks: Object, scope: Object,
 *   imageId: string, index: number}|null}
 */
let kept = null;

/**
 * Remember where the grid stands before an image is opened in Label.
 * @param {Object} s - the state of the page.
 * @param {{id: string}} image - the image opened.
 */
export function keepPlace(s, image) {
  kept = {
    projectId: s.project.id,
    filter: filterOfPage(s),
    viewId: s.viewId,
    marks: { ...s.marks },
    scope: { ...s.scope },
    imageId: image.id,
    index: s.grid.indexOf(image.id),
  };
}

/**
 * Take the place kept for this project, if any (it is forgotten either way).
 * @param {string} projectId - the project the Data page shows.
 * @returns {Object|null} the place, or null.
 */
export function takePlace(projectId) {
  const found = kept;
  kept = null;
  return found !== null && found.projectId === projectId ? found : null;
}

/**
 * Put the filters and the task or job of a kept place on the page, before the first list is read.
 * @param {Object} s - the state of the page.
 * @param {Object} place - the place (`takePlace`).
 */
export function putPlace(s, place) {
  s.tab = "images";
  putView(s, { id: place.viewId, filter: place.filter });
  keepSegmentInRoute(s.filter, false);  // a reload keeps the filter (the Data link of the sidebar has none)
  keepClassesInRoute(s.filter, s.classes);
  if (marksChosen(place.marks)) {
    setMarks(s, place.marks);
  }
  if (place.scope.task !== null) {
    s.scope = { ...place.scope };
    s.taskPanel.setViewing(s.scope);
    s.scopeBar.set(s.scope);
    s.grid.setScope(gridScope(s, s.scope));
  }
}

/**
 * Bring the image of a kept place back to the middle of the screen, focused and selected (it is looked up
 * by id when the list moved).
 * @param {Object} s - the state of the page.
 * @param {Object} place - the place (`takePlace`).
 * @returns {Promise<void>} resolves when it is shown (nothing happens when it left the list).
 */
export async function revealPlace(s, place) {
  const { grid } = s;
  const loaded = place.index >= 0 && (await grid.loadAt(place.index));
  const same = loaded && grid.imageAt(place.index)?.id === place.imageId;
  const index = same ? place.index : grid.indexOf(place.imageId);
  if (index < 0 || s.signal.aborted) {
    return;
  }
  grid.selectAll([place.imageId]);
  await new Promise((resolve) => window.requestAnimationFrame(resolve));  // laid out: the grid can scroll
  grid.reveal(index);
}
