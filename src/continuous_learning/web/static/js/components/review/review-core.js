/**
 * The calls of a review that boxes and shapes make the same way: which suggestions wait or can be reached, walking
 * through them, hiding them and rejecting one. What differs comes from the adapter in `s.shape` (`render`, `describe`,
 * `reachable` and `classIdOf`).
 * @module components/review/review-core
 */

import { fitChips } from "../chip-fit.js";
import { cycleIndex } from "../boxes/box-geometry.js";
import { answer, following, select } from "./review-answers.js";
import { forgetEdits } from "./review-edits.js";

/**
 * Build the three questions every review asks of its state, from the one that tells whether a suggestion passes the
 * slider and the levels.
 * @param {Function} shown - `(s, item)` gives true when the suggestion passes.
 * @returns {{waiting: Function, visible: Function, reachable: Function}} `waiting(s)` lists the suggestions that wait
 *   for an answer and pass, `visible(s, item)` tells whether one is drawn (it passes and the eye of the Shapes list
 *   did not hide it) and `reachable(s)` lists those the keys and the clicks can reach.
 */
export function deriveReach(shown) {
  const waiting = (s) => s.items.filter((item) => !item.pending && shown(s, item));
  const visible = (s, item) => shown(s, item) && !s.hiddenIds.has(item.id);
  const reachable = (s) => waiting(s).filter((item) => visible(s, item));
  return { waiting, visible, reachable };
}

/**
 * Draw nothing (no image, or the person left the screen).
 * @param {Object} s - the state of the review.
 */
export function clear(s) {
  s.found = null;
  s.items = [];
  s.edits.clear();
  forgetEdits(s);
  s.editing = false;
  s.selectedId = null;
  s.shape.render(s);
}

/**
 * Tell the review the size of the image on screen, in pixels (the readouts and the arrow keys use it).
 * @param {Object} s - the state of the review.
 * @param {number} width - the width.
 * @param {number} height - the height.
 */
export function setImage(s, width, height) {
  s.size = { width, height };
}

/**
 * Keep the lines a constant number of screen pixels.
 * @param {Object} s - the state of the review.
 * @param {number} zoom - the zoom of the canvas (1 is "fit").
 */
export function setZoom(s, zoom) {
  s.host.style.setProperty("--zoom", String(zoom));
  fitChips(s.surface, ".sg-tag");
}

/**
 * Describe a suggestion for the strip.
 * @param {Object} s - the state of the review.
 * @param {Object} item - the suggestion.
 * @returns {{name: string, color: string|null, level: string, text: string, classId: string}} what the strip shows.
 */
export function look(s, item) {
  const classId = s.shape.classIdOf(s, item);
  const named = s.classOf(classId);
  return { name: named?.name ?? classId, color: named?.color ?? null, level: item.level, text: s.shape.describe(s, item), classId };
}

/**
 * Select the next or the previous suggestion in review order (Tab), going round at the ends.
 * @param {Object} s - the state of the review.
 * @param {number} step - 1 or -1.
 * @returns {boolean} true when there is a suggestion to select.
 */
export function walk(s, step) {
  const rest = s.shape.reachable(s);
  if (rest.length === 0) {
    return false;
  }
  const at = rest.findIndex((entry) => entry.id === s.selectedId);
  select(s, rest[cycleIndex(at, step, rest.length)].id, true);
  return true;
}

/**
 * Tell whether Tab has nothing more to walk to: the last reachable suggestion is selected (Tab) or the first one
 * (Shift+Tab), so the key leaves the image and the focus order goes on (WCAG 2.1.2).
 * @param {Object} s - the state of the review.
 * @param {number} step - 1 or -1.
 * @returns {boolean} true when the walk is at its end in that direction.
 */
export function atEdge(s, step) {
  const rest = s.shape.reachable(s);
  const at = rest.findIndex((entry) => entry.id === s.selectedId);
  return at !== -1 && at === (step > 0 ? rest.length - 1 : 0);
}

/**
 * Reject one suggestion (Delete on its row of the Shapes list).
 * @param {Object} s - the state of the review.
 * @param {string} id - the suggestion.
 * @returns {boolean} true when it was answered.
 */
export function rejectOne(s, id) {
  if (!s.items.some((entry) => entry.id === id && !entry.pending)) {
    return false;
  }
  s.selectedId = id;
  return answer(s, true);
}

/**
 * Hide suggestions (the eye of the Shapes list) and dim those of the other classes.
 * @param {Object} s - the state of the review.
 * @param {Set<string>} ids - the suggestions to hide.
 * @param {string|null} classId - the class shown alone, or null.
 */
export function setHidden(s, ids, classId) {
  s.hiddenIds = new Set(ids);
  s.isolatedClass = classId;
  if (s.selectedId !== null && s.hiddenIds.has(s.selectedId)) {
    s.selectedId = following(s, s.selectedId);
    s.editing = s.selectedId !== null && s.edits.has(s.selectedId);
  }
  s.shape.render(s);
}

/**
 * Describe one suggestion for a screen reader (its row in the Shapes list).
 * @param {Object} s - the state of the review.
 * @param {string} id - the suggestion.
 * @returns {string} the sentence, or "" when it is not on the image.
 */
export function describeOne(s, id) {
  const item = s.items.find((entry) => entry.id === id);
  return item ? s.shape.describe(s, item) : "";
}
