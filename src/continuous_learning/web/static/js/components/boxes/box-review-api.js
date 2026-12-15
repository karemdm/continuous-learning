/**
 * The calls the screen makes on the review of suggested boxes (open, walk, accept, reject, correct, the threshold, the Shapes list, Undo): functions over the state of the review, gathered in `REVIEW_API` and bound to one state by `createBoxReview`.
 * @module components/boxes/box-review-api
 */

import { clampBox, cycleIndex, resizeBox } from "./box-geometry.js";
import { boxesUnder, clickTarget } from "../box-pick.js";
import { keepChipsInside } from "../chip-fit.js";
import { acceptAll, acceptable, answer, following, open, refresh, select, undo } from "../review/review-answers.js";
import { setBox } from "./box-review-drag.js";
import { boxOf, classIdOf, minH, minW, onScreen, reachable, shown, waiting } from "./box-review-state.js";
import { describe, paintHover, render } from "./box-review-view.js";

/**
 * Tell whether a suggestion that waits for an answer is drawn under a point (the Box tool asks before a click begins
 * a box, issue #646).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {{x: number, y: number}} point - the point, relative to the image.
 * @returns {boolean} true when one is.
 */
function hasAt(s, point) {
  return boxesUnder(onScreen(s), point).length > 0;
}

/**
 * Select the suggestion a click at a point takes (the Box tool, issue #646): the smallest one there, and a repeated
 * click goes on to the next one under the pointer, as with the Select tool.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {{x: number, y: number}} point - the point, relative to the image.
 */
function pickAt(s, point) {
  const next = clickTarget(boxesUnder(onScreen(s), point), s.selectedId);
  if (next === null) {
    return;
  }
  if (next !== s.selectedId) {
    select(s, next, true);
  }
  s.onPick(next);  // a box of the person gives up the selection
}

/**
 * Drop every suggestion read so far (a newer version was chosen to be shown).
 * @param {Object} s - the state of the review (`createReviewState`).
 */
function forgetAll(s) {
  s.reader.clear();
}

/**
 * Show the suggestions of an image kept to measure (they stay hidden until the person asks).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 * @returns {Promise<void>} resolves when they are drawn.
 */
function reveal(s, id) {
  s.revealed.add(id);
  return open(s, id);
}

/**
 * Tell whether the suggestions of an image kept to measure were asked for.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 * @returns {boolean} true when they were.
 */
function wasRevealed(s, id) {
  return s.revealed.has(id);
}

/**
 * Read the suggestions of an image a moment before it is shown.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 */
function prefetch(s, id) {
  s.reader.load(id);
}

/**
 * Draw nothing (no image, or the person left the screen).
 * @param {Object} s - the state of the review (`createReviewState`).
 */
function clear(s) {
  s.found = null;
  s.items = [];
  s.edits.clear();
  s.editing = false;
  s.selectedId = null;
  render(s);
}

/**
 * Tell the review the size of the image on screen, in pixels (the readouts and the arrow keys use it).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {number} width - the width.
 * @param {number} height - the height.
 */
function setImage(s, width, height) {
  s.size = { width, height };
}

/**
 * Keep the lines a constant number of screen pixels.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {number} zoom - the zoom of the canvas (1 is "fit").
 */
function setZoom(s, zoom) {
  s.host.style.setProperty("--zoom", String(zoom));
  keepChipsInside(s.surface, ".sg-tag");
}

/**
 * Hide the suggestions while H is held, or show them again.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {boolean} on - true to hide.
 */
function setPeek(s, on) {
  s.host.classList.toggle("is-peek", on);
}

/**
 * Select the first reachable suggestion when the selected one is no longer shown (after the slider or the levels
 * changed), and draw again.
 * @param {Object} s - the state of the review (`createReviewState`).
 */
function reselect(s) {
  if (!reachable(s).some((entry) => entry.id === s.selectedId)) {
    s.editing = false;
    s.selectedId = reachable(s)[0]?.id ?? null;
  }
  render(s);
}

/**
 * Hide the suggestions whose score is under a threshold (the slider); the others keep their place.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {number} value - the score from which a suggestion is shown (0 shows all).
 */
function setThreshold(s, value) {
  s.threshold = value;
  reselect(s);
}

/**
 * Show only the suggestions of some levels (the toggles of the bar); the others stay stored and come back.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Set<string>} next - the levels to show (`likely`, `uncertain`).
 */
function setLevels(s, next) {
  s.levels = new Set(next);
  reselect(s);
}

/**
 * Count the suggestions of the image that wait for an answer.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @returns {{shown: number, total: number}} those the slider shows, and all of them.
 */
function tally(s) {
  const waits = s.items.filter((entry) => !entry.pending);
  return { shown: waits.filter((entry) => shown(s, entry)).length, total: waits.length };
}

/**
 * Count the Likely suggestions "Accept all in this image" would answer.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @returns {number} how many.
 */
function acceptableCount(s) {
  return acceptable(s).length;
}

/**
 * Count the suggestions of the image that wait for an answer and are shown.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @returns {number} how many.
 */
function waitingCount(s) {
  return waiting(s).length;
}

/**
 * Give the selected suggestion, when nothing is on its way for it.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @returns {Object|null} the suggestion, or null.
 */
function selectedItem(s) {
  return s.items.find((entry) => entry.id === s.selectedId && !entry.pending) ?? null;
}

/**
 * Give the place of the selected suggestion among those that wait.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @returns {number} the index, or -1 when none is selected.
 */
function selectedIndex(s) {
  return waiting(s).findIndex((entry) => entry.id === s.selectedId);
}

/**
 * Describe a suggestion for the strip.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion.
 * @returns {{name: string, color: string|null, level: string, text: string, classId: string}} what the strip shows.
 */
function look(s, item) {
  const named = s.classOf(classIdOf(s, item));
  return { name: named?.name ?? classIdOf(s, item), color: named?.color ?? null, level: item.level, text: describe(s, item), classId: classIdOf(s, item) };
}

/**
 * Tell whether there is a suggestion the keys answer (one is selected and nothing is on its way).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @returns {boolean} true when there is.
 */
function isActive(s) {
  return s.items.some((entry) => entry.id === s.selectedId && !entry.pending);
}

/**
 * Tell whether the selected suggestion is in the Correct state.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @returns {boolean} true when it is.
 */
function isEditing(s) {
  return s.editing;
}

/**
 * Enter or leave the Correct state of the selected suggestion (leaving drops what was not accepted).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {boolean} on - true to enter.
 */
function setEditing(s, on) {
  if (on && !isActive(s)) {
    return;
  }
  if (!on) {
    s.edits.delete(s.selectedId);
  }
  s.editing = on;
  render(s);
}

/**
 * Select the next or the previous suggestion in review order (Tab), going round at the ends.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {number} step - 1 or -1.
 * @returns {boolean} true when there is a suggestion to select.
 */
function walk(s, step) {
  const rest = reachable(s);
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
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {number} step - 1 or -1.
 * @returns {boolean} true when the walk is at its end in that direction.
 */
function atEdge(s, step) {
  const rest = reachable(s);
  const at = rest.findIndex((entry) => entry.id === s.selectedId);
  return at !== -1 && at === (step > 0 ? rest.length - 1 : 0);
}

/**
 * Accept the selected suggestion (as it is on screen, so a moved or reclassified box is `corrected`).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @returns {boolean} true when there was a suggestion to answer.
 */
function acceptSelected(s) {
  return answer(s, false);
}

/**
 * Reject the selected suggestion.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @returns {boolean} true when there was a suggestion to answer.
 */
function rejectSelected(s) {
  return answer(s, true);
}

/**
 * Reject one suggestion (Delete on its row of the Shapes list).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the suggestion.
 * @returns {boolean} true when it was answered.
 */
function rejectOne(s, id) {
  if (!s.items.some((entry) => entry.id === id && !entry.pending)) {
    return false;
  }
  s.selectedId = id;
  return answer(s, true);
}

/**
 * Give the suggestions the Shapes list shows: those the slider and the levels show, waiting for an answer.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @returns {Array<{id: string, class_id: string, bbox: number[], level: string, edited: boolean}>} one row per
 *   suggestion, in review order, with the class and the box on screen.
 */
function list(s) {
  return waiting(s).map((item) => ({ id: item.id, class_id: classIdOf(s, item), bbox: [...boxOf(s, item)], level: item.level, edited: s.edits.has(item.id) }));
}

/**
 * Hide suggestions (the eye of the Shapes list) and dim those of the other classes.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Set<string>} ids - the suggestions to hide.
 * @param {string|null} classId - the class shown alone, or null.
 */
function setHidden(s, ids, classId) {
  s.hiddenIds = new Set(ids);
  s.isolatedClass = classId;
  if (s.selectedId !== null && s.hiddenIds.has(s.selectedId)) {
    s.selectedId = following(s, s.selectedId);
    s.editing = s.selectedId !== null && s.edits.has(s.selectedId);
  }
  render(s);
}

/**
 * Highlight a suggestion (the Shapes list hovers its row).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string|null} id - the suggestion, or null.
 */
function setHover(s, id) {
  s.hoverId = id;
  paintHover(s);
}

/**
 * Describe one suggestion for a screen reader (its row in the Shapes list).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the suggestion.
 * @returns {string} the sentence, or "" when it is not on the image.
 */
function describeOne(s, id) {
  const item = s.items.find((entry) => entry.id === id);
  return item ? describe(s, item) : "";
}

/**
 * Give the selected suggestion another class before it is accepted (a digit in the Correct state).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} classId - the class.
 */
function setClass(s, classId) {
  const item = selectedItem(s);
  if (item) {
    s.edits.set(item.id, { bbox: boxOf(s, item), class_id: classId });
    s.editing = true;
    render(s);
  }
}

/**
 * Move the selected suggestion by pixels of the image (arrows in the Correct state).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {number} dx - pixels to the right.
 * @param {number} dy - pixels down.
 */
function nudge(s, dx, dy) {
  const item = selectedItem(s);
  if (item) {
    const [x, y, w, h] = boxOf(s, item);
    setBox(s, item, clampBox([x + dx / s.size.width, y + dy / s.size.height, w, h], minW(s), minH(s)));
  }
}

/**
 * Resize the selected suggestion by pixels of the image, from its bottom right corner (Ctrl and arrows).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {number} dx - pixels wider.
 * @param {number} dy - pixels taller.
 */
function resizeBy(s, dx, dy) {
  const item = selectedItem(s);
  if (item) {
    setBox(s, item, resizeBox(boxOf(s, item), "se", dx / s.size.width, dy / s.size.height, minW(s), minH(s)));
  }
}

/**
 * Tell whether the last write of an image was an answer that can be taken back.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 * @returns {boolean} true when it can.
 */
function canUndoImage(s, id) {
  return s.undoable.has(id);
}

/**
 * Forget that the last write of an image was an answer (a person changed its boxes after it).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string} id - the image.
 */
function forgetUndo(s, id) {
  s.undoable.delete(id);
}

/**
 * The functions that make the object `createBoxReview` returns: each takes the state of the review first (the object
 * binds it), and the keys are the names the screen calls.
 */
export const REVIEW_API = {
  open,
  hasAt,
  pickAt,
  forgetAll,
  reveal,
  revealed: wasRevealed,
  prefetch,
  clear,
  setImage,
  setZoom,
  setPeek,
  setThreshold,
  setLevels,
  tally,
  acceptable: acceptableCount,
  acceptAll,
  count: waitingCount,
  selected: selectedItem,
  index: selectedIndex,
  look,
  active: isActive,
  editing: isEditing,
  setEditing,
  walk,
  atEdge,
  select,
  accept: acceptSelected,
  reject: rejectSelected,
  rejectOne,
  list,
  setHidden,
  setHover,
  describeOne,
  setClass,
  nudge,
  resizeBy,
  undo,
  canUndo: canUndoImage,
  forgetUndo,
  redraw: render,
  refresh,
};
