/**
 * The callbacks the widgets of the box Label screen call (the filter bar, the editor, the review, the rail, Draw mode,
 * the Shapes list and the scope). Each one reads the state of the screen and does one thing.
 * @module components/boxes/box-hooks
 */

import { sectionHref } from "../../shell/current-project.js";
import { ALL, withClassIds } from "../../shell/image-filter.js";
import { writeSetting } from "../../shell/store.js";
import { showToast } from "../../shell/toast.js";
import { checkScopeChanged, isChecking } from "../label/label-check.js";
import { formatScope } from "../label/label-scope.js";
import { SEGMENTS } from "../review/review-filter.js";
import { UNDO_TOAST_MS } from "../label/label-config.js";
import { rejectSuggestion, selectShape } from "./box-answers.js";
import { refreshSummary } from "./box-data.js";
import { setTool } from "./box-nav.js";
import { goTo, paintCurrent, paintShapes, paintThreshold } from "./box-paint.js";
import { DRAW_HINT } from "./box-state.js";

/**
 * The filter bar changed: show the images of the new filter and read the counts again.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object} next - the new filter.
 */
export function filterChanged(s, next) {
  s.filter = next;
  s.classIds = next.classIds ?? [];
  if (!SEGMENTS.includes(s.filter.kind) && s.filter.kind !== "status") {
    s.reviewFilter.set({ segment: null, level: null });
  }
  if (isChecking(s)) {
    checkScopeChanged(s);  // "Check labels" walks the classes chosen now, counted from 0
  }
  s.queue.reload(s.filter);
  refreshSummary(s);  // the counts of the segments are of the classes chosen
}

/**
 * "Show everything" of the review filter: every image, with the classes chosen.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function showEverything(s) {
  s.filter = withClassIds(ALL, s.classIds);
  s.reviewFilter.set({ segment: null, level: null });
  s.filters.set(s.filter);
  s.queue.reload(s.filter);
}

/**
 * A swipe on the canvas: another image, never while drawing (a slip of the finger).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {number} step - 1 or -1.
 */
export function swipeImage(s, step) {
  if (!s.draw.isOpen()) {
    s.queue.move(step);
  }
}

/**
 * Give the shortcut digit of a class (1 to 9).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} id - the class id.
 * @returns {number|null} the digit, or null for the tenth class and later.
 */
export function digitOf(s, id) {
  const place = s.classes.findIndex((item) => item.id === id);
  return place >= 0 && place < 9 ? place + 1 : null;
}

/**
 * The editor selected a box, several or none: draw the Shapes tab and the strip.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string|null} id - the box id when it is the only one selected, else null.
 * @param {string[]} [ids] - every selected box.
 */
export function selectBox(s, id, ids = id === null ? [] : [id]) {
  s.selectedId = id;
  s.selectedIds = ids;
  paintShapes(s);
  paintCurrent(s);
}

/**
 * The threshold moved: show the suggestions it keeps.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {number} value - the cutoff.
 */
export function thresholdChanged(s, value) {
  s.review.setThreshold(value);
  paintCurrent(s);
}

/**
 * The suggestions on screen changed: draw the strip, the bar of the threshold and the Shapes tab.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function reviewChanged(s) {
  paintCurrent(s);
  paintThreshold(s);
  s.editor.refreshSegment?.();
  if (s.panelReady) {
    paintShapes(s);
  }
}

/**
 * The review read the suggestions of a version: offer a newer one with Show.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {number|null} model - the version.
 */
export function modelSeen(s, model) {
  if (model !== null && model !== s.loadedModel) {
    s.reviewFilter.setNewer(model);
  }
}

/**
 * A suggestion was picked: the strip and Delete go to it, not to a box.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function pickedSuggestion(s) {
  if (s.editor.selectedIds().length > 0) {
    s.editor.select(null);
  }
}

/**
 * The image adjustments changed: apply them to the canvas and mark the tool.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object|null} values - the adjustments, or null for none.
 */
export function tuneChanged(s, values) {
  s.canvas.setTune(values);
  s.rail.setMarked("tune", values !== null);
}

/**
 * Draw mode opened: take the first tool and give the hint of the two taps once.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function openDraw(s) {
  s.toolBeforeDraw = s.editor.tool();
  setTool(s, s.firstTool);
  if (s.draw.hint()) {
    showToast(s.say("ui.draw.two_taps"), { timeout: UNDO_TOAST_MS, group: DRAW_HINT });
  }
}

/**
 * Draw mode closed: give back the tool it took.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function closeDraw(s) {
  setTool(s, s.toolBeforeDraw);
  s.editor.setPeek(false);
}

/**
 * Copy the selected box (Draw mode).
 * @param {Object} s - the state of the screen (`createState`).
 */
export function duplicateSelected(s) {
  const box = s.editor.selected();
  if (box) {
    s.editor.duplicate(box.id);
  }
}

/**
 * A row of the Shapes tab was clicked: select its box or suggestion and give the focus back to the image.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} id - the id of the box or of the suggestion.
 * @param {boolean} guess - true for a suggestion.
 * @param {"toggle"|"range"|null} [extend] - Ctrl and a click add the box to the selection (or take it out), Shift
 *   and a click add every box from the selected one to it.
 */
export function selectRow(s, id, guess, extend = null) {
  selectShape(s, id, guess, extend);
  s.canvas.element.focus({ preventScroll: true });
}

/**
 * A row of the Shapes tab is hovered: highlight its shape on the image.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string|null} id - the id, or null when the pointer left.
 * @param {boolean} guess - true for a suggestion.
 */
export function hoverRow(s, id, guess) {
  s.editor.setHover(guess ? null : id);
  s.review.setHover(guess ? id : null);
}

/**
 * Delete a row of the Shapes tab: a box is deleted, a suggestion is rejected.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} id - the id.
 * @param {boolean} guess - true for a suggestion.
 */
export function deleteRow(s, id, guess) {
  if (guess) {
    rejectSuggestion(s, id);
  } else {
    s.editor.deleteBox(id);
  }
}

/**
 * The eyes of the Shapes tab changed which shapes are drawn.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Set<string>} hidden - the ids of the boxes hidden.
 * @param {string|null} isolated - the class shown alone, or null.
 * @param {Set<string>} guesses - the ids of the suggestions hidden.
 */
export function rowsVisibility(s, hidden, isolated, guesses) {
  s.editor?.setVisibility(hidden, isolated);
  s.review?.setHidden(guesses, isolated);
}

/**
 * The eye of the list header hides or shows every shape.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {boolean} on - true to hide.
 */
export function hideAll(s, on) {
  s.editor?.setPeek(on);
  s.review?.setPeek(on);
  s.errorLayer.setPeek(on);
}

/**
 * The Task or Job select of the header changed: remember it and open that scope.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {{task: number|null, job: number|null}} next - the new scope.
 */
export function scopeChanged(s, next) {
  writeSetting(s.scopeMemory, formatScope(next));
  goTo(sectionHref("label", next.task, next.job));
}
