/**
 * Review of the boxes a model suggested on the Label screen of a box type (docs/UX.md 4.1).
 *
 * A suggested box is a guess, never a label: it is drawn in the `suggestions` layer as a dashed outline (long dash
 * Likely, short dash Uncertain) with a neutral tag that names the class and the level in words, so it cannot be taken
 * for a box a person made. Only an answer of the person turns it into a label: Accept (A or Enter), Reject (X), or
 * Correct (E, or a drag, the arrows, Ctrl and the arrows, a digit): the changed box is then accepted as `corrected`
 * in the same write. Tab walks the suggestions, Uncertain first. The answers are drawn at once and sent one at a time
 * per image; a failure puts the box back with a Retry, a newer model (409 `suggestion_changed`) or another tab (409
 * `label_conflict`) reads the image again. One toast per answer offers Undo, and Ctrl+Z takes the last answer of the
 * image back with the route of the server.
 *
 * Overlapping boxes: the smallest box under the pointer takes a press, the selected one keeps it while
 * it is under the pointer (to drag it), and a click that does not move goes on to the next box under the pointer
 * (`box-pick.js`); the boxes are drawn largest first, so a box inside another lies on top. A box the person moved
 * keeps its place when another one is selected: it waits, marked as edited, until it is accepted (as `corrected`)
 * or rejected; Esc in the Correct state puts it back. The Shapes list shows every suggestion that is drawn, selects
 * it, hides it (the eye: not drawn and not clicked, still waiting for an answer) and rejects it (Delete).
 *
 * The threshold (the slider of the screen) only hides: a suggestion whose score is under it is not drawn, not walked
 * and not answered by the keys, but it stays in the label file and comes back when the slider moves down. "Accept all
 * in this image" answers the Likely boxes that are shown, as `accepted_batch` (they stay reviewed but do not teach),
 * in one request and one undo.
 * @module components/boxes/box-review
 */

import { REVIEW_API } from "./box-review-api.js";
import { wireSurface } from "./box-review-drag.js";
import { BOX_SHAPE } from "./box-review-answers.js";
import { createReviewState } from "./box-review-state.js";

/** Do nothing (the default of the callbacks the screen does not give). */
function noop() {}

/**
 * Bind the functions of the review to one state: each call of the returned object gives the state as its first argument.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object<string, Function>} table - functions that take the state first.
 * @returns {Object} the same names, with the state bound.
 */
function bind(s, table) {
  return Object.fromEntries(Object.entries(table).map(([name, fn]) => [name, (...args) => fn(s, ...args)]));
}

/**
 * Create the review of suggested boxes.
 * @param {Object} options - how it works.
 * @param {HTMLElement} options.host - the `suggestions` layer of the canvas.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type (one of boxes).
 * @param {Object} options.session - the box session of the screen (it holds the `rev` of each image).
 * @param {Function} options.classOf - gives the class of an id (`{id, name, color}`), or undefined.
 * @param {Function} options.imageId - gives the id of the image on screen, or null.
 * @param {Function} options.onChange - called when what is drawn or selected changed (the strip repaints).
 * @param {Function} options.onSaved - called with `(imageId, state)` after the server took an answer or an undo.
 * @param {Function} options.onChanged - called with the version (or null) when the server refused an answer because a
 *   newer version replaced the suggestion: nothing was stored, and the screen offers the new version with Show.
 * @param {Function} options.announce - says a sentence through the live strip.
 * @param {Function} [options.onPick] - called with the id of a suggestion the person pressed on the image.
 * @param {Function} [options.onHover] - called with the id of the hovered suggestion, or null.
 * @returns {Object} the review: `open`, `prefetch`, `clear`, `setImage`, `setZoom`, `setPeek`, `setThreshold`, `tally`,
 *   `count`, `selected`, `index`, `active`, `editing`, `setEditing`, `walk`, `select`, `accept`, `reject`,
 *   `rejectOne`, `acceptable`, `acceptAll`, `settled`, `setClass`, `nudge`, `resizeBy`, `look`, `list`, `setHidden`, `setHover`, `describeOne`,
 *   `redraw`, `undo`, `undoEdit`, `redoEdit`, `canUndoEdit`, `canRedoEdit`, `canUndo`, `forgetUndo` and
 *   `refresh`.
 */
export function createBoxReview({ host, projectId, type, session, classOf, imageId, onChange, onSaved, onChanged, announce, onPick = noop, onHover = noop }) {
  const s = createReviewState({ host, projectId, type, session, classOf, imageId, onChange, onSaved, onChanged, announce, onPick, onHover });
  s.shape = BOX_SHAPE;
  host.append(s.surface);
  wireSurface(s);
  return bind(s, REVIEW_API);
}
