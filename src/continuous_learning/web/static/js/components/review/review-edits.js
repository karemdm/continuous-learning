/**
 * The steps of Correct on suggestions not answered yet: each move, resize or class change keeps what the
 * suggestion was before, so Undo and Redo walk them like the changes of a drawn box. Nothing here is sent; an
 * answer (Accept, Reject, Accept all) or another image ends the steps, and the Undo of the answer takes over.
 *
 * The steps live on the state of the review (`s.steps` and `s.ahead`), next to `s.edits`, the change of each
 * suggestion (a `{bbox, class_id}` for a box, a class for a mask); `s.shape.render` draws the result.
 * @module components/review/review-edits
 */

/** The most steps kept per image. */
const STEPS_MAX = 100;

/**
 * Give what a suggestion is in Correct now, to put back later.
 * @param {Object} s - the state of the review.
 * @param {string} id - the suggestion.
 * @returns {{id: string, had: boolean, edit: *}} its change, or `had: false` when it is as the model gave it.
 */
function snapshot(s, id) {
  return { id, had: s.edits.has(id), edit: s.edits.get(id) };
}

/**
 * Put a suggestion back as a step kept it, select it and draw again.
 * @param {Object} s - the state of the review.
 * @param {{id: string, had: boolean, edit: *}} step - the step.
 */
function apply(s, step) {
  if (step.had) {
    s.edits.set(step.id, step.edit);
  } else {
    s.edits.delete(step.id);
  }
  s.selectedId = step.id;
  s.editing = s.edits.has(step.id);
  s.shape.render(s);
}

/**
 * Tell whether a step can still be walked: its suggestion is on screen and no answer is on its way.
 * @param {Object} s - the state of the review.
 * @param {{id: string}} step - the step.
 * @returns {boolean} true when it can.
 */
function live(s, step) {
  return s.items.some((item) => item.id === step.id && !item.pending);
}

/**
 * Keep what a suggestion is before a change of Correct (call it once per gesture, before the change).
 * A new step drops the steps Redo had.
 * @param {Object} s - the state of the review.
 * @param {string} id - the suggestion about to change.
 */
export function recordEdit(s, id) {
  s.steps = [...(s.steps ?? []), snapshot(s, id)].slice(-STEPS_MAX);
  s.ahead = [];
}

/**
 * Forget every step (an answer was sent, or another image opened).
 * @param {Object} s - the state of the review.
 */
export function forgetEdits(s) {
  s.steps = [];
  s.ahead = [];
}

/**
 * Take one step from a list and put the suggestion back, keeping where it was on the other list.
 * @param {Object} s - the state of the review.
 * @param {string} from - `steps` to undo, `ahead` to redo.
 * @param {string} to - the other list.
 * @returns {boolean} true when a step was walked.
 */
function walkStep(s, from, to) {
  const list = (s[from] ?? []).filter((step) => live(s, step));
  const step = list.pop();
  s[from] = list;
  if (!step) {
    return false;
  }
  s[to] = [...(s[to] ?? []), snapshot(s, step.id)];
  apply(s, step);
  return true;
}

/**
 * Undo the last change of Correct.
 * @param {Object} s - the state of the review.
 * @returns {boolean} true when there was one.
 */
export function undoEdit(s) {
  return walkStep(s, "steps", "ahead");
}

/**
 * Redo the last change of Correct that Undo took back.
 * @param {Object} s - the state of the review.
 * @returns {boolean} true when there was one.
 */
export function redoEdit(s) {
  return walkStep(s, "ahead", "steps");
}

/**
 * Tell whether Undo has a change of Correct to take back.
 * @param {Object} s - the state of the review.
 * @returns {boolean} true when it has.
 */
export function canUndoEdit(s) {
  return (s.steps ?? []).some((step) => live(s, step));
}

/**
 * Tell whether Redo has a change of Correct to put again.
 * @param {Object} s - the state of the review.
 * @returns {boolean} true when it has.
 */
export function canRedoEdit(s) {
  return (s.ahead ?? []).some((step) => live(s, step));
}
