/**
 * What the review of suggested boxes gives the shared review (`review/review-answers.js`): the list of the answer of
 * the API, the drawing, the answer built from a moved or reclassified box and the keys of the texts.
 * @module components/boxes/box-review-answers
 */

import { classIdOf, reachable, sameBox, waiting } from "./box-review-state.js";
import { describe, render } from "./box-review-view.js";

/**
 * Build the answer of the server for one suggestion from what the person did to it.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion.
 * @param {boolean} reject - true for Reject.
 * @returns {Object} `{id, action, class_id?, bbox?}`.
 */
function operation(s, item, reject) {
  if (reject) {
    return { id: item.id, action: "reject" };
  }
  const edit = s.edits.get(item.id);
  const changedClass = edit && edit.class_id !== item.class_id;
  const moved = edit && !sameBox(edit.bbox, item.bbox);
  return {
    id: item.id,
    action: changedClass ? "correct" : "accept",
    ...(changedClass ? { class_id: edit.class_id } : {}),
    ...(moved ? { bbox: edit.bbox } : {}),
  };
}

/** The adapter of boxes for the shared review (`s.shape`). */
export const BOX_SHAPE = Object.freeze({
  key: "boxes",
  render,
  describe,
  waiting,
  reachable,
  classIdOf,
  operation,
  notice: { group: "review-notice" },
  words: {
    accepted: "ui.review.accepted",
    rejected: "ui.review.rejected",
    corrected: "ui.boxreview.corrected",
    next: "ui.boxreview.next",
    changed: "ui.boxreview.changed",
    conflict: "ui.boxreview.conflict",
    acceptedAll: "ui.boxreview.accepted_all",
    acceptedAllDone: "ui.boxreview.accepted_all.done",
  },
});
