/**
 * Review of the masks and regions a segmentation model suggested on the Label screen (docs/UX.md 4.1, issue #766).
 *
 * It has the same face as the review of suggested boxes (`boxes/box-review.js`), so the screen drives both the same way. A
 * suggestion is a guess, never a label: its pixels are drawn in the `suggestions` layer as a translucent fill in the
 * colour of its class, inside a dashed outline (long dash Likely, short dash Uncertain) with a neutral tag that names
 * the class and the level in words. Only an answer of the person turns it into a label: Accept (A or Enter), Reject
 * (X) or Correct (E, then a digit for another class, then Accept: `corrected`). Tab walks the suggestions, Uncertain
 * first. A region is one unit: accepting it makes one mask per connected part. The answers are drawn at once and sent
 * one at a time per image; a failure puts the suggestion back with a Retry, a newer version (409
 * `suggestion_changed`) or another tab (409 `label_conflict`) reads the image again. One toast per answer offers Undo,
 * and Ctrl+Z takes the last answer of the image back with the route of the server.
 *
 * In Correct the person can also paint and erase the pixels of the suggestion (`mask-fix.js`): the answer then carries
 * the edited pixels as a PNG of the size of the image and the object is saved as `corrected`; Esc gives the pixels back
 * as the model made them, and Ctrl+Z takes the strokes back one by one before the answer.
 *
 * The slider and the level toggles only filter, and only when the version gives real scores (`provides_scores`):
 * a filtered suggestion is not drawn, not walked and not answered by the keys, but it stays in the label file.
 * "Accept Likely in this image" answers the Likely suggestions that are shown, as `accepted_batch`, in one request and
 * one undo.
 * @module components/shapes/mask-review
 */

import { reviewAnswerApi, reviewEditApi, reviewViewApi } from "./review-api.js";
import { buildReview } from "./review-build.js";
import { KIND_WORDS } from "./review-config.js";
import { listenReview } from "./review-pointer.js";
import { MASK_SHAPE } from "./review-actions.js";
import { createState } from "./review-state.js";

/**
 * Create the review of suggested masks and regions.
 * @param {Object} options - how it works.
 * @param {HTMLElement} options.host - the `suggestions` layer of the canvas.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type (of polygons and masks).
 * @param {Object} options.session - the session of the label (its state, flush and adopt).
 * @param {Function} options.classOf - gives the class of an id.
 * @param {Function} options.imageId - gives the id of the image on screen.
 * @param {Function} options.onChange - called after every drawing.
 * @param {Function} options.onSaved - called with the image and the state the server keeps after an answer.
 * @param {Function} options.onChanged - called with the new model number when a newer version replaced the suggestions.
 * @param {Function} options.announce - says a sentence through the live region.
 * @param {Set<string>} [options.levels] - the levels shown at the start (both by default).
 * @param {Function} [options.onPick] - called when a click selects a suggestion.
 * @param {Function} [options.onHover] - called with the suggestion under the pointer.
 * @returns {Object} the review, with the same methods as `createBoxReview`.
 */
export function createMaskReview(options) {
  const s = createState(options);
  s.shape = MASK_SHAPE;
  buildReview(s);
  listenReview(s);
  return { ...reviewViewApi(s), ...reviewAnswerApi(s), ...reviewEditApi(s) };
}

export { KIND_WORDS } from "./review-config.js";
