/**
 * The surface of a review, its reader of suggestions and the brush of Correct.
 * @module components/shapes/review-build
 */

import { el } from "../../shell/dom.js";
import { typePath } from "../../shell/types.js";
import { createSuggestions } from "../label/label-suggestion.js";
import { createMaskFix } from "./mask-fix.js";
import { classIdOf } from "./review-derived.js";
import { fillOf, render } from "./review-draw.js";

/**
 * Build the surface over the image, the reader of the suggestions and the brush of Correct.
 * @param {Object} s - the state of the review.
 */
export function buildReview(s) {
  s.base = typePath(s.projectId, s.type);
  s.reader = createSuggestions({ projectId: s.projectId, type: s.type });
  s.surface = el("div", { class: "sg-surface" });
  s.host.append(s.surface);
  s.fix = createMaskFix({
    target: () => (s.editing ? s.items.find((item) => item.id === s.selectedId && !item.pending && item.set) ?? null : null),
    image: () => s.size,
    onEdit: (item, done) => editFix(s, item, done),
    onTool: () => render(s),
  });
}

/**
 * The brush of Correct changed the pixels of a suggestion: remember the class it had and draw it again.
 * @param {Object} s - the state of the review.
 * @param {Object} item - the suggestion.
 * @param {boolean} done - true when the stroke ended.
 */
function editFix(s, item, done) {
  if (!s.edits.has(item.id)) {
    s.edits.set(item.id, classIdOf(s, item));
  }
  item.fillKey = null;
  if (done) {
    render(s);
  } else {
    fillOf(s, item);
  }
}
