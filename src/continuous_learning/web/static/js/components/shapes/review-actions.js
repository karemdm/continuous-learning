/**
 * What the review of suggested masks and regions gives the shared review (`review/review-answers.js`): the list of
 * the answer of the API, the drawing and the fills, the answer built from a repainted or reclassified suggestion, the
 * check of a repaint that left nothing usable and the keys of the texts.
 * @module components/shapes/review-actions
 */

import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { anySet, onlyCrumb, rescaleSet, rgbaOfSet } from "./mask-fix-pixels.js";
import { classIdOf, reachable, waiting } from "./review-derived.js";
import { describe, loadFill, render } from "./review-draw.js";

/**
 * Write the pixels of a suggestion as a PNG of the size of the image, in base64 (white where set).
 * @param {Object} s - the state of the editor.
 * @param {Object} item - the suggestion, with its pixels read.
 * @returns {string} the PNG without the `data:` prefix.
 */
function pngOf(s, item) {
  const full = s.size.width > 1 ? s.size : item.setSize;
  const canvas = document.createElement("canvas");
  canvas.width = full.width;
  canvas.height = full.height;
  const pixels = rgbaOfSet(rescaleSet(item.set, item.setSize, full));
  canvas.getContext("2d").putImageData(new ImageData(pixels, full.width, full.height), 0, 0);
  return canvas.toDataURL("image/png").split(",")[1];
}

/**
 * Build the answer of the server for one suggestion from what the person did to it.
 * @param {Object} s - the state of the editor.
 * @param {Object} item - the suggestion.
 * @param {boolean} reject - true for Reject.
 * @returns {Object} `{id, action, class_id?, png?}`.
 */
function operation(s, item, reject) {
  if (reject) {
    return { id: item.id, action: "reject" };
  }
  const changedClass = s.edits.has(item.id) && s.edits.get(item.id) !== item.class_id;
  const painted = item.set && s.fix.touched(item);
  if (painted) {
    return { id: item.id, action: "correct", png: pngOf(s, item), ...(changedClass ? { class_id: s.edits.get(item.id) } : {}) };
  }
  return changedClass ? { id: item.id, action: "correct", class_id: s.edits.get(item.id) } : { id: item.id, action: "accept" };
}

/**
 * Tell whether an Accept cannot go: the person repainted the suggestion to nothing or to a crumb (and say why).
 * @param {Object} s - the state of the editor.
 * @param {Object} item - the suggestion.
 * @param {boolean} reject - true for Reject (always goes).
 * @returns {boolean} true when the answer is refused.
 */
function refuse(s, item, reject) {
  if (!reject && item.set && s.fix.touched(item) && (!anySet(item.set) || onlyCrumb(item.set, item.original))) {
    showToast(t(anySet(item.set) ? "ui.maskreview.fix.crumb" : "ui.maskreview.fix.empty"), { kind: "warn" });
    return true;
  }
  return false;
}

/**
 * Start reading the pixels of every suggestion of the image (each fill is drawn when it is ready).
 * @param {Object} s - the state of the editor.
 * @param {string} id - the image.
 */
function afterShow(s, id) {
  for (const item of s.items) {
    loadFill(s, id, item);
  }
}

/** The adapter of masks and regions for the shared review (`s.shape`). */
export const MASK_SHAPE = Object.freeze({
  key: "masks",
  render,
  describe,
  waiting,
  reachable,
  classIdOf,
  operation,
  refuse,
  afterShow,
  notice: {},
  words: {
    accepted: "ui.maskreview.accepted",
    rejected: "ui.maskreview.rejected",
    corrected: "ui.maskreview.corrected",
    next: "ui.maskreview.next",
    changed: "ui.maskreview.changed",
    conflict: "ui.maskreview.conflict",
    acceptedAll: "ui.maskreview.accepted_all",
    acceptedAllDone: "ui.maskreview.accepted_all.done",
  },
});
