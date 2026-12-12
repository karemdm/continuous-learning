/**
 * The mark of the state of an image of boxes on a thumbnail (Data grid and Label queue): In progress is a half-filled
 * circle, Complete a check and No object an empty circle; To label has none. The icon never stands alone: the
 * tooltip and the accessible text of a thumbnail of Data say the state, what it means and the number of boxes
 * (`stateHint`: "“No object”: Complete, with no object. No boxes.").
 * @module components/status-mark
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { boxStatus } from "../shell/image-filter.js";

const ICONS = { in_progress: "status_progress", complete: "check", no_object: "status_none" };

/**
 * Give the state of an image of a list of a type of boxes.
 * @param {{boxes?: number, complete?: boolean, absent?: number}} image - the image as the list gives it.
 * @returns {string} `to_label`, `in_progress`, `complete` or `no_object`.
 */
export function stateOf(image) {
  return boxStatus(image.boxes ?? 0, Boolean(image.complete), image.absent ?? 0);
}

/**
 * Build the icon of a state.
 * @param {string} state - `in_progress`, `complete` or `no_object`.
 * @returns {HTMLElement} the icon, hidden from assistive technology (the text carries the meaning).
 */
export function stateIcon(state) {
  return el("span", { class: `status-icon is-${state}`, "aria-hidden": "true" }, icon(ICONS[state]));
}

/**
 * Say the state of an image in words: the number of boxes and the state.
 * @param {{boxes?: number, complete?: boolean, absent?: number}} image - the image.
 * @param {Function} [say] - translates a text key (`wordsFor` of `shape-words.js` gives the shapes of a segmentation
 *   type instead of boxes).
 * @returns {string} for example "2 boxes, Complete"; "" for an image to label.
 */
export function stateText(image, say = t) {
  const state = stateOf(image);
  return state === "to_label" ? "" : [say("ui.boxes.count", { count: image.boxes ?? 0 }), say(`ui.status.${state}`)].join(", ");
}

/**
 * Explain the mark of an image in words: its state, what the state means and the number of boxes (the tooltip and
 * the accessible text of the mark on a thumbnail of Data).
 * @param {{boxes?: number, complete?: boolean, absent?: number}} image - the image.
 * @param {Function} [say] - translates a text key (`wordsFor` of `shape-words.js` for a segmentation type).
 * @returns {string} for example "“No object”: Complete, with no object. No boxes."; "" for an image to label.
 */
export function stateHint(image, say = t) {
  const state = stateOf(image);
  if (state === "to_label") {
    return "";
  }
  const count = say("ui.boxes.count", { count: image.boxes ?? 0 });
  return say("ui.status.mark", { state: say(`ui.status.${state}`), hint: say(`ui.status.hint.${state}`), count });
}
