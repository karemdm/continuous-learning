/**
 * Drawing of the suggested boxes in the `suggestions` layer: the outline, the tag, the handles, the selection and the hover.
 * @module components/boxes/box-review-view
 */

import { el } from "../../shell/dom.js";
import { boxPixels, formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { DENSE_FROM } from "../label/label-config.js";
import { CHIP_ROOM, COARSE } from "./box-editor-state.js";
import { handlesFor, place } from "./box-geometry.js";
import { drawOrder } from "./box-pick.js";
import { fitChips } from "../chip-fit.js";
import { levelText } from "../provenance-chip.js";
import { suggestionNode } from "../review/review-view.js";
import { boxOf, classIdOf, visible, waiting } from "./box-review-state.js";

/**
 * Say what a suggested box is, for a screen reader and the tooltip, with the text it was found from.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion (`text` when it was found from a text).
 * @returns {string} for example "Suggestion, Snow, Uncertain, box 2 of 22, 142 by 96 pixels. Not a label yet."
 */
export function describe(s, item) {
  const named = s.classOf(classIdOf(s, item));
  const bbox = boxOf(s, item);
  const said = t("ui.boxreview.describe", {
    name: named ? named.name : classIdOf(s, item),
    level: levelText(item.level),
    index: formatNumber(Math.max(1, waiting(s).indexOf(item) + 1)),
    total: formatNumber(waiting(s).length),
    ...boxPixels(bbox, s.size),
  });
  return item.text ? `${said} ${t("ui.boxreview.describe_text", { text: item.text })}` : said;
}

/**
 * Build the element of one suggested box.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion.
 * @param {DOMRect} rect - the frame of the layer on screen.
 * @returns {HTMLElement} the box with its outline, tag and (when selected) handles (only the corners on a small box).
 */
function node(s, item, rect) {
  const bbox = boxOf(s, item);
  const box = suggestionNode(s, item, "", bbox[1] * rect.height < CHIP_ROOM);
  place(box, bbox);
  if (item.id === s.selectedId && !item.pending) {
    const screenW = bbox[2] * rect.width;
    const screenH = bbox[3] * rect.height;
    box.append(...handlesFor(screenW, screenH, window.matchMedia(COARSE).matches).map((handle) => el("span", { class: "box-handle", "data-handle": handle })));
  }
  return box;
}

/**
 * Draw every suggestion again (the layer holds at most a few hundred boxes) and tell the screen.
 * @param {Object} s - the state of the review (`createReviewState`).
 */
export function render(s) {
  const drawn = drawOrder(s.items.filter((item) => visible(s, item)).map((item) => ({ id: item.id, bbox: boxOf(s, item), item })));
  s.surface.classList.toggle("is-dense", drawn.length >= DENSE_FROM);
  const rect = s.surface.getBoundingClientRect();
  s.surface.replaceChildren(...drawn.map((entry) => node(s, entry.item, rect)));
  fitChips(s.surface, ".sg-tag");
  s.onChange();
}

/**
 * Mark the hovered suggestion on the image without drawing the rest again.
 * @param {Object} s - the state of the review (`createReviewState`).
 */
export function paintHover(s) {
  for (const box of s.surface.children) {
    box.classList.toggle("is-hovered", box.dataset.sg === s.hoverId);
  }
}

/**
 * Restyle the element of one suggestion without drawing the rest (while it is dragged).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion.
 */
export function restyle(s, item) {
  const box = s.surface.querySelector(`[data-sg="${CSS.escape(item.id)}"]`);
  if (box) {
    place(box, boxOf(s, item));
  }
}

