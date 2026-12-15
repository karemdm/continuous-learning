/**
 * Drawing of the suggested boxes in the `suggestions` layer: the outline, the tag, the handles, the selection and the hover.
 * @module components/boxes/box-review-view
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { DENSE_FROM } from "../label/label-config.js";
import { HANDLES } from "./box-geometry.js";
import { drawOrder } from "../box-pick.js";
import { keepChipsInside } from "../chip-fit.js";
import { levelText } from "../provenance-chip.js";
import { place, suggestionNode } from "../review/review-view.js";
import { boxOf, classIdOf, visible, waiting } from "./box-review-state.js";

/**
 * Say what a suggested box is, for a screen reader and the tooltip.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion.
 * @returns {string} for example "Suggestion, Snow, Uncertain, box 2 of 22, 142 by 96 pixels. Not a label yet."
 */
export function describe(s, item) {
  const named = s.classOf(classIdOf(s, item));
  const bbox = boxOf(s, item);
  return t("ui.boxreview.describe", {
    name: named ? named.name : classIdOf(s, item),
    level: levelText(item.level),
    index: formatNumber(Math.max(1, waiting(s).indexOf(item) + 1)),
    total: formatNumber(waiting(s).length),
    width: formatNumber(Math.round(bbox[2] * s.size.width)),
    height: formatNumber(Math.round(bbox[3] * s.size.height)),
  });
}

/**
 * Build the element of one suggested box.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion.
 * @returns {HTMLElement} the box with its outline, tag and (when selected) handles.
 */
function node(s, item) {
  const box = suggestionNode(s, item);
  place(box, boxOf(s, item));
  if (item.id === s.selectedId && !item.pending) {
    for (const handle of HANDLES) {
      box.append(el("span", { class: "box-handle", "data-handle": handle }));
    }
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
  s.surface.replaceChildren(...drawn.map((entry) => node(s, entry.item)));
  keepChipsInside(s.surface, ".sg-tag");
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

