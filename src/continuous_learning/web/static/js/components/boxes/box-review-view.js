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
import { levelText, suggestionChip } from "../provenance-chip.js";
import { say } from "./box-review-answers.js";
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
 * Place an element over a relative box.
 * @param {HTMLElement} node - the element.
 * @param {number[]} bbox - `[x, y, w, h]`.
 */
function place(node, [x, y, w, h]) {
  node.style.left = `${x * 100}%`;
  node.style.top = `${y * 100}%`;
  node.style.width = `${w * 100}%`;
  node.style.height = `${h * 100}%`;
}

/**
 * Build the dashed outline of a box: a white line, a black line and the dashed line of the level between them.
 * @returns {SVGElement} the outline.
 */
function outline() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", "sg-line");
  svg.setAttribute("aria-hidden", "true");
  for (const part of ["white", "black", "dash"]) {
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("class", `sg-${part}`);
    rect.setAttribute("width", "100%");
    rect.setAttribute("height", "100%");
    svg.append(rect);
  }
  return svg;
}

/**
 * Build the element of one suggested box.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion.
 * @returns {HTMLElement} the box with its outline, tag and (when selected) handles.
 */
function node(s, item) {
  const named = s.classOf(classIdOf(s, item));
  const selected = item.id === s.selectedId;
  const box = el(
    "div",
    {
      class: `sg-box is-${item.level}${selected ? " is-selected" : ""}${item.pending ? " is-pending" : ""}${s.edits.has(item.id) ? " is-edited" : ""}${item.id === s.hoverId ? " is-hovered" : ""}${s.isolatedClass !== null && classIdOf(s, item) !== s.isolatedClass ? " is-apart" : ""}`,
      "data-sg": item.id,
      role: "img",
      "aria-label": describe(s, item),
      title: describe(s, item),
    },
    outline(),
    el("span", { class: "sg-tag" }, suggestionChip(named ?? null, item.level)),
    el("span", { class: "sg-tick", style: `--c: ${named?.color ?? "var(--suggest-on-canvas)"}`, "aria-hidden": "true" }),
  );
  place(box, boxOf(s, item));
  if (selected && !item.pending) {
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

/**
 * Make a suggestion the selected one. A box the person moved or reclassified keeps that change (it waits for an
 * answer), and selecting it again goes back to its Correct state.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {string|null} id - its id, or null.
 * @param {boolean} [say=false] - true to say it through the live strip (walking with the keyboard).
 */
export function select(s, id, say = false) {
  s.editing = id !== null && s.edits.has(id);
  s.selectedId = id;
  s.hoverId = null;  // which box the pointer would take changed with the selection
  render(s);
  const item = s.items.find((entry) => entry.id === id);
  if (say && item) {
    s.announce(describe(s, item));
  }
}
