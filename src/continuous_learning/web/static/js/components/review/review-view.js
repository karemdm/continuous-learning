/**
 * The drawing every suggestion shares, whatever its shape: the dashed outline, the place over the image and the
 * element with its tag and its tick. What differs (the box handles, the mask fill) stays with each shape.
 * @module components/review/review-view
 */

import { el } from "../../shell/dom.js";
import { suggestionChip } from "../provenance-chip.js";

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
 * Build the element of one suggestion: its outline, the tag that names the class and the level, and the tick.
 * @param {Object} s - the state of the review (with the adapter of its shape in `s.shape`).
 * @param {Object} item - the suggestion.
 * @param {string} [kind=""] - more classes of the element (for example ` sg-mask`).
 * @param {boolean} [inside=false] - the suggestion touches the top of the image: its tag sits inside it, where the
 *   canvas does not cut it (as the chip of a drawn box).
 * @returns {HTMLElement} the element, not placed yet.
 */
export function suggestionNode(s, item, kind = "", inside = false) {
  const classId = s.shape.classIdOf(s, item);
  const named = s.classOf(classId);
  const text = s.shape.describe(s, item);
  return el(
    "div",
    {
      class: `sg-box${kind} is-${item.level}${item.id === s.selectedId ? " is-selected" : ""}${item.pending ? " is-pending" : ""}${s.edits.has(item.id) ? " is-edited" : ""}${item.id === s.hoverId ? " is-hovered" : ""}${s.isolatedClass !== null && classId !== s.isolatedClass ? " is-apart" : ""}`,
      "data-sg": item.id,
      style: `--c: ${named?.color ?? "var(--suggest-on-canvas)"}`,  // the colour of its class, as in Data and Curation
      role: "img",
      "aria-label": text,
      title: text,
    },
    outline(),
    el("span", { class: inside ? "sg-tag is-inside" : "sg-tag" }, suggestionChip(named ?? null, item.level)),
    el("span", { class: "sg-tick", "aria-hidden": "true" }),
  );
}
