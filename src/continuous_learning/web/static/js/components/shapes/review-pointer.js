/**
 * The pointer on the surface of a review.
 * @module components/shapes/review-pointer
 */

import { boxesUnder, clickTarget, pressTarget } from "../box-pick.js";
import { select } from "./review-actions.js";
import { reachable } from "./review-derived.js";
import { paintHover } from "./review-draw.js";

/**
 * Convert a pointer position into relative image coordinates.
 * @param {Object} s - the state of the editor.
 * @param {PointerEvent} event - the event.
 * @returns {{x: number, y: number}} the point.
 */
function toImage(s, event) {
  const rect = s.surface.getBoundingClientRect();
  return { x: (event.clientX - rect.left) / rect.width, y: (event.clientY - rect.top) / rect.height };
}

/**
 * Give the suggestions whose pixels hold a point, the smallest first.
 * @param {Object} s - the state of the editor.
 * @param {{x: number, y: number}} point - the point, relative to the image.
 * @returns {string[]} their ids.
 */
function under(s, point) {
  const inside = boxesUnder(reachable(s).map((item) => ({ id: item.id, bbox: item.bbox })), point);
  return inside.filter((id) => {
    const item = s.items.find((entry) => entry.id === id);
    if (!item?.set) {
      return true;  // the pixels are still being read: the box decides
    }
    const column = Math.min(item.setSize.width - 1, Math.floor(point.x * item.setSize.width));
    const row = Math.min(item.setSize.height - 1, Math.floor(point.y * item.setSize.height));
    return item.set[row * item.setSize.width + column] === 1;
  }).sort((first, second) => (s.items.find((entry) => entry.id === first)?.area ?? 0) - (s.items.find((entry) => entry.id === second)?.area ?? 0));
}

/**
 * Pick the suggestion a click took and tell the screen (shared by `hasAt` and `pickAt`).
 * @param {Object} s - the state of the editor.
 * @param {{x: number, y: number}} point - the point, relative to the image.
 * @returns {string[]} the ids under it.
 */
export function heldAt(s, point) {
  return under(s, point);
}

/**
 * Press on a suggestion: select it (a click on the selected one goes to the next suggestion under the pointer).
 * @param {Object} s - the state of the review.
 * @param {PointerEvent} event - the press.
 */
function onPointerDown(s, event) {
  const target = event.target instanceof Element ? event.target : null;
  if (event.button !== 0 || !target?.closest("[data-sg]") || (event.pointerType === "touch" && !event.isPrimary)) {
    return;
  }
  const held = under(s, toImage(s, event));
  const id = pressTarget(held, s.selectedId);
  const item = s.items.find((entry) => entry.id === id);
  if (!item || item.pending) {
    return;
  }
  event.stopPropagation();  // the canvas does not pan under a suggestion
  const next = id === s.selectedId ? clickTarget(held, s.selectedId) ?? id : id;
  select(s, next, true);
  s.onPick(next);
}

/**
 * Move over the suggestions: the one under the pointer is highlighted.
 * @param {Object} s - the state of the review.
 * @param {PointerEvent} event - the move.
 */
function onPointerMove(s, event) {
  if (event.pointerType === "touch") {
    return;
  }
  const over = event.target instanceof Element && event.target.closest("[data-sg]");
  const id = over ? pressTarget(under(s, toImage(s, event)), s.selectedId) : null;
  if (id !== s.hoverId) {
    s.hoverId = id;
    paintHover(s);
    s.onHover(id);
  }
}

/**
 * Leave the surface: the highlight goes.
 * @param {Object} s - the state of the review.
 */
function onPointerLeave(s) {
  if (s.hoverId !== null) {
    s.hoverId = null;
    paintHover(s);
    s.onHover(null);
  }
}

/**
 * Listen to the pointer on the surface of the review.
 * @param {Object} s - the state of the review.
 */
export function listenReview(s) {
  s.surface.addEventListener("pointerdown", (event) => onPointerDown(s, event));
  s.surface.addEventListener("dblclick", (event) => event.stopPropagation());
  s.surface.addEventListener("pointermove", (event) => onPointerMove(s, event));
  s.surface.addEventListener("pointerleave", () => onPointerLeave(s));
}
