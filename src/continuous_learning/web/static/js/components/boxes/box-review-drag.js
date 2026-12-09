/**
 * The pointer on the suggested boxes: press, drag (move or resize a box before answering it), drop and hover.
 * @module components/boxes/box-review-drag
 */

import { clampBox, resizeBox } from "./box-geometry.js";
import { boxesUnder, clickTarget, pressTarget } from "../box-pick.js";
import { CLICK_PX, boxOf, classIdOf, minH, minW, onScreen } from "./box-review-state.js";
import { paintHover, render, restyle, select } from "./box-review-view.js";

/**
 * Listen to the pointer on the layer of the suggestions: a press selects and drags, a double click never zooms, the
 * pointer over a box hovers it.
 * @param {Object} s - the state of the review (`createReviewState`).
 */
export function wireSurface(s) {
  s.onDrag = (event) => dragged(s, event);
  s.onDrop = () => drop(s);
  s.surface.addEventListener("pointerdown", (event) => onPress(s, event));
  s.surface.addEventListener("dblclick", (event) => event.stopPropagation());  // a double click never zooms
  s.surface.addEventListener("pointermove", (event) => onMove(s, event));
  s.surface.addEventListener("pointerleave", () => onLeave(s));
}

/**
 * Convert a pointer position into relative image coordinates.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {PointerEvent} event - the event.
 * @returns {{x: number, y: number}} the point.
 */
function toImage(s, event) {
  const rect = s.surface.getBoundingClientRect();
  return { x: (event.clientX - rect.left) / rect.width, y: (event.clientY - rect.top) / rect.height };
}

/**
 * Put a new geometry on the selected suggestion (it is not sent until the person accepts).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {Object} item - the suggestion.
 * @param {number[]} bbox - the box now.
 */
export function setBox(s, item, bbox) {
  s.edits.set(item.id, { class_id: classIdOf(s, item), bbox });
  restyle(s, item);
}

/**
 * Finish a drag: leave the box where it is and enter the Correct state. A click (no move) on a box that was
 * already selected goes on to the next box under the pointer, so repeated clicks reach every overlapping box.
 * @param {Object} s - the state of the review (`createReviewState`).
 */
function drop(s) {
  window.removeEventListener("pointermove", s.onDrag);
  window.removeEventListener("pointerup", s.onDrop);
  window.removeEventListener("pointercancel", s.onDrop);
  const was = s.gesture;
  s.gesture = null;
  if (!was) {
    return;
  }
  if (!was.moved) {
    const next = was.handle ? was.item.id : clickTarget(was.under, was.before) ?? was.item.id;
    if (next !== s.selectedId) {
      select(s, next, true);
      s.onPick(next);
    }
    return;
  }
  s.editing = true;
  render(s);
}

/**
 * Follow the pointer of a drag (a move of the whole box, or a handle).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {PointerEvent} event - the event.
 */
function dragged(s, event) {
  if (!s.gesture) {
    return;
  }
  if (!s.gesture.moved && Math.hypot(event.clientX - s.gesture.startX, event.clientY - s.gesture.startY) < CLICK_PX) {
    return;
  }
  s.gesture.moved = true;
  const at = toImage(s, event);
  const dx = at.x - s.gesture.start.x;
  const dy = at.y - s.gesture.start.y;
  const [x, y, w, h] = s.gesture.origin;
  setBox(s, s.gesture.item, s.gesture.handle ? resizeBox(s.gesture.origin, s.gesture.handle, dx, dy, minW(s), minH(s)) : clampBox([x + dx, y + dy, w, h], minW(s), minH(s)));
}

/**
 * Start a press on a suggestion: select it and begin a drag (a move of the box, or a handle).
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {PointerEvent} event - the event.
 */
function onPress(s, event) {
  const target = event.target instanceof Element ? event.target : null;
  const box = target?.closest("[data-sg]");
  if (event.button !== 0 || !box || (event.pointerType === "touch" && !event.isPrimary)) {
    return;
  }
  const at = toImage(s, event);
  const handle = target.closest("[data-handle]")?.dataset.handle ?? null;
  // a handle belongs to the selected box; elsewhere the box is found by geometry, not by the element on top
  const under = boxesUnder(onScreen(s), at);
  const id = handle ? box.dataset.sg : pressTarget(under, s.selectedId);
  const item = s.items.find((entry) => entry.id === id);
  if (!item || item.pending) {
    return;
  }
  event.stopPropagation();  // the canvas does not pan under a suggestion
  const before = s.selectedId;
  if (item.id !== s.selectedId) {
    select(s, item.id, true);
    s.onPick(item.id);
  }
  s.gesture = { item, handle, under, before, start: at, startX: event.clientX, startY: event.clientY, origin: [...boxOf(s, item)], moved: false };
  window.addEventListener("pointermove", s.onDrag);
  window.addEventListener("pointerup", s.onDrop);
  window.addEventListener("pointercancel", s.onDrop);
}

/**
 * Mark the suggestion under the pointer as hovered, when no drag runs.
 * @param {Object} s - the state of the review (`createReviewState`).
 * @param {PointerEvent} event - the event.
 */
function onMove(s, event) {
  if (s.gesture || event.pointerType === "touch") {
    return;
  }
  const over = event.target instanceof Element && event.target.closest("[data-sg]");
  const id = over ? pressTarget(boxesUnder(onScreen(s), toImage(s, event)), s.selectedId) : null;
  if (id !== s.hoverId) {
    s.hoverId = id;
    paintHover(s);
    s.onHover(id);
  }
}

/**
 * Clear the hover when the pointer leaves the layer.
 * @param {Object} s - the state of the review (`createReviewState`).
 */
function onLeave(s) {
  if (s.hoverId !== null && !s.gesture) {
    s.hoverId = null;
    paintHover(s);
    s.onHover(null);
  }
}
