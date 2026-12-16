/**
 * The pointer on the surface of the brush: press, move, release, leave and the context menu.
 * @module components/shapes/brush-pointer
 */

import { PEN_MS } from "./brush-config.js";
import { placeRing } from "./brush-ring.js";
import { begin, brushPoint, cancel, extend, fillAt, finish, lineTo } from "./brush-stroke.js";

/**
 * Press: a pen is noted, a finger or button starts a stroke (Shift: added to the selected mask, and a click draws a
 * line from the last stamp; Alt: fill a hole).
 * @param {Object} s - the state of the brush.
 * @param {PointerEvent} event - the press.
 */
function onPointerDown(s, event) {
  if (event.pointerType === "pen") {
    s.penSeenAt = event.timeStamp;
  }
  if (s.tool !== "brush" && s.tool !== "eraser") {
    return;
  }
  s.byKeys = false;
  if (event.pointerType === "touch") {
    if (event.isPrimary) {
      s.fingers.clear();
    }
    s.fingers.add(event.pointerId);
    if (s.fingers.size > 1) {
      cancel(s);  // a second finger pinches or pans: the stroke in progress goes away
      return;
    }
    if (event.timeStamp - s.penSeenAt < PEN_MS) {
      return;  // a pen is near: a finger (a resting palm) does not paint
    }
  }
  const erase = event.button === 2 || event.button === 5;
  if (event.button !== 0 && !erase) {
    return;
  }
  event.stopPropagation();
  const { point, finger } = brushPoint(s, event);
  s.cursor = point;
  s.showRing = true;
  if (event.altKey && s.tool === "brush" && !erase) {
    fillAt(s, point);
    return;
  }
  if (s.stroke !== null) {
    finish(s);
  }
  const mode = erase || s.tool === "eraser" ? "eraser" : "brush";
  const lineFrom = event.shiftKey && s.lastStamp !== null && event.pointerType !== "touch" ? s.lastStamp : null;
  const how = { id: event.pointerId, touch: event.pointerType === "touch", keyboard: false, join: event.shiftKey, lineFrom };
  if (!begin(s, mode, point, how)) {
    return;
  }
  s.surface.setPointerCapture(event.pointerId);
  placeRing(s, finger);
}

/**
 * Move: the ring follows the pointer and a stroke grows.
 * @param {Object} s - the state of the brush.
 * @param {PointerEvent} event - the move.
 */
function onPointerMove(s, event) {
  if (event.pointerType === "pen") {
    s.penSeenAt = event.timeStamp;
  }
  if (s.tool !== "brush" && s.tool !== "eraser") {
    return;
  }
  if (event.pointerType === "touch" && (s.stroke === null || s.stroke.how.id !== event.pointerId)) {
    return;  // a finger does not hover
  }
  const { point, finger } = brushPoint(s, event);
  s.cursor = point;
  s.showRing = true;
  if (s.stroke !== null && s.stroke.how.id === event.pointerId) {
    extend(s, point);
  }
  placeRing(s, finger);
}

/**
 * Release or cancel: the stroke ends (or goes away on a cancel).
 * @param {Object} s - the state of the brush.
 * @param {PointerEvent} event - the release.
 */
function onPointerEnd(s, event) {
  s.fingers.delete(event.pointerId);
  if (s.stroke === null || s.stroke.how.id !== event.pointerId) {
    return;
  }
  if (event.type === "pointercancel") {
    cancel(s);
  } else {
    if (s.stroke.moved) {
      extend(s, brushPoint(s, event).point, true);  // the smoothed stroke catches up with where the pointer let go
    } else if (s.stroke.how.lineFrom) {
      lineTo(s, s.stroke.how.lineFrom);  // Shift+click: a straight line from the last stamp; Shift+drag adds a piece
    }
    finish(s);
  }
  if (event.pointerType === "touch") {
    s.showRing = false;
  }
  placeRing(s);
}

/**
 * Leave the surface: the ring goes when nothing is painted.
 * @param {Object} s - the state of the brush.
 */
function onPointerLeave(s) {
  if (s.stroke === null && !s.pen) {
    s.showRing = false;
    placeRing(s);
  }
}

/**
 * The right button erases, so the context menu stays closed.
 * @param {Object} s - the state of the brush.
 * @param {MouseEvent} event - the event.
 */
function onContextMenu(s, event) {
  if (s.tool === "brush" || s.tool === "eraser") {
    event.preventDefault();  // the right button erases
  }
}

/**
 * Listen to the pointer on the surface.
 * @param {Object} s - the state of the brush.
 */
export function listenBrush(s) {
  s.surface.addEventListener("pointerdown", (event) => onPointerDown(s, event));
  s.surface.addEventListener("pointermove", (event) => onPointerMove(s, event));
  s.surface.addEventListener("pointerup", (event) => onPointerEnd(s, event));
  s.surface.addEventListener("pointercancel", (event) => onPointerEnd(s, event));
  s.surface.addEventListener("pointerleave", () => onPointerLeave(s));
  s.surface.addEventListener("contextmenu", (event) => onContextMenu(s, event));
}
