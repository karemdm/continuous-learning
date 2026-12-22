/**
 * The pointer on the surface of click-to-segment: press, move, release and cancel.
 * @module components/shapes/sam-pointer
 */

import { isDrag, relativeBox, takeFocus } from "./sam-helpers.js";
import { addPrompt, decode } from "./sam-job.js";
import { active, paint, paintMarkers } from "./sam-paint.js";

/**
 * The right button adds a negative point, so the context menu stays closed.
 * @param {Object} s - the state of the tool.
 * @param {MouseEvent} event - the event.
 */
function onContextMenu(s, event) {
  if (active(s)) {
    event.preventDefault();  // the right button adds a negative point
  }
}

/**
 * The pointer left a point: the point just placed gets its "click to remove" hint back.
 * @param {Object} s - the state of the tool.
 * @param {PointerEvent} event - the move out.
 */
function onMarkerOut(s, event) {
  const marker = event.target.closest?.(".sam-marker");
  if (s.fresh && marker && !marker.contains(event.relatedTarget)) {
    s.fresh = false;
    paintMarkers(s);
  }
}

/**
 * Press: a marker is removed, any other press starts a click or a box.
 * @param {Object} s - the state of the tool.
 * @param {PointerEvent} event - the press.
 */
function onPointerDown(s, event) {
  if (!active(s) || (event.button !== 0 && event.button !== 2)) {
    return;
  }
  takeFocus(s);  // the press cancels the default of the mouse, which would keep the focus on the last button
  const marker = event.target.closest(".sam-marker");
  if (marker) {
    event.preventDefault();
    event.stopPropagation();
    s.points = s.points.filter((_, index) => index !== Number(marker.dataset.index));
    paint(s);
    decode(s);
    return;
  }
  event.preventDefault();
  event.stopPropagation();  // the canvas does not pan under a click of this tool
  s.surface.setPointerCapture?.(event.pointerId);
  const positive = event.button === 0 && !event.altKey && !s.negative;
  s.gesture = { id: event.pointerId, screen: [event.clientX, event.clientY], start: s.host.toImage(event), positive, box: null };
}

/**
 * Move: a drag past a few pixels draws the box.
 * @param {Object} s - the state of the tool.
 * @param {PointerEvent} event - the move.
 */
function onPointerMove(s, event) {
  if (!active(s) || s.gesture === null || s.gesture.id !== event.pointerId) {
    return;
  }
  if (s.gesture.box !== null || isDrag(s.gesture.screen, [event.clientX, event.clientY])) {
    s.gesture.box = relativeBox(s.gesture.start, s.host.toImage(event));
    paintMarkers(s);
  }
}

/**
 * Release: a drag adds a box prompt, a click a point prompt.
 * @param {Object} s - the state of the tool.
 * @param {PointerEvent} event - the release.
 */
function onPointerUp(s, event) {
  if (!active(s) || s.gesture === null || s.gesture.id !== event.pointerId) {
    return;
  }
  const done = s.gesture;
  s.gesture = null;
  if (done.box !== null) {
    if (done.box[2] - done.box[0] > 0 && done.box[3] - done.box[1] > 0) {
      addPrompt(s, { box: done.box });
    } else {
      paintMarkers(s);
    }
    return;
  }
  const [x, y] = done.start;
  if (x < 0 || y < 0 || x > 1 || y > 1) {
    return;
  }
  addPrompt(s, { point: [x, y], positive: done.positive });
}

/**
 * Cancel: a gesture in progress goes away.
 * @param {Object} s - the state of the tool.
 */
function onPointerCancel(s) {
  if (s.gesture !== null) {
    s.gesture = null;
    paintMarkers(s);
  }
}

/**
 * Listen to the pointer on the surface.
 * @param {Object} s - the state of the tool.
 */
export function listenSam(s) {
  s.surface.addEventListener("contextmenu", (event) => onContextMenu(s, event));
  s.surface.addEventListener("pointerdown", (event) => onPointerDown(s, event));
  s.surface.addEventListener("pointermove", (event) => onPointerMove(s, event));
  s.surface.addEventListener("pointerup", (event) => onPointerUp(s, event));
  s.surface.addEventListener("pointercancel", () => onPointerCancel(s));
  s.markers.addEventListener("pointerout", (event) => onMarkerOut(s, event));
}
