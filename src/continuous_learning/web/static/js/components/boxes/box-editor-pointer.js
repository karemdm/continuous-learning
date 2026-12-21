/**
 * The pointer on the box editor: the Box tool (a drag or two clicks), the move and the resize of a box, the pinch of two fingers, the hover and the end of a stroke.
 * @module components/boxes/box-editor-pointer
 */

import { toImage } from "../../shell/dom.js";
import { boxesUnder, boxToolClick, clickTarget, pressTarget } from "../box-pick.js";
import { CLICK_PX } from "../label/label-config.js";
import { TAP_TOUCH_PX, pickHandle, resizeBox } from "./box-geometry.js";
import { add, commit, select } from "./box-editor-api.js";
import { minH, minW, place, spanned } from "./box-editor-state.js";
import { dropStroke, paintHover, render, showCorner, showReadout } from "./box-editor-view.js";

/**
 * Listen to the pointer on the layer of the boxes.
 * @param {Object} s - the state of the editor (`createEditorState`).
 */
export function wirePointer(s) {
  s.surface.addEventListener("pointerdown", (event) => onPress(s, event));
  s.surface.addEventListener("pointermove", (event) => onMove(s, event));
  s.surface.addEventListener("pointerup", (event) => onFinish(s, event));
  s.surface.addEventListener("pointercancel", (event) => onFinish(s, event));
  s.surface.addEventListener("pointerleave", () => onLeave(s));
  s.surface.addEventListener("dblclick", (event) => onDblclick(s, event));
}

/**
 * Start a press on the layer: a stroke of the Box tool, a handle, a box to move, or empty space.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {PointerEvent} event - the event.
 */
function onPress(s, event) {
  if (event.button !== 0 || s.tool === "pan") {
    return;
  }
  if (event.pointerType === "touch") {
    if (event.isPrimary) {
      s.fingers.clear();
    }
    s.fingers.add(event.pointerId);
    if (s.fingers.size > 1) {
      dropStroke(s);  // two fingers pinch and pan: the canvas takes both, the box stays as it was
      return;
    }
  }
  const at = toImage(s.surface, event);
  const touch = event.pointerType === "touch";
  const frame = s.shapes.querySelector(".box-shape.is-selected")?.getBoundingClientRect();
  const handle = touch ? (frame ? pickHandle(frame, event.clientX, event.clientY) : null) : event.target.closest?.("[data-handle]")?.dataset.handle;
  // the box is found by geometry, not by the element on top, so a box inside another one can be reached
  const reachable = s.boxes.filter((box) => !s.hiddenIds.has(box.id));
  if (s.tool === "box") {
    event.stopPropagation();
    s.surface.setPointerCapture(event.pointerId);
    // the boxes take no pointer with this tool, so the ones under a click are found by geometry
    s.gesture = { kind: "draw", start: s.corner ?? at, down: at, touch, startX: event.clientX, startY: event.clientY, bbox: s.corner === null ? null : spanned(s.corner, at), under: boxesUnder(reachable, at), before: s.selectedId };
    return;
  }
  const under = event.target.closest?.("[data-box]") ? boxesUnder(reachable, at) : [];
  const picked = pressTarget(under, s.selectedId);
  if (handle && s.selectedId !== null) {
    event.stopPropagation();
    s.surface.setPointerCapture(event.pointerId);
    const box = s.boxes.find((item) => item.id === s.selectedId);
    s.gesture = { kind: "resize", handle, touch, start: at, startX: event.clientX, startY: event.clientY, origin: [...box.bbox], bbox: [...box.bbox], node: s.shapes.querySelector(`[data-box="${CSS.escape(box.id)}"]`) };
    return;
  }
  if (picked !== null) {
    event.stopPropagation();
    s.surface.setPointerCapture(event.pointerId);
    const before = s.selectedId;
    if (picked !== s.selectedId) {
      select(s, picked);
    }
    const box = s.boxes.find((item) => item.id === picked);
    s.gesture = { kind: "move", under, before, touch, start: at, startX: event.clientX, startY: event.clientY, origin: [...box.bbox], bbox: [...box.bbox], node: s.shapes.querySelector(`[data-box="${CSS.escape(box.id)}"]`) };
    return;
  }
  if (s.selectedId !== null) {
    select(s, null);  // a click on empty space deselects; the canvas may still pan when zoomed
  }
}

/**
 * Follow the pointer: hover a box, or grow the box being drawn, moved or resized.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {PointerEvent} event - the event.
 */
function onMove(s, event) {
  if (s.gesture === null && s.corner !== null && event.pointerType !== "touch") {
    s.gesture = { kind: "draw", start: s.corner, startX: event.clientX, startY: event.clientY, bbox: null, rubber: true };
  }
  if (s.gesture === null) {
    if (event.pointerType === "touch") {
      return;  // a finger does not hover
    }
    const node = event.target.closest?.("[data-box]");
    const id = node ? node.dataset.box : null;
    if (id !== s.hoverId && s.tool !== "box") {
      const previous = s.hoverId;
      s.hoverId = id;
      paintHover(s, previous);
      s.onHover(id);
    }
    return;
  }
  const at = toImage(s.surface, event);
  if (s.gesture.touch && s.gesture.kind === "draw" && s.corner !== null && Math.hypot(event.clientX - s.gesture.startX, event.clientY - s.gesture.startY) >= TAP_TOUCH_PX) {
    s.gesture.start = s.gesture.down;  // a drag after a stray tap draws from where the finger went down
    s.corner = null;
    showCorner(s, null);
  }
  const dx = at.x - s.gesture.start.x;
  const dy = at.y - s.gesture.start.y;
  if (s.gesture.kind === "draw") {
    s.gesture.bbox = spanned(s.gesture.start, at);
    s.draft.hidden = false;
    s.draft.style.setProperty("--c", s.currentClass()?.color ?? "#808080");
    place(s.draft, s.gesture.bbox);
    showReadout(s, s.gesture.bbox);
  } else if (s.gesture.kind === "move") {
    const [, , w, h] = s.gesture.origin;
    s.gesture.bbox = [Math.min(1 - w, Math.max(0, s.gesture.origin[0] + dx)), Math.min(1 - h, Math.max(0, s.gesture.origin[1] + dy)), w, h];
    place(s.gesture.node, s.gesture.bbox);
  } else {
    s.gesture.bbox = resizeBox(s.gesture.origin, s.gesture.handle, dx, dy, minW(s), minH(s));
    place(s.gesture.node, s.gesture.bbox);
    showReadout(s, s.gesture.bbox);
  }
}

/**
 * End the stroke on the layer (the pointer went up or the browser cancelled it): a click, a new box, a move or a resize.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {PointerEvent} event - the event.
 */
function onFinish(s, event) {
  s.fingers.delete(event.pointerId);
  if (s.gesture === null) {
    return;
  }
  const done = s.gesture;
  s.gesture = null;
  s.draft.hidden = true;
  s.readout.hidden = true;
  const moved = Math.hypot(event.clientX - done.startX, event.clientY - done.startY) >= (done.touch ? TAP_TOUCH_PX : CLICK_PX);
  if (done.kind === "draw" && event.type !== "pointercancel" && !moved) {
    const click = boxToolClick({ corner: s.corner !== null, suggestion: s.corner === null && s.suggestionAt(done.down), box: (done.under ?? []).length > 0 });
    if (click === "suggestion") {
      s.pickSuggestion(done.down);  // a click on a suggestion selects it, as with the Select tool
      return;
    }
    if (click === "box") {
      select(s, clickTarget(done.under, done.before));  // a repeated click goes on to the next box under the pointer
      return;
    }
    if (click === "corner") {
      s.corner = done.start;  // a click on empty space: the first corner of a box drawn with two clicks
      showCorner(s, s.corner);
      return;
    }
    s.corner = null;  // the second click closes the box from the first corner, wherever it lands
    showCorner(s, null);
    if (done.bbox !== null && done.bbox[2] * s.size.width >= 1 && done.bbox[3] * s.size.height >= 1) {
      add(s, done.bbox);
    }
    return;
  }
  s.corner = null;
  showCorner(s, null);
  if (event.type !== "pointercancel" && !moved && done.kind === "move") {
    const next = clickTarget(done.under, done.before);
    if (next !== null && next !== s.selectedId) {
      select(s, next);  // a click on the selected box goes on to the next box under the pointer
      return;
    }
  }
  if (event.type === "pointercancel" || !moved || done.bbox === null) {
    render(s);
    return;
  }
  if (done.kind === "draw") {
    if (done.bbox[2] * s.size.width >= 1 && done.bbox[3] * s.size.height >= 1) {
      add(s, done.bbox);
    }
    return;
  }
  const kind = done.kind;
  commit(s, s.boxes.map((box) => (box.id === s.selectedId ? { ...box, bbox: done.bbox } : box)), kind);
}

/**
 * Clear the hover when the pointer leaves the layer.
 * @param {Object} s - the state of the editor (`createEditorState`).
 */
function onLeave(s) {
  if (s.gesture === null && s.hoverId !== null) {
    const previous = s.hoverId;
    s.hoverId = null;
    paintHover(s, previous);
    s.onHover(null);
  }
}

/**
 * Keep a double click from zooming the canvas while the Box tool draws.
 * @param {Object} s - the state of the editor (`createEditorState`).
 * @param {MouseEvent} event - the event.
 */
function onDblclick(s, event) {
  if (s.tool === "box") {
    event.stopPropagation();  // a double click while drawing never zooms
  }
}
