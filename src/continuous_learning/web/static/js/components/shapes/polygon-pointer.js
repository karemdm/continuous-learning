/**
 * The pointer of the polygon editor: press, move, release, leave and double click on its surface.
 * @module components/shapes/polygon-pointer
 */

import { TAP_TOUCH_PX } from "../boxes/box-editor.js";
import { clickTarget, pressTarget } from "../box-pick.js";
import { place as placeBox, spanned } from "../boxes/box-editor-state.js";
import { CLICK_PX } from "../label/label-config.js";
import { commit, edgeAt, place, select, startVertexDrag, tap, vertexAt } from "./polygon-edit.js";
import { moveVertices, ringsOf, shapesUnder, withRings, withVertex } from "./polygon-geometry.js";
import { movedGroup, selectWithin, toggle } from "./polygon-group.js";
import { readVertexKey, vertexKey } from "./polygon-helpers.js";
import { covers, placeAt, selectedPolygon, toImage, visible } from "./polygon-query.js";
import { drawChips, drawDraft, drawHandles, drawShapes, paintHud, render, showSnap } from "./polygon-view.js";

/**
 * Tell whether a press adds a shape to the selection or takes it out: Shift, Ctrl or Command is held.
 * @param {PointerEvent} event - the press.
 * @returns {boolean} true with one of those keys.
 */
function addsToSelection(event) {
  return event.shiftKey || event.ctrlKey || event.metaKey;
}

/**
 * Start moving the shape a press took: every selected shape when it is one of several selected, else the shape alone
 * (selected first). Only polygons move; a mask stays where it is.
 * @param {Object} s - the state of the editor.
 * @param {PointerEvent} event - the press.
 * @param {string} target - the id of the shape under the pointer.
 * @param {string[]} under - the ids of the shapes under the pointer, smallest first.
 * @param {number[]} point - the press, relative.
 */
function startMove(s, event, target, under, point) {
  const before = s.selectedId;
  const keep = s.group.size > 1 && s.group.has(target);  // a press on one of several selected shapes moves them all
  if (!keep && target !== s.selectedId) {
    select(s, target);
  }
  const ids = new Set(s.group);
  const polygon = s.shapes.some((shape) => ids.has(shape.id) && shape.kind === "polygon");
  s.gesture = { kind: "move", under, before, keep, target, ids, alt: event.altKey, touch: event.pointerType === "touch", start: point, startX: event.clientX, startY: event.clientY, polygon, moved: false };
}

/**
 * Press on the surface: pick a vertex or an edge handle of the selected polygon, start a tap of the polygon tool, or
 * select the shape under the pointer and start moving it.
 * @param {Object} s - the state of the editor.
 * @param {PointerEvent} event - the press.
 */
function onPointerDown(s, event) {
  if (event.button !== 0 || s.tool === "pan" || s.brush.active() || s.sam.active()) {
    return;  // the brush, the eraser and click-to-segment have their own listeners
  }
  if (event.pointerType === "touch") {
    if (event.isPrimary) {
      s.fingers.clear();
    }
    s.fingers.add(event.pointerId);
    if (s.fingers.size > 1) {
      s.gesture = null;  // two fingers pinch and pan: nothing is drawn or moved
      render(s);
      return;
    }
  }
  const point = toImage(s, event);
  const touch = event.pointerType === "touch";
  if (s.draft === null && selectedPolygon(s) !== null) {
    const handle = event.target.closest?.(".poly-vertex:not(.is-draft)");
    const vertex = handle ? { ring: Number(handle.dataset.ring), index: Number(handle.dataset.index) } : touch ? vertexAt(s, point) : null;
    if (vertex) {
      event.stopPropagation();
      s.surface.setPointerCapture(event.pointerId);
      startVertexDrag(s, event, point, vertexKey(vertex.ring, vertex.index));
      return;
    }
    const edge = event.target.closest?.(".poly-edge") ? s.edgeHover : touch ? edgeAt(s, point) : null;
    if (edge) {
      event.stopPropagation();
      s.surface.setPointerCapture(event.pointerId);
      const polygon = selectedPolygon(s);
      const rings = ringsOf(polygon).map((ring, index) => (index === edge.ring ? withVertex(ring, edge.index, edge.point) : ring));
      const list = s.shapes.map((shape) => (shape.id === polygon.id ? withRings(shape, rings) : shape));
      s.picked = new Set();
      s.edgeHover = null;
      startVertexDrag(s, event, edge.point, vertexKey(edge.ring, edge.index + 1), list);
      s.gesture.inserted = true;
      return;
    }
  }
  if (s.tool === "polygon") {
    event.stopPropagation();
    s.surface.setPointerCapture(event.pointerId);
    s.gesture = { kind: "tap", touch, start: point, startX: event.clientX, startY: event.clientY };
    return;
  }
  const under = shapesUnder(visible(s), { x: point[0], y: point[1] }, (shape, at) => covers(s, shape, at));
  const target = event.altKey ? clickTarget(under, s.selectedId) : pressTarget(under, s.selectedId);
  if (event.shiftKey && s.tool === "select") {
    // the area starts on a shape too (on a dense image every point is in one); a click without a drag toggles it
    event.stopPropagation();
    s.surface.setPointerCapture(event.pointerId);
    s.gesture = { kind: "area", start: point, under, touch, startX: event.clientX, startY: event.clientY, area: null };
    return;
  }
  if (addsToSelection(event) && under.length > 0) {
    event.stopPropagation();
    s.surface.setPointerCapture(event.pointerId);
    s.gesture = { kind: "toggle", id: under[0], touch, startX: event.clientX, startY: event.clientY };
    return;
  }
  if (target !== null) {
    event.stopPropagation();
    s.surface.setPointerCapture(event.pointerId);
    startMove(s, event, target, under, point);
    return;
  }
  if (s.selectedId !== null && !addsToSelection(event)) {
    select(s, null);  // a click on empty space deselects; the canvas may still pan when zoomed
  }
}

/**
 * Move over the surface: show the swatch, the rubber band, the handle of an edge and the hover, or follow a drag.
 * @param {Object} s - the state of the editor.
 * @param {PointerEvent} event - the move.
 */
function onPointerMove(s, event) {
  if (s.brush.active() || s.sam.active()) {
    return;
  }
  const point = toImage(s, event);
  if (s.gesture === null) {
    if (event.pointerType === "touch") {
      return;  // a finger does not hover
    }
    if (s.tool === "polygon") {
      s.swatch.hidden = false;
      s.swatch.style.setProperty("--c", s.currentClass()?.color ?? "#808080");
      placeAt(s, s.swatch, point);
    }
    if (s.draft !== null) {
      s.draft.cursor = place(s, point, event.ctrlKey || event.metaKey);
      drawDraft(s);
      drawHandles(s);
      paintHud(s);
      return;
    }
    const edge = s.tool === "pan" ? null : edgeAt(s, point);
    if (JSON.stringify(edge) !== JSON.stringify(s.edgeHover)) {
      s.edgeHover = edge;
      drawHandles(s);
    }
    if (s.tool === "select") {
      const [id = null] = shapesUnder(visible(s), { x: point[0], y: point[1] }, (shape, at) => covers(s, shape, at));
      if (id !== s.hoverId) {
        s.hoverId = id;
        drawShapes(s);
        drawChips(s);
        s.onHover(id);
      }
    }
    return;
  }
  const moved = Math.hypot(event.clientX - s.gesture.startX, event.clientY - s.gesture.startY) >= (s.gesture.touch ? TAP_TOUCH_PX : CLICK_PX);
  if (!moved || s.gesture.kind === "tap" || s.gesture.kind === "toggle") {
    return;
  }
  if (s.gesture.kind === "area") {
    s.gesture.area = spanned({ x: s.gesture.start[0], y: s.gesture.start[1] }, { x: point[0], y: point[1] });
    placeBox(s.areaMark, s.gesture.area);
    s.areaMark.hidden = false;
    return;
  }
  if (s.gesture.kind === "vertex") {
    const [ringIndex, index] = readVertexKey(s.gesture.key);
    let rings;
    if (s.picked.size <= 1) {
      const to = place(s, point, event.ctrlKey || event.metaKey, s.selectedId);
      rings = s.gesture.origin.map((ring, at) => (at === ringIndex ? ring.map((vertex, i) => (i === index ? to : vertex)) : ring));
    } else {
      const dx = point[0] - s.gesture.start[0];
      const dy = point[1] - s.gesture.start[1];
      rings = s.gesture.origin.map((ring, at) => moveVertices(ring, [...s.picked].map(readVertexKey).filter(([r]) => r === at).map(([, i]) => i), dx, dy));
    }
    s.gesture.rings = rings;
    s.shapes = s.gesture.base.map((shape) => (shape.id === s.selectedId ? withRings(shape, rings) : shape));
    drawShapes(s);
    drawHandles(s);
    paintHud(s);
  } else if (s.gesture.kind === "move" && s.gesture.polygon) {
    s.gesture.base ??= s.shapes;
    s.gesture.moved = true;
    s.shapes = movedGroup(s.gesture.base, s.gesture.ids, point[0] - s.gesture.start[0], point[1] - s.gesture.start[1]);
    drawShapes(s);
    drawChips(s);
    drawHandles(s);
  }
}

/**
 * Release or cancel a press: finish a tap, a vertex drag or a move of the polygon, or take a click to the next shape.
 * @param {Object} s - the state of the editor.
 * @param {PointerEvent} event - the release.
 */
function onPointerEnd(s, event) {
  s.fingers.delete(event.pointerId);
  if (s.gesture === null) {
    return;
  }
  const done = s.gesture;
  s.gesture = null;
  const cancelled = event.type === "pointercancel";
  const moved = Math.hypot(event.clientX - done.startX, event.clientY - done.startY) >= (done.touch ? TAP_TOUCH_PX : CLICK_PX);
  if (done.kind === "area") {
    s.areaMark.hidden = true;
    if (!cancelled && moved && done.area !== null) {
      selectWithin(s, done.area);  // the shapes whole inside the area join the selection
    } else if (!cancelled && done.under.length > 0) {
      toggle(s, done.under[0]);  // Shift and a click: the shape goes in or out of the selection
    }
    return;
  }
  if (done.kind === "toggle") {
    if (!cancelled) {
      toggle(s, done.id);  // Shift or Ctrl and a click: the shape goes in or out of the selection
    }
    return;
  }
  if (done.kind === "tap") {
    if (!cancelled && !(done.touch && moved)) {
      tap(s, done.start, event);
    }
    return;
  }
  showSnap(s, null);
  if (done.kind === "vertex") {
    if (cancelled || done.rings === null) {
      if (done.inserted && !cancelled) {
        commit(s, done.base, "point");  // a click on the handle of an edge adds a vertex there
        return;
      }
      if (!cancelled && done.shift && done.wasPicked) {
        s.picked.delete(done.key);  // Shift+click on a picked vertex lets it go
      }
      s.shapes = done.base;
      render(s);
      return;
    }
    commit(s, s.shapes, "point");
    return;
  }
  if (!cancelled && !moved && done.keep) {
    select(s, done.target);  // a click on one of several selected shapes keeps that one alone
    return;
  }
  if (!cancelled && !moved) {
    const next = done.alt ? s.selectedId : clickTarget(done.under, done.before);
    if (next !== null && next !== s.selectedId) {
      select(s, next);  // a click on the selected shape goes on to the next shape under the pointer
    }
    return;
  }
  if (cancelled || !done.moved) {
    if (done.base) {
      s.shapes = done.base;
    }
    render(s);
    return;
  }
  commit(s, s.shapes, "move");
}

/**
 * Leave the surface: hide the swatch and the hover.
 * @param {Object} s - the state of the editor.
 */
function onPointerLeave(s) {
  s.swatch.hidden = true;
  if (s.gesture === null && s.hoverId !== null) {
    s.hoverId = null;
    drawShapes(s);
    drawChips(s);
    s.onHover(null);
  }
}

/**
 * A double click while drawing closes the polygon and never zooms.
 * @param {Object} s - the state of the editor.
 * @param {MouseEvent} event - the click.
 */
function onDoubleClick(s, event) {
  if (s.tool === "polygon" || s.draft !== null) {
    event.stopPropagation();  // a double click while drawing closes the polygon and never zooms
  }
}

/**
 * Listen to the pointer on the surface.
 * @param {Object} s - the state of the editor.
 */
export function listenPointer(s) {
  s.surface.addEventListener("pointerdown", (event) => onPointerDown(s, event));
  s.surface.addEventListener("pointermove", (event) => onPointerMove(s, event));
  s.surface.addEventListener("pointerup", (event) => onPointerEnd(s, event));
  s.surface.addEventListener("pointercancel", (event) => onPointerEnd(s, event));
  s.surface.addEventListener("pointerleave", () => onPointerLeave(s));
  s.surface.addEventListener("dblclick", (event) => onDoubleClick(s, event));
}
