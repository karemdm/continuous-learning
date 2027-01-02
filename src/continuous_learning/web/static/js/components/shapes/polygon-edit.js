/**
 * What the polygon editor does to the shapes: commit a new list, select, close the polygon being drawn, cut a hole,
 * drag vertices, change the mode, convert to a mask and simplify.
 * @module components/shapes/polygon-edit
 */

import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { nextBoxId } from "../boxes/box-editor.js";
import { bitsExtent } from "./mask-pixels.js";
import { BORDER_PX, DOUBLE_MS, DOUBLE_PX, EDGE_REACH_PX, SNAP_PX } from "./polygon-config.js";
import { polygonBits, simplifyOutline } from "./polygon-convert.js";
import {
  canCut,
  clampPoint,
  insideShape,
  MIN_POINTS,
  nearestEdge,
  nearestVertex,
  ringsOf,
  screenDistance,
  shapesUnder,
  snapPoint,
  withRings,
} from "./polygon-geometry.js";
import { settled } from "../object-tracks.js";
import { polygonClick } from "./polygon-helpers.js";
import { coarse, reach, say, scale, selectedIds, selectedPolygon, unsay, visible } from "./polygon-query.js";
import { drawDraft, drawHandles, paintHud, render, showSnap } from "./polygon-view.js";

/**
 * Hand a new list to the screen and draw it.
 * @param {Object} s - the state of the editor.
 * @param {Object[]} next - the shapes.
 * @param {string} kind - what changed.
 * @param {boolean} [keyed=false] - true for a press of the arrow keys: the screen joins a run of them in one undo step.
 */
export function commit(s, next, kind, keyed = false) {
  const before = new Map(s.shapes.map((shape) => [shape.id, shape]));
  const kept = settled(s.shapes, next);  // a held shape a person edited or reclassified is a keyframe from now on
  // a polygon the person edited no longer follows the outline traced from its mask: Simplify goes
  s.shapes = kept.map((shape) => (shape.outline && kind !== "simplify" && before.has(shape.id) && before.get(shape.id).points !== shape.points ? { ...shape, outline: undefined } : shape));
  for (const shape of s.shapes) {
    s.taken.add(shape.id);
  }
  render(s);
  s.onCommit(s.shapes.map((shape) => copy(s, shape)), kind, keyed);
}

/**
 * Copy a shape so the screen and the editor never share arrays.
 * @param {Object} s - the state of the editor.
 * @param {Object} shape - the shape.
 * @returns {Object} a deep copy of its coordinates.
 */
export function copy(s, shape) {
  const out = { ...shape, bbox: [...shape.bbox] };
  if (shape.kind === "polygon") {
    out.points = shape.points.map((point) => [...point]);
    out.holes = (shape.holes ?? []).map((ring) => ring.map((point) => [...point]));
  }
  return out;
}

/**
 * Select a shape (or none) and tell the screen.
 * @param {Object} s - the state of the editor.
 * @param {string|null} id - the shape id.
 */
export function select(s, id) {
  const next = s.shapes.some((shape) => shape.id === id) ? id : null;
  if (next !== s.selectedId) {
    s.picked = new Set();
    s.edgeHover = null;
  }
  only(s, next);
  render(s);
  tell(s);
}

/**
 * Make one shape (or none) the whole selection, without drawing or telling.
 * @param {Object} s - the state of the editor.
 * @param {string|null} id - the shape id, or null.
 */
export function only(s, id) {
  s.selectedId = id;
  s.group = id === null ? new Set() : new Set([id]);
}

/**
 * Tell the screen what is selected: the shape when it is alone (else null), and the ids of every selected shape.
 * @param {Object} s - the state of the editor.
 */
export function tell(s) {
  s.onSelect(s.group.size > 1 ? null : s.selectedId, selectedIds(s));
}

/**
 * Put a vertex where it goes: snapped to another shape (unless Ctrl is held) and kept on the image.
 * @param {Object} s - the state of the editor.
 * @param {number[]} point - the pointer.
 * @param {boolean} free - Ctrl or Command is held: no snapping.
 * @param {string|null} [skip] - the id of a shape not to snap to (the one being edited).
 * @returns {number[]} the vertex.
 */
export function place(s, point, free, skip = null) {
  const shown = scale(s);
  const found = free ? null : snapPoint(point, visible(s).filter((shape) => shape.kind === "polygon" && shape.id !== skip), shown, coarse(s) ? 2 * SNAP_PX : SNAP_PX, s.snapEdges);
  showSnap(s, found);
  return clampPoint(found ? found.point : point, shown, BORDER_PX);
}

/**
 * Close the polygon being drawn: add it, or cut it out of the selected polygon with `Cut`.
 * @param {Object} s - the state of the editor.
 */
export function close(s) {
  if (s.draft === null) {
    return;
  }
  if (s.draft.points.length < MIN_POINTS) {
    say(s, "ui.shapes.needs_three");
    return;
  }
  const ring = s.draft.points;
  if (s.mode === "cut") {
    const target = selectedPolygon(s);
    if (target === null) {
      say(s, "ui.shapes.cut.no_target");
      return;
    }
    if (!canCut(target, ring)) {
      say(s, "ui.shapes.cut.outside");
      return;
    }
    s.draft = null;
    showSnap(s, null);
    setMode(s, "add");
    commit(s, s.shapes.map((shape) => (shape.id === target.id ? withRings(shape, [...ringsOf(shape), ring]) : shape)), "hole");
    return;
  }
  const item = s.currentClass();
  if (!item) {
    return;
  }
  s.draft = null;
  showSnap(s, null);
  const polygon = withRings({ id: nextBoxId(s.taken), kind: "polygon", class_id: item.id, source: "human" }, [ring]);
  only(s, polygon.id);
  s.picked = new Set();
  commit(s, [...s.shapes, polygon], "add");
  tell(s);
}

/**
 * Remove the last vertex of the polygon being drawn (the polygon goes away with its last vertex).
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when a polygon was being drawn.
 */
export function removeLastPoint(s) {
  if (s.draft === null) {
    return false;
  }
  s.draft.points.pop();
  unsay(s);
  if (s.draft.points.length === 0) {
    s.draft = null;
  }
  render(s);
  return true;
}

/**
 * Add a vertex to the polygon being drawn (or start one), or close it when the click is on the first vertex or the
 * second one of a double click.
 * @param {Object} s - the state of the editor.
 * @param {number[]} point - the click, relative.
 * @param {PointerEvent} event - the click.
 */
export function tap(s, point, event) {
  const shown = scale(s);
  const at = { time: event.timeStamp, x: event.clientX, y: event.clientY };
  const double = s.lastTap !== null && at.time - s.lastTap.time < DOUBLE_MS && Math.hypot(at.x - s.lastTap.x, at.y - s.lastTap.y) < DOUBLE_PX;
  s.lastTap = double ? null : at;
  const count = s.draft?.points.length ?? 0;
  const onFirst = count > 0 && screenDistance(point, s.draft.points[0], shown) <= reach(s);
  const action = polygonClick({ count, onFirst, double });
  if (action === "close") {
    close(s);
    return;
  }
  if (action === "short") {
    say(s, "ui.shapes.needs_three");
    return;
  }
  if (s.draft === null) {
    if (s.mode === "cut" && !startCut(s, point)) {
      return;
    }
    s.draft = { points: [], cursor: null };
    s.edgeHover = null;
  }
  unsay(s);
  s.draft.points.push(place(s, point, event.ctrlKey || event.metaKey));
  s.draft.cursor = s.draft.points[s.draft.points.length - 1];
  drawHandles(s);
  drawDraft(s);
  paintHud(s);
}

/**
 * Check, before a cut starts, that it has a polygon to cut: the selected one when the first point is on it, else the
 * polygon under the first point (it becomes the selected one). Otherwise the HUD says why and nothing is drawn.
 * @param {Object} s - the state of the editor.
 * @param {number[]} point - the first point of the hole, relative.
 * @returns {boolean} true when the hole can be drawn.
 */
function startCut(s, point) {
  const at = { x: point[0], y: point[1] };
  const selected = selectedPolygon(s);
  if (selected !== null && insideShape(selected, at)) {
    return true;
  }
  const [id = null] = shapesUnder(visible(s).filter((shape) => shape.kind === "polygon"), at);
  if (id === null) {
    say(s, selected === null ? "ui.shapes.cut.no_target" : "ui.shapes.cut.outside");
    return false;
  }
  select(s, id);
  return true;
}

/**
 * Find the edge of the selected polygon under the pointer, away from its vertices.
 * @param {Object} s - the state of the editor.
 * @param {number[]} point - the pointer, relative.
 * @returns {{ring: number, index: number, point: number[]}|null} the edge and the nearest point on it.
 */
export function edgeAt(s, point) {
  const polygon = selectedPolygon(s);
  if (polygon === null) {
    return null;
  }
  const shown = scale(s);
  const limit = coarse(s) ? 2 * EDGE_REACH_PX : EDGE_REACH_PX;
  let best = null;
  ringsOf(polygon).forEach((ring, ringIndex) => {
    const vertex = nearestVertex(ring, point, shown);
    if (vertex !== null && vertex.distance <= reach(s)) {
      best = { blocked: true };
    }
    const edge = nearestEdge(ring, point, shown);
    if (edge !== null && edge.distance <= limit && best?.blocked !== true && (best === null || edge.distance < best.distance)) {
      best = { ring: ringIndex, index: edge.index, point: edge.point, distance: edge.distance };
    }
  });
  return best === null || best.blocked ? null : { ring: best.ring, index: best.index, point: best.point };
}

/**
 * Find the vertex of the selected polygon a finger meant: the nearest one within reach.
 * @param {Object} s - the state of the editor.
 * @param {number[]} point - the finger, relative.
 * @returns {{ring: number, index: number}|null} the vertex, or null.
 */
export function vertexAt(s, point) {
  const polygon = selectedPolygon(s);
  if (polygon === null) {
    return null;
  }
  const shown = scale(s);
  let best = null;
  ringsOf(polygon).forEach((ring, ringIndex) => {
    const vertex = nearestVertex(ring, point, shown);
    if (vertex !== null && vertex.distance <= reach(s) && (best === null || vertex.distance < best.distance)) {
      best = { ring: ringIndex, index: vertex.index, distance: vertex.distance };
    }
  });
  return best;
}

/**
 * Start dragging vertices of the selected polygon.
 * @param {Object} s - the state of the editor.
 * @param {PointerEvent} event - the press.
 * @param {number[]} point - the press, relative.
 * @param {string} key - the vertex pressed.
 * @param {Object[]} [list] - the shapes to start from (after a vertex was added on an edge).
 */
export function startVertexDrag(s, event, point, key, list = s.shapes) {
  const polygon = list.find((shape) => shape.id === s.selectedId);
  if (!s.picked.has(key) && !event.shiftKey) {
    s.picked = new Set([key]);
  }
  s.gesture = { kind: "vertex", key, shift: event.shiftKey, wasPicked: s.picked.has(key), touch: event.pointerType === "touch", start: point, startX: event.clientX, startY: event.clientY, origin: ringsOf(polygon).map((ring) => ring.map((vertex) => [...vertex])), base: list, rings: null };
  s.picked.add(key);
  drawHandles(s);
}

/**
 * Change between adding polygons and cutting holes (`M`).
 * @param {Object} s - the state of the editor.
 * @param {"add"|"cut"} next - the mode.
 */
export function setMode(s, next) {
  s.mode = next;
  s.addButton.setAttribute("aria-pressed", String(next === "add"));
  s.cutButton.setAttribute("aria-pressed", String(next === "cut"));
  paintHud(s);
}

/**
 * Write the texts of the HUD and of the option strip (again after a change of the language).
 * @param {Object} s - the state of the editor.
 */
export function refresh(s) {
  s.removeButton.querySelector("span").textContent = t("ui.shapes.remove_last");
  s.closeButton.querySelector("span").textContent = t("ui.shapes.close");
  s.removeButton.title = t("ui.shapes.remove_last_hint");
  s.closeButton.title = t("ui.shapes.close_hint");
  s.addButton.textContent = t("ui.shapes.mode.add");
  s.cutButton.textContent = t("ui.shapes.mode.cut");
  s.addButton.title = t("ui.shapes.mode.add_hint");
  s.cutButton.title = t("ui.shapes.mode.cut_hint");
  s.modes.setAttribute("aria-label", t("ui.shapes.mode"));
  s.snapLabel.querySelector("span").textContent = t("ui.shapes.snap_edges");
  s.snapBox.setAttribute("aria-label", t("ui.shapes.snap_edges"));  // named by its text, never by its value
  s.convertButton.textContent = t("ui.shapes.convert");
  s.convertButton.title = t("ui.shapes.convert_hint");
  s.mergeButton.textContent = t("ui.shapes.merge");
  s.mergeButton.title = t("ui.shapes.merge_hint");
  s.splitButton.textContent = t("ui.shapes.split");
  s.splitButton.title = t("ui.shapes.split_hint");
  s.cleanButton.textContent = t("ui.shapes.clean");
  s.cleanButton.title = t("ui.shapes.clean_hint");
  s.simplifyLabel.querySelector(".poly-field-name").textContent = t("ui.shapes.simplify");
  s.simplifyLabel.title = t("ui.shapes.simplify_hint");
  s.polygonOptions.setAttribute("aria-label", t("ui.shapes.options"));
  s.doneButton.querySelector("span").textContent = t("ui.brush.done");
  s.doneButton.title = t("ui.brush.done_hint");
  s.brush.refresh();
  render(s);
}

/**
 * Give the selected polygon when it came from a mask (it still holds the outline that was traced).
 * @param {Object} s - the state of the editor.
 * @returns {Object|null} the polygon, or null.
 */
export function tracedPolygon(s) {
  const polygon = selectedPolygon(s);
  return polygon?.outline ? polygon : null;
}

/**
 * Turn the selected polygon into a mask of the same class (one undo step). A suggestion the person confirmed becomes
 * `corrected`, as the server does.
 * @param {Object} s - the state of the editor.
 */
export function convertToMask(s) {
  const polygon = selectedPolygon(s);
  if (polygon === null) {
    return;
  }
  const bits = polygonBits(polygon, s.layer.grid());
  if (bits === null) {
    say(s, "ui.shapes.convert_empty");
    return;
  }
  const source = polygon.source === "confirmed" || polygon.source === "accepted_batch" ? "corrected" : polygon.source;
  const made = { id: polygon.id, kind: "mask", class_id: polygon.class_id, source, bits, ...bitsExtent(bits) };
  s.picked = new Set();
  commit(s, s.shapes.map((shape) => (shape.id === polygon.id ? made : shape)), "convert");
  say(s, "ui.shapes.converted");
}

/**
 * Say that the eraser works on masks when a polygon is selected, with a button that converts the polygon to a mask.
 * @param {Object} s - the state of the editor.
 */
export function offerConvert(s) {
  showToast(t("ui.brush.erase_polygon"), { kind: "warn", actionLabel: t("ui.shapes.convert"), onAction: () => convertToMask(s), group: "erase-polygon" });
}

/**
 * Simplify the selected polygon again from the outline that was traced from its mask (one undo step).
 * @param {Object} s - the state of the editor.
 * @param {number} tolerance - the largest distance a vertex may lie from the outline, in pixels.
 */
export function simplifySelected(s, tolerance) {
  const polygon = tracedPolygon(s);
  if (polygon === null) {
    return;
  }
  const rings = simplifyOutline(polygon.outline, tolerance, s.size);
  s.picked = new Set();
  commit(s, s.shapes.map((shape) => (shape.id === polygon.id ? { ...withRings(shape, rings), tolerance } : shape)), "simplify");
  say(s, "ui.shapes.simplified", { vertices: formatNumber(rings[0].length) });
}

/**
 * Change the picked vertices of the selected polygon and redraw.
 * @param {Object} s - the state of the editor.
 * @param {Object} polygon - the selected polygon.
 * @param {number[][][]} rings - its new rings.
 * @param {string} kind - what changed.
 * @param {boolean} [keyed=false] - true for a press of the arrow keys.
 */
export function changeRings(s, polygon, rings, kind, keyed = false) {
  commit(s, s.shapes.map((shape) => (shape.id === polygon.id ? withRings(shape, rings) : shape)), kind, keyed);
}

/**
 * Hand a new list to the screen with the selection a tool chose (a mask kept by the brush or by click-to-segment is
 * selected), and tell the screen when the selection changed.
 * @param {Object} s - the state of the editor.
 * @param {Object[]} next - the shapes.
 * @param {string} kind - what changed.
 * @param {string} [id] - the shape to select, if any.
 */
export function commitSelecting(s, next, kind, id) {
  const before = s.selectedId;
  const several = s.group.size > 1;
  only(s, id ?? null);
  s.picked = new Set();
  commit(s, next, kind);
  if (s.selectedId !== before || several) {
    tell(s);
  }
}
