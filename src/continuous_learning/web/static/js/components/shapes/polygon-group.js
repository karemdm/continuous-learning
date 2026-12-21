/**
 * Several selected shapes: Shift or Ctrl and a click, Shift and a drag on empty space, a range of the Shapes list and
 * Ctrl+A make the selection; a
 * drag, the arrows, Delete and the class keys then act on all of them as one change. The vertices stay with one
 * polygon: with several selected no vertex is shown or picked, and a mask is never moved.
 * @module components/shapes/polygon-group
 */

import { commit, only, tell } from "./polygon-edit.js";
import { moveRings, ringsOf, withRings } from "./polygon-geometry.js";
import { selectedIds } from "./polygon-query.js";
import { render } from "./polygon-view.js";

/**
 * Tell whether the selection can hold several shapes now: the brush, the eraser and click-to-segment work on one.
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true with the Select, Polygon and Pan tools.
 */
function canGroup(s) {
  return !s.brush.active() && !s.sam.active();
}

/**
 * Add a shape to the selection, or take it out (Shift or Ctrl and a click).
 * @param {Object} s - the state of the editor.
 * @param {string} id - the shape id.
 */
export function toggle(s, id) {
  if (!s.shapes.some((shape) => shape.id === id) || !canGroup(s)) {
    return;
  }
  s.picked = new Set();
  s.edgeHover = null;
  if (s.group.has(id)) {
    s.group.delete(id);
    s.selectedId = s.selectedId === id ? selectedIds(s).at(-1) ?? null : s.selectedId;
  } else {
    s.group.add(id);
    s.selectedId = id;
  }
  render(s);
  tell(s);
}

/**
 * Add to the selection every shape from the selected one to another, in the order of the list (Shift and a click on
 * a row of the Shapes list).
 * @param {Object} s - the state of the editor.
 * @param {string} id - the shape id.
 */
export function extendTo(s, id) {
  const from = s.shapes.findIndex((shape) => shape.id === s.selectedId);
  const to = s.shapes.findIndex((shape) => shape.id === id);
  if (from === -1 || to === -1 || !canGroup(s)) {
    only(s, to === -1 ? null : id);
  } else {
    for (const shape of s.shapes.slice(Math.min(from, to), Math.max(from, to) + 1)) {
      s.group.add(shape.id);
    }
    s.selectedId = id;
  }
  s.picked = new Set();
  render(s);
  tell(s);
}

/**
 * Select every shape of the image that is shown (Ctrl+A).
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true when there was a shape to select.
 */
export function selectAll(s) {
  const ids = s.shapes.filter((shape) => !s.hiddenIds.has(shape.id)).map((shape) => shape.id);
  if (ids.length === 0 || !canGroup(s)) {
    return false;
  }
  s.group = new Set(ids);
  s.selectedId = ids.at(-1);
  s.picked = new Set();
  render(s);
  tell(s);
  return true;
}

/**
 * Add to the selection every shown shape whose box lies whole inside an area (Shift and a drag on empty space).
 * @param {Object} s - the state of the editor.
 * @param {number[]} area - the area, relative `[x, y, w, h]`.
 * @returns {number} how many shapes were added.
 */
export function selectWithin(s, area) {
  const [x, y, w, h] = area;
  const inside = s.shapes.filter(({ id, bbox }) => !s.hiddenIds.has(id) && !s.group.has(id)
    && bbox[0] >= x && bbox[1] >= y && bbox[0] + bbox[2] <= x + w && bbox[1] + bbox[3] <= y + h);
  if (inside.length === 0 || !canGroup(s)) {
    return 0;
  }
  for (const shape of inside) {
    s.group.add(shape.id);
  }
  s.selectedId = inside.at(-1).id;
  s.picked = new Set();
  render(s);
  tell(s);
  return inside.length;
}

/**
 * Move every selected polygon by a share of the image (the masks stay where they are).
 * @param {Object[]} shapes - the shapes.
 * @param {Set<string>} ids - the selected ids.
 * @param {number} dx - relative, to the right.
 * @param {number} dy - relative, down.
 * @returns {Object[]} the new list.
 */
export function movedGroup(shapes, ids, dx, dy) {
  return shapes.map((shape) => (ids.has(shape.id) && shape.kind === "polygon" ? withRings(shape, moveRings(ringsOf(shape), dx, dy)) : shape));
}

/**
 * Nudge every selected polygon (the arrow keys with several selected), as one change.
 * @param {Object} s - the state of the editor.
 * @param {number} dx - pixels to the right.
 * @param {number} dy - pixels down.
 * @returns {boolean} true when a polygon moved.
 */
export function nudgeGroup(s, dx, dy) {
  if (!s.shapes.some((shape) => s.group.has(shape.id) && shape.kind === "polygon")) {
    return false;
  }
  commit(s, movedGroup(s.shapes, s.group, dx / s.size.width, dy / s.size.height), "move");
  return true;
}

/**
 * Delete every selected shape, as one change.
 * @param {Object} s - the state of the editor.
 */
export function deleteGroup(s) {
  const gone = s.group;
  only(s, null);
  s.picked = new Set();
  commit(s, s.shapes.filter((shape) => !gone.has(shape.id)), "delete");
  tell(s);
}

/**
 * Give every selected shape another class, as one change.
 * @param {Object} s - the state of the editor.
 * @param {string} classId - the class id.
 * @returns {boolean} true when a shape changed.
 */
export function classOfGroup(s, classId) {
  if (!s.shapes.some((shape) => s.group.has(shape.id) && shape.class_id !== classId)) {
    return false;
  }
  commit(s, s.shapes.map((shape) => (s.group.has(shape.id) ? { ...shape, class_id: classId } : shape)), "class");
  return true;
}
