/**
 * Several selected shapes: Shift or Ctrl and a click, Shift and a drag on empty space, a range of the Shapes list and
 * Ctrl+A make the selection; a
 * drag, the arrows, Delete and the class keys then act on all of them as one change. The vertices stay with one
 * polygon: with several selected no vertex is shown or picked. A move shifts every selected shape, masks included, by
 * one offset that keeps the whole selection on the image, so the shapes stop together at an edge.
 * @module components/shapes/polygon-group
 */

import { commit, only, tell } from "./polygon-edit.js";
import { bitsExtent, shiftBits } from "./mask-pixels.js";
import { moveRings, ringBounds, ringsOf, withRings } from "./polygon-geometry.js";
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
 * Give the pixels of a mask: its own bits, or those read from its stored file.
 * @param {Object} s - the state of the editor (`layer`, `maskUrl`).
 * @param {Object} shape - the mask.
 * @returns {Object|null|undefined} the bits; undefined or null while they cannot be had.
 */
export function maskBits(s, shape) {
  return shape.bits ?? s.layer.stored(shape, s.maskUrl(shape.id));
}

/**
 * Find the selected shapes a move takes, with the box of each: polygons, and masks whose pixels are read.
 * @param {Object} s - the state of the editor.
 * @param {Object[]} shapes - the shapes.
 * @param {Set<string>} ids - the selected ids.
 * @returns {{moving: Array<{shape: Object, box: number[], bits?: Object}>, waiting: boolean}} the shapes and their
 *   boxes `[x, y, w, h]`; `waiting` is true when a selected mask has no pixels yet (nothing moves then).
 */
function movingShapes(s, shapes, ids) {
  const moving = [];
  let waiting = false;
  for (const shape of shapes) {
    if (!ids.has(shape.id)) {
      continue;
    }
    if (shape.kind === "polygon") {
      moving.push({ shape, box: ringBounds(ringsOf(shape).flat()) });
    } else if (shape.kind === "mask") {
      const bits = maskBits(s, shape);
      waiting ||= !bits;
      if (bits) {
        moving.push({ shape, bits, box: bitsExtent(bits).bbox });
      }
    }
  }
  return { moving, waiting };
}

/**
 * Keep one offset of the selection inside the image: the box around every moving shape stays on it. With a mask the
 * offset is whole cells of its grid, so the mask and the polygons keep their places to each other.
 * @param {Array<{box: number[], bits?: Object}>} moving - the shapes that move.
 * @param {number} dx - relative, to the right.
 * @param {number} dy - relative, down.
 * @returns {number[]} `[dx, dy]` kept on the image.
 */
function groupOffset(moving, dx, dy) {
  const left = Math.min(...moving.map(({ box }) => box[0]));
  const top = Math.min(...moving.map(({ box }) => box[1]));
  const right = Math.max(...moving.map(({ box }) => box[0] + box[2]));
  const bottom = Math.max(...moving.map(({ box }) => box[1] + box[3]));
  const sx = Math.min(1 - right, Math.max(-left, dx));
  const sy = Math.min(1 - bottom, Math.max(-top, dy));
  const grid = moving.find((item) => item.bits)?.bits.grid;
  return grid ? [wholeCells(sx, grid.width) / grid.width, wholeCells(sy, grid.height) / grid.height] : [sx, sy];
}

/**
 * Count the whole cells of a grid in a share of the image, toward zero, so a mask never goes past the edge.
 * @param {number} share - the share of the image (negative: left or up).
 * @param {number} cells - the cells of the grid on that side of the image.
 * @returns {number} the whole cells, with the sign of the share.
 */
function wholeCells(share, cells) {
  return Math.sign(share) * Math.floor(Math.abs(share * cells) + 1e-6);
}

/**
 * Make a nudge of some pixels at least one cell of the grid of a selected mask, so the arrows move it on a large
 * image too (its grid is coarser than the pixels).
 * @param {Object} s - the state of the editor.
 * @param {number} pixels - the pixels of the nudge (negative: left or up).
 * @param {number} size - the pixels of the image on that side.
 * @param {"width"|"height"} side - the side of the grid.
 * @returns {number} the nudge, relative.
 */
function nudgeShare(s, pixels, size, side) {
  const mask = s.shapes.find((shape) => s.group.has(shape.id) && shape.kind === "mask");
  const cells = mask ? maskBits(s, mask)?.grid[side] : undefined;
  const share = pixels / size;
  return cells && pixels !== 0 ? Math.sign(share) * Math.max(Math.abs(share), 1 / cells) : share;
}

/**
 * Move every selected shape by one offset of the image, as a unit: the selection stops at an edge as a whole and
 * the shapes keep their places to each other; masks move by whole cells of their grid.
 * @param {Object} s - the state of the editor (`layer`, `maskUrl`).
 * @param {Object[]} shapes - the shapes.
 * @param {Set<string>} ids - the selected ids.
 * @param {number} dx - relative, to the right.
 * @param {number} dy - relative, down.
 * @returns {Object[]} the new list (the same list when nothing can move).
 */
export function movedGroup(s, shapes, ids, dx, dy) {
  const { moving, waiting } = movingShapes(s, shapes, ids);
  if (moving.length === 0 || waiting) {
    return shapes;
  }
  const [sx, sy] = groupOffset(moving, dx, dy);
  const placed = new Map();
  for (const { shape, bits } of moving) {
    if (bits) {
      const next = shiftBits(bits, Math.round(sx * bits.grid.width), Math.round(sy * bits.grid.height));
      placed.set(shape.id, { ...shape, bits: next, ...bitsExtent(next) });
    } else {
      placed.set(shape.id, withRings(shape, moveRings(ringsOf(shape), sx, sy)));
    }
  }
  return shapes.map((shape) => placed.get(shape.id) ?? shape);
}

/**
 * Tell whether a move can take some of the selected shapes: a polygon, or a mask.
 * @param {Object[]} shapes - the shapes.
 * @param {Set<string>} ids - the selected ids.
 * @returns {boolean} true when one of them can move.
 */
export function canMove(shapes, ids) {
  return shapes.some((shape) => ids.has(shape.id) && (shape.kind === "polygon" || shape.kind === "mask"));
}

/**
 * Nudge every selected shape (the arrow keys with several selected, or with one mask), as one change.
 * @param {Object} s - the state of the editor.
 * @param {number} dx - pixels to the right.
 * @param {number} dy - pixels down.
 * @returns {boolean} true when the keys were taken (a shape could move).
 */
export function nudgeGroup(s, dx, dy) {
  if (!canMove(s.shapes, s.group)) {
    return false;
  }
  const sx = nudgeShare(s, dx, s.size.width, "width");
  const next = movedGroup(s, s.shapes, s.group, sx, nudgeShare(s, dy, s.size.height, "height"));
  if (next !== s.shapes) {
    commit(s, next, "move", true);
  }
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
