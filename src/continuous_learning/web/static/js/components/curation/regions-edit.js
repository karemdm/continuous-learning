/**
 * Reshaping a saved region on the map: the handles of its outline, how a handle moves a box or a lasso, and the
 * shape to save. A box keeps its rectangle (two corners); a lasso keeps up to a few dozen points.
 * @module components/curation/regions-edit
 */

import { boxPolygon, convexHull, simplify } from "./map-geometry.js";
import { outlineOf } from "./map-render.js";

/**
 * Start editing a region: its outline becomes a polygon with a handle on each corner.
 * @param {Object} region - the region.
 * @param {Object} m - the map state.
 * @returns {{regionId: string, kind: string, polygon: Array<[number, number]>}} the editing state.
 */
export function startEditing(region, m) {
  const outline = outlineOf(region, m);
  const asBox = region.fresh && region.shape.kind === "box" && outline.length === 4;
  const polygon = (asBox ? outline : simplify(outline)).map(([x, y]) => [x, y]);  // a copy: the saved outline stays as it is
  return { regionId: region.id, kind: asBox ? "box" : "lasso", polygon };
}

/**
 * Move one handle of the region being edited.
 * @param {{kind: string, polygon: Array<[number, number]>}} editing - the editing state (changed in place).
 * @param {number} index - the handle.
 * @param {[number, number]} world - where it is now, in map units.
 */
export function moveHandle(editing, index, world) {
  if (editing.kind !== "box") {
    editing.polygon[index] = world;
    return;
  }
  const [a, , b] = editing.polygon;
  const corners = { 0: [world, b], 2: [a, world], 1: [[a[0], world[1]], [world[0], b[1]]], 3: [[world[0], a[1]], [b[0], world[1]]] };
  const [first, second] = corners[index];
  editing.polygon = boxPolygon(first, second);
}

/**
 * Give the shape to save for the region being edited.
 * @param {{kind: string, polygon: Array<[number, number]>}} editing - the editing state.
 * @returns {{kind: string, points: Array<[number, number]>}} the shape.
 */
export function shapeOfEditing(editing) {
  if (editing.kind === "box") {
    return { kind: "box", points: [editing.polygon[0], editing.polygon[2]] };
  }
  return { kind: "lasso", points: simplify(editing.polygon) };
}

/**
 * Give the hull shape of some images of the map (a region redrawn on the new layout).
 * @param {Object} m - the map state.
 * @param {string[]} ids - the images.
 * @returns {{kind: string, points: Array<[number, number]>}} the hull.
 */
export function hullShape(m, ids) {
  const held = new Set(ids);
  const inside = [];
  m.data.ids.forEach((id, index) => held.has(id) && inside.push([m.data.x[index], m.data.y[index]]));
  return { kind: "hull", points: convexHull(inside) };
}
