/**
 * Pure helpers of the polygon editor: SVG elements, the keys of vertices, the order shapes are drawn in and what a click
 * does to the polygon being drawn.
 * @module components/shapes/polygon-helpers
 */

import { SVG } from "./polygon-config.js";
import { MIN_POINTS, shapeArea } from "./polygon-geometry.js";

/**
 * Make an SVG element.
 * @param {string} name - the tag.
 * @param {Object<string, string|number>} [attributes] - its attributes.
 * @returns {SVGElement} the element.
 */
export function svg(name, attributes = {}) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) {
    node.setAttribute(key, String(value));
  }
  return node;
}

/**
 * Give the key of a vertex of a polygon.
 * @param {number} ring - the ring (0 is the outer one).
 * @param {number} index - the vertex.
 * @returns {string} for example `0:3`.
 */
export function vertexKey(ring, index) {
  return `${ring}:${index}`;
}

/**
 * Read a vertex key.
 * @param {string} key - for example `0:3`.
 * @returns {number[]} `[ring, index]`.
 */
export function readVertexKey(key) {
  return key.split(":").map(Number);
}

/**
 * Give the order in which shapes are drawn: the largest first, so a smaller shape lies on top of the one around it.
 * @param {Object[]} items - the shapes.
 * @returns {Object[]} the same shapes, largest first (a tie keeps the order given).
 */
export function shapeDrawOrder(items) {
  return items
    .map((item, order) => ({ item, order }))
    .sort((a, b) => shapeArea(b.item) - shapeArea(a.item) || a.order - b.order)
    .map(({ item }) => item);
}

/**
 * Tell what a click with the polygon tool does to the polygon being drawn.
 * @param {Object} state - what the click meets.
 * @param {number} state.count - the vertices drawn so far.
 * @param {boolean} state.onFirst - the click is on the first vertex.
 * @param {boolean} state.double - the click is the second one of a double click.
 * @returns {"close"|"short"|"add"} close the polygon, say that it needs three points, or add a vertex.
 */
export function polygonClick({ count, onFirst, double }) {
  if (onFirst || double) {
    return count >= MIN_POINTS ? "close" : onFirst ? "short" : "add";
  }
  return "add";
}
