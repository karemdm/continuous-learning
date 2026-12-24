/**
 * What the polygon editor asks of its state: the size on screen, a pointer position in the image, the selected polygon,
 * the shapes that can be seen, the HUD message and the description of a shape.
 * @module components/shapes/polygon-query
 */

import { toImage as imagePoint } from "../../shell/dom.js";
import { boxPixels, boxSizeText } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { TOUCH_HIT_PX } from "../boxes/box-editor.js";
import { sourceOfShape } from "./shape-words.js";
import { pieceCount } from "./mask-pieces.js";
import { bitsHas } from "./mask-pixels.js";
import { COARSE, MESSAGE_MS, VERTEX_REACH_PX } from "./polygon-config.js";
import { insideShape } from "./polygon-geometry.js";
import { paintHud } from "./polygon-view.js";

/**
 * Give the size of the image on screen (zoom included).
 * @param {Object} s - the state of the editor.
 * @returns {{width: number, height: number}} pixels.
 */
export function scale(s) {
  const rect = s.surface.getBoundingClientRect();
  return { width: Math.max(1, rect.width), height: Math.max(1, rect.height) };
}

/**
 * Tell whether a finger is the pointer (bigger reach for vertices, edges and snapping).
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true on a coarse pointer or a phone screen.
 */
export function coarse(s) {
  return window.matchMedia(COARSE).matches;
}

/**
 * Turn a pointer position into relative image coordinates.
 * @param {Object} s - the state of the editor.
 * @param {PointerEvent|MouseEvent} event - the event.
 * @returns {number[]} `[x, y]` (may be outside 0..1).
 */
export function toImage(s, event) {
  const at = imagePoint(s.surface, event);
  return [at.x, at.y];
}

/**
 * Place an element at a relative point.
 * @param {Object} s - the state of the editor.
 * @param {HTMLElement} node - the element.
 * @param {number[]} point - `[x, y]`.
 */
export function placeAt(s, node, [x, y]) {
  node.style.left = `${x * 100}%`;
  node.style.top = `${y * 100}%`;
}

/**
 * Give the selected shape when it is a polygon.
 * @param {Object} s - the state of the editor.
 * @returns {Object|null} the polygon, or null.
 */
export function selectedPolygon(s) {
  if (s.group.size > 1) {
    return null;  // the vertices belong to one polygon: with several selected none is edited
  }
  const shape = s.shapes.find((item) => item.id === s.selectedId);
  return shape?.kind === "polygon" ? shape : null;
}

/**
 * Give the ids of the selected shapes, in the order of the list.
 * @param {Object} s - the state of the editor.
 * @returns {string[]} the ids (empty when nothing is selected).
 */
export function selectedIds(s) {
  return s.shapes.filter((shape) => s.group.has(shape.id)).map((shape) => shape.id);
}

/**
 * Give the shapes that can be seen and clicked.
 * @param {Object} s - the state of the editor.
 * @returns {Object[]} the shapes that are not hidden.
 */
export function visible(s) {
  return s.shapes.filter((shape) => !s.hiddenIds.has(shape.id));
}

/**
 * Show a short sentence in the HUD for a moment, and say it.
 * @param {Object} s - the state of the editor.
 * @param {string} key - the text key.
 * @param {Object} [params] - its values.
 */
export function say(s, key, params = {}) {
  s.message = { key, params };
  window.clearTimeout(s.messageTimer);
  s.messageTimer = window.setTimeout(() => { s.message = null; paintHud(s); }, MESSAGE_MS);
  paintHud(s);
  s.announce(t(key, params));
}

/**
 * Take the sentence off the HUD (the drawing it was about has changed); the HUD is painted by the caller.
 * @param {Object} s - the state of the editor.
 */
export function unsay(s) {
  s.message = null;
  window.clearTimeout(s.messageTimer);
}

/**
 * Say what a shape is, for a screen reader, a tooltip and the Shapes list.
 * @param {Object} s - the state of the editor.
 * @param {Object} shape - the polygon or mask.
 * @returns {string} for example "Polygon, class Stain, set by you, 7 points".
 */
export function describe(s, shape) {
  const item = s.classOf(shape.class_id);
  const name = item ? item.name : shape.class_id;
  const source = sourceOfShape(shape.source);
  if (shape.kind === "polygon") {
    return t("ui.shapes.describe.polygon", { name, source, count: shape.points.length });
  }
  return t("ui.shapes.describe.mask", { name, source, ...boxPixels(shape.bbox, s.size) });
}

/**
 * Give the size of a shape for a row of the Shapes list: the box around it, short enough for one line of the panel.
 * @param {Object} s - the state of the editor.
 * @param {Object} shape - the polygon or mask.
 * @returns {string} for example "142 × 96 px", or "142 × 96 px, 2 pieces" for a mask of separate regions.
 */
export function sizeText(s, shape) {
  const size = boxSizeText(shape.bbox, s.size);
  const pieces = shape.kind === "mask" ? pieceCount(s.layer.stored(shape, s.maskUrl(shape.id))) : 0;
  return pieces > 1 ? t("ui.shapes.size.pieces", { count: pieces, size }) : size;
}

/**
 * Give the size of a shape with its number of points, for the tooltip of its row.
 * @param {Object} s - the state of the editor.
 * @param {Object} shape - the polygon or mask.
 * @returns {string} for example "7 points, 142 × 96 px" (a mask: its size only).
 */
export function detailText(s, shape) {
  const box = sizeText(s, shape);
  return shape.kind === "polygon" ? t("ui.shapes.size.polygon", { count: shape.points.length, size: box }) : box;
}

/**
 * Tell whether a point is on a shape: a mask by its pixels once they are read, a polygon by its rings.
 * @param {Object} s - the state of the editor.
 * @param {Object} shape - the shape.
 * @param {{x: number, y: number}} point - the point, relative.
 * @returns {boolean} true when a click there takes the shape.
 */
export function covers(s, shape, point) {
  if (shape.kind === "mask") {
    const bits = s.layer.stored(shape, s.maskUrl(shape.id));
    if (bits) {
      return bitsHas(bits, point.x * bits.grid.width, point.y * bits.grid.height);
    }
  }
  return insideShape(shape, point);
}

/**
 * Give the reach of a vertex: half of its hit area.
 * @param {Object} s - the state of the editor.
 * @returns {number} screen pixels.
 */
export function reach(s) {
  return coarse(s) ? TOUCH_HIT_PX / 2 : VERTEX_REACH_PX;
}
