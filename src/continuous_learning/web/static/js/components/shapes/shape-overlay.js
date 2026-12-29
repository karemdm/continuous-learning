/**
 * How the objects of an image are drawn read-only on the canvas of the image viewer of Data (`label-overlay.js`):
 * every object in its class colour, a box with its outline, a polygon with the fill
 * of the Label screen (`--fill-region`), its outline and its holes cut out, a mask from the pixels of its stored PNG.
 * A suggestion of a model has a dashed line, never a solid one, as on the thumbnails of the grid: a suggested
 * polygon keeps its fill, a suggested box has none. The dash says the level, as on the Label screen: long for
 * Likely, even for Uncertain, dotted for Don't know. Nothing here changes a label.
 * @module components/shapes/shape-overlay
 */

import { el } from "../../shell/dom.js";
import { channels } from "./mask-layer.js";

/** The longest side of the canvas, in pixels (a large photo is drawn smaller, the browser stretches it back). */
const LONGEST = 1600;
/** How much of the class colour a filled shape shows (the Label screen's `--fill-region`). */
const FILL = 0.35;
/** The width of a polygon outline, in canvas pixels. */
const OUTLINE = 2;
/** The width of a box outline, in canvas pixels (a box has no fill, so its line is a little heavier). */
const BOX_OUTLINE = 3;
/** The light halo around a box outline, so it reads on any pixel (`--halo-outer`). */
const HALO = "rgb(255 255 255 / 0.9)";
/** The dashes of the outline of a suggestion by its level, in canvas pixels (a label has a solid line). */
export const SUGGESTION_DASHES = { likely: [12, 5], uncertain: [5, 5], dont_know: [1, 6] };

/**
 * Set the line of an outline: solid for a label, dashed by the level for a suggestion (round dots for Don't know).
 * @param {CanvasRenderingContext2D} context - the canvas context.
 * @param {string|boolean} suggested - false for a label; the level of a suggestion, or true when it has none.
 */
function setDash(context, suggested) {
  const dash = suggested ? (SUGGESTION_DASHES[suggested] ?? SUGGESTION_DASHES.likely) : [];
  context.setLineDash(dash);
  context.lineCap = suggested === "dont_know" ? "round" : "butt";
}

/**
 * Give the size of the canvas for an image.
 * @param {number} width - the width of the image in pixels.
 * @param {number} height - the height of the image in pixels.
 * @returns {{width: number, height: number}} the same ratio, the longest side at most `LONGEST`.
 */
export function overlaySize(width, height) {
  const scale = Math.min(1, LONGEST / Math.max(width, height, 1));
  return { width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)) };
}

/**
 * Trace the rings of a polygon (the outer one and its holes) on a path.
 * @param {CanvasRenderingContext2D} context - the canvas context.
 * @param {{points: number[][], holes?: number[][][]}} shape - the polygon, in coordinates relative to the image.
 * @param {{width: number, height: number}} size - the size of the canvas.
 */
function tracePolygon(context, shape, size) {
  for (const ring of [shape.points, ...(shape.holes ?? [])]) {
    ring.forEach(([x, y], index) => (index === 0 ? context.moveTo(x * size.width, y * size.height) : context.lineTo(x * size.width, y * size.height)));
    context.closePath();
  }
}

/**
 * Draw one polygon: the fill with its holes cut out (even-odd) and the outline, dashed for a suggestion.
 * @param {CanvasRenderingContext2D} context - the canvas context.
 * @param {Object} shape - the polygon.
 * @param {string} color - the class colour.
 * @param {{width: number, height: number}} size - the size of the canvas.
 * @param {string|boolean} [suggested] - false for a label; the level of a suggestion of a model (or true).
 */
export function drawPolygon(context, shape, color, size, suggested = false) {
  context.beginPath();
  tracePolygon(context, shape, size);
  context.globalAlpha = FILL;
  context.fillStyle = color;
  context.fill("evenodd");
  context.globalAlpha = 1;
  setDash(context, suggested);
  context.lineWidth = OUTLINE;
  context.strokeStyle = color;
  context.stroke();
}

/**
 * Draw a loaded mask on a canvas and tint it in the class colour.
 * @param {HTMLImageElement} picture - the loaded PNG of the mask.
 * @param {string} color - the class colour.
 * @param {{width: number, height: number}} size - the size of the canvas.
 * @returns {HTMLCanvasElement} the tinted layer.
 */
function tintLayer(picture, color, size) {
  const layer = el("canvas", { width: String(size.width), height: String(size.height) });
  const context = layer.getContext("2d", { willReadFrequently: true });
  context.drawImage(picture, 0, 0, size.width, size.height);
  const pixels = context.getImageData(0, 0, size.width, size.height);
  const [red, green, blue] = channels(color);
  for (let at = 0; at < pixels.data.length; at += 4) {
    const set = pixels.data[at] > 127;
    pixels.data[at] = red;
    pixels.data[at + 1] = green;
    pixels.data[at + 2] = blue;
    pixels.data[at + 3] = set ? Math.round(FILL * 255) : 0;
  }
  context.putImageData(pixels, 0, 0);
  return layer;
}

/**
 * Read the PNG of a mask and tint it in the class colour.
 * @param {string} url - the address of the PNG (a pixel is set when it is not black).
 * @param {string} color - the class colour.
 * @param {{width: number, height: number}} size - the size of the canvas.
 * @returns {Promise<HTMLCanvasElement|null>} the tinted layer, or null when the PNG cannot be read.
 */
export function tintedMask(url, color, size) {
  return new Promise((resolve) => {
    const picture = new Image();
    picture.addEventListener("load", () => resolve(tintLayer(picture, color, size)));
    picture.addEventListener("error", () => resolve(null));
    picture.src = url;
  });
}

/**
 * Give the rectangle of a box on the canvas.
 * @param {number[]} bbox - the box `[x, y, width, height]`, relative to the image.
 * @param {{width: number, height: number}} size - the size of the canvas.
 * @returns {{x: number, y: number, width: number, height: number}} the rectangle, in canvas pixels.
 */
export function boxRect(bbox, size) {
  const [x, y, width, height] = bbox;
  return { x: x * size.width, y: y * size.height, width: width * size.width, height: height * size.height };
}

/**
 * Draw the outline of one box in its class colour over a light halo (its class name is a plate of the overlay,
 * `label-overlay.js`): solid for a label, dashed for a suggestion of a model (the picture shows between the
 * dashes, as on the thumbnails of the grid).
 * @param {CanvasRenderingContext2D} context - the canvas context.
 * @param {{bbox: number[]}} box - the box (the box around a mask too).
 * @param {string} color - the class colour.
 * @param {{width: number, height: number}} size - the size of the canvas.
 * @param {string|boolean} [suggested] - false for a label; the level of a suggestion of a model (or true).
 */
export function drawBox(context, box, color, size, suggested = false) {
  const rect = boxRect(box.bbox, size);
  setDash(context, suggested);
  context.lineWidth = BOX_OUTLINE + 2;
  context.strokeStyle = HALO;
  context.strokeRect(rect.x, rect.y, rect.width, rect.height);
  context.lineWidth = BOX_OUTLINE;
  context.strokeStyle = color;
  context.strokeRect(rect.x, rect.y, rect.width, rect.height);
}
