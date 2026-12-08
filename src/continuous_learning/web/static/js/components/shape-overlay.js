/**
 * The polygons and masks of an image of a segmentation project, drawn read-only over the picture in the lightbox of
 * the Data page: every shape in its class colour at the fill of the Label screen (`--fill-region`), a polygon with its
 * outline and its holes cut out, a mask from the pixels of its stored PNG. Nothing here changes a label.
 * @module components/shape-overlay
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { typePath } from "../shell/types.js";
import { channels } from "./shapes/mask-layer.js";

/** The longest side of the canvas, in pixels (a large photo is drawn smaller, the browser stretches it back). */
const LONGEST = 1600;
/** How much of the class colour a filled shape shows (the Label screen's `--fill-region`). */
const FILL = 0.35;
/** The width of a polygon outline, in canvas pixels. */
const OUTLINE = 2;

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
 * Draw one polygon: the fill with its holes cut out (even-odd) and the outline.
 * @param {CanvasRenderingContext2D} context - the canvas context.
 * @param {Object} shape - the polygon.
 * @param {string} color - the class colour.
 * @param {{width: number, height: number}} size - the size of the canvas.
 */
function drawPolygon(context, shape, color, size) {
  context.beginPath();
  tracePolygon(context, shape, size);
  context.globalAlpha = FILL;
  context.fillStyle = color;
  context.fill("evenodd");
  context.globalAlpha = 1;
  context.lineWidth = OUTLINE;
  context.strokeStyle = color;
  context.stroke();
}

/**
 * Read the PNG of a mask and tint it in the class colour.
 * @param {string} url - the address of the PNG (a pixel is set when it is not black).
 * @param {string} color - the class colour.
 * @param {{width: number, height: number}} size - the size of the canvas.
 * @returns {Promise<HTMLCanvasElement|null>} the tinted layer, or null when the PNG cannot be read.
 */
function tintedMask(url, color, size) {
  return new Promise((resolve) => {
    const picture = new Image();
    picture.addEventListener("load", () => {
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
      resolve(layer);
    });
    picture.addEventListener("error", () => resolve(null));
    picture.src = url;
  });
}

/**
 * Create the overlay of the shapes of one project.
 * @param {Object} options - what it draws.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type (`segmentation`).
 * @param {Function} options.colorOf - gives the colour of a class id (a `#rrggbb` text; grey when unknown).
 * @returns {Object} the overlay: `element` (the canvas to place over the picture) and `show`.
 */
export function createShapeOverlay({ projectId, type, colorOf }) {
  const element = el("canvas", { class: "lightbox-shapes", "aria-hidden": "true" });
  const base = typePath(projectId, type);
  let token = 0;
  return {
    element,
    /**
     * Draw the shapes of an image (nothing while it has none, and nothing when they cannot be read).
     * @param {{id: string, width: number, height: number}} image - the image on screen.
     * @returns {Promise<void>} resolves when they are drawn, or when a newer image replaced this one.
     */
    async show(image) {
      token += 1;
      const mine = token;
      const size = overlaySize(image.width, image.height);
      element.width = size.width;
      element.height = size.height;
      let label;
      try {
        label = await api(`${base}/labels/${encodeURIComponent(image.id)}`, { quiet: true });
      } catch (error) {
        return;
      }
      const layers = await Promise.all((label.objects ?? []).map(async (shape) => {
        const color = colorOf(shape.class);
        return shape.kind === "mask" ? { mask: await tintedMask(`${base}/labels/${encodeURIComponent(image.id)}/masks/${encodeURIComponent(shape.id)}.png`, color, size) } : { shape, color };
      }));
      if (mine !== token) {
        return;
      }
      const context = element.getContext("2d");
      for (const layer of layers) {
        if (layer.mask) {
          context.drawImage(layer.mask, 0, 0);
        } else if (layer.shape) {
          drawPolygon(context, layer.shape, layer.color, size);
        }
      }
    },
  };
}
