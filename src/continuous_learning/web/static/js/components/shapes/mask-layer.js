/**
 * The canvas layer of the masks (issue #226, design of issue #203 section 1): every mask is drawn in its class colour
 * on a canvas below the SVG of the polygons, never into the picture itself. The canvas is the working grid of the
 * image (`workSize` in `mask-pixels.js`), stretched to the picture, so zoom and pan move it with the image.
 *
 * It also reads the pixels of the stored masks (their 1-bit PNG) into bits, keeps the coloured picture of each mask
 * while it is on screen, and writes the PNG of a mask at the size of the image for a save.
 * @module components/shapes/mask-layer
 */

import { el } from "../../shell/dom.js";
import { bitsFrom, fullResolution, unpack, valuesOf, workSize } from "./mask-pixels.js";

/** How many stored masks keep their pixels in memory (those of the images seen last). */
const KEPT_MASKS = 200;
/** An opaque black pixel and an opaque white one, as one 32-bit word of image data (any byte order). */
const BLACK = new Uint32Array(new Uint8ClampedArray([0, 0, 0, 255]).buffer)[0];
const WHITE = 0xffffffff;

/**
 * Turn a CSS colour `#rrggbb` into its three channels.
 * @param {string} color - the colour.
 * @returns {number[]} `[r, g, b]`, grey when the colour cannot be read.
 */
export function channels(color) {
  const found = /^#?([0-9a-f]{6})$/i.exec(String(color).trim());
  if (!found) {
    return [128, 128, 128];
  }
  const value = Number.parseInt(found[1], 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

/**
 * Read a blob as base64 (the PNG of a save).
 * @param {Blob} blob - the file.
 * @returns {Promise<string>} its bytes in base64, without the `data:` prefix.
 */
function base64Of(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.addEventListener("load", () => resolve(String(reader.result).split(",", 2)[1] ?? ""));
    reader.addEventListener("error", () => reject(reader.error));
    reader.readAsDataURL(blob);
  });
}

/** The width of the outline of a mask on screen, in screen pixels (about 1.5, like the line of a polygon). */
const EDGE_SCREEN_PX = 1.5;

/**
 * Give the width of the outline of a mask in pixels of the grid, so it is about the same on screen at any zoom of a big image.
 * @param {number} gridWidth - the width of the working grid, in pixels.
 * @param {number} screenWidth - the width of the layer on screen, in pixels (0 before it has a size).
 * @returns {number} a whole number of grid pixels, at least 1.
 */
export function edgeWidth(gridWidth, screenWidth) {
  return Math.max(1, Math.round((gridWidth / Math.max(1, screenWidth)) * EDGE_SCREEN_PX));
}

/**
 * Tell whether a set pixel is on the edge of its mask: a pixel `thick` steps away (up, down, left or right) is
 * outside the mask or outside its box.
 * @param {Uint8Array} values - one byte per pixel of the box of the mask (0 or not), row by row.
 * @param {number} width - the width of the box.
 * @param {number} height - the height of the box.
 * @param {number} column - the column of the pixel.
 * @param {number} row - the row of the pixel.
 * @param {number} thick - how far to look, in pixels.
 * @returns {boolean} true on the edge.
 */
export function onEdge(values, width, height, column, row, thick) {
  const left = column - thick;
  const right = column + thick;
  const up = row - thick;
  const down = row + thick;
  return left < 0 || right >= width || up < 0 || down >= height
    || !values[row * width + left] || !values[row * width + right] || !values[up * width + column] || !values[down * width + column];
}

/**
 * Give a canvas the size of a grid, cleared.
 * @param {HTMLCanvasElement} canvas - the canvas.
 * @param {Object} grid - the grid.
 */
function fit(canvas, grid) {
  canvas.width = grid.width;
  canvas.height = grid.height;
}

/**
 * Paint a picture of a mask: the colour on the pixels a test keeps, transparent elsewhere.
 * @param {Object} bits - the bits.
 * @param {string} color - the class colour.
 * @param {Function} keep - tells, from `(values, column, row)`, whether a set pixel is painted.
 * @returns {HTMLCanvasElement} the picture, the size of the box of the mask.
 */
function picture(bits, color, keep) {
  const found = document.createElement("canvas");
  found.width = bits.w;
  found.height = bits.h;
  const context = found.getContext("2d");
  const image = context.createImageData(bits.w, bits.h);
  const word = new Uint32Array(new Uint8ClampedArray([...channels(color), 255]).buffer)[0];
  const pixels = new Uint32Array(image.data.buffer);
  const values = unpack(bits);
  for (let row = 0; row < bits.h; row += 1) {
    for (let column = 0; column < bits.w; column += 1) {
      const index = row * bits.w + column;
      if (values[index] && keep(values, column, row)) {
        pixels[index] = word;
      }
    }
  }
  context.putImageData(image, 0, 0);
  return found;
}

/**
 * Give the coloured picture of a mask (the size of its box), made once while it is on screen.
 * @param {Object} s - the state of the layer.
 * @param {Object} bits - the bits.
 * @param {string} color - the class colour.
 * @returns {HTMLCanvasElement} the picture: the colour where set, transparent elsewhere.
 */
function tinted(s, bits, color) {
  const key = `${bits.key}|${color}`;
  if (!s.tints.has(key)) {
    s.tints.set(key, picture(bits, color, () => true));
  }
  return s.tints.get(key);
}

/**
 * Give the outline of a mask: its edge pixels, `thick` pixels wide, made once while it is on screen.
 * @param {Object} s - the state of the layer.
 * @param {Object} bits - the bits.
 * @param {string} color - the class colour.
 * @param {number} thick - the width of the line in pixels of the grid.
 * @returns {HTMLCanvasElement} the picture: the colour on the edge, transparent elsewhere.
 */
function outlined(s, bits, color, thick) {
  const key = `edge${thick}|${bits.key}|${color}`;
  if (!s.tints.has(key)) {
    s.tints.set(key, picture(bits, color, (values, column, row) => onEdge(values, bits.w, bits.h, column, row, thick)));
  }
  return s.tints.get(key);
}

/**
 * Read the PNG of a stored mask into bits on the grid.
 * @param {string} url - its address.
 * @param {Object} on - the grid of its image.
 * @returns {Promise<Object|null>} the bits, or null when it cannot be read or is empty.
 */
async function read(url, on) {
  const image = new Image();
  image.decoding = "async";
  image.src = url;
  try {
    await image.decode();
  } catch {
    return null;
  }
  const canvas = document.createElement("canvas");
  canvas.width = on.width;
  canvas.height = on.height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.imageSmoothingEnabled = false;
  context.drawImage(image, 0, 0, on.width, on.height);
  const values = valuesOf(context.getImageData(0, 0, on.width, on.height).data, 0);
  return bitsFrom(values, { x: 0, y: 0, w: on.width, h: on.height }, on);
}

/**
 * Give the layer the size of the image: the grid changes and every kept picture is dropped.
 * @param {Object} s - the state of the layer.
 * @param {number} width - the width of the image, pixels.
 * @param {number} height - the height of the image, pixels.
 */
function setImage(s, width, height) {
  s.grid = workSize(width, height);
  fit(s.element, s.grid);
  fit(s.stroke, s.grid);
  s.tints = new Map();
}

/**
 * Draw the masks, in order, each in its colour at its opacity; pictures of masks no longer drawn are let go.
 * @param {Object} s - the state of the layer.
 * @param {Array<{bits: Object, color: string, alpha: number, edge?: number}>} items - what to draw (`edge` is the
 *   opacity of its outline, 0 or missing for none).
 */
function render(s, items) {
  const context = s.element.getContext("2d");
  context.clearRect(0, 0, s.element.width, s.element.height);
  const kept = new Set();
  const thick = edgeWidth(s.grid.width, s.element.getBoundingClientRect().width);
  for (const item of items) {
    kept.add(`${item.bits.key}|${item.color}`);
    context.globalAlpha = Math.max(0, Math.min(1, item.alpha));
    context.drawImage(tinted(s, item.bits, item.color), item.bits.x, item.bits.y);
    if (item.edge > 0) {
      kept.add(`edge${thick}|${item.bits.key}|${item.color}`);
      context.globalAlpha = Math.min(1, item.edge);  // a thin line, so a mask reads as present as a polygon does
      context.drawImage(outlined(s, item.bits, item.color, thick), item.bits.x, item.bits.y);
    }
  }
  context.globalAlpha = 1;
  for (const key of [...s.tints.keys()]) {
    if (!kept.has(key)) {
      s.tints.delete(key);
    }
  }
}

/**
 * Keep the pixels a reading gave, unless a newer reading of the same file took its place.
 * @param {Object} s - the state of the layer.
 * @param {string} key - the address and the file.
 * @param {Promise} reading - the reading.
 * @param {Object|null} bits - what it gave.
 * @param {Function} done - called when the pixels are in.
 * @returns {Object|null} the bits.
 */
function loaded(s, key, reading, bits, done) {
  if (s.pixels.get(key) === reading) {
    s.pixels.set(key, bits);
    done();
  }
  return bits;
}

/**
 * Start reading the pixels of a stored mask of the image on screen (once per file).
 * @param {Object} s - the state of the layer.
 * @param {Object} item - the mask (`png`, the stored file).
 * @param {string} url - the address of its PNG.
 * @param {Function} done - called when the pixels are in.
 */
function load(s, item, url, done) {
  const key = `${url}|${item.png ?? ""}`;
  if (s.pixels.has(key)) {
    return;
  }
  const reading = read(url, s.grid).then((bits) => loaded(s, key, reading, bits, done));
  s.pixels.set(key, reading);
  while (s.pixels.size > KEPT_MASKS) {
    s.pixels.delete(s.pixels.keys().next().value);
  }
}

/**
 * Give the pixels of a mask: its own bits, or those read from its stored PNG.
 * @param {Object} s - the state of the layer.
 * @param {Object} item - the mask.
 * @param {string} url - the address of its PNG.
 * @returns {Object|null|undefined} the bits; undefined while they are not read yet.
 */
function stored(s, item, url) {
  if (item.bits) {
    return item.bits;
  }
  const found = s.pixels.get(`${url}|${item.png ?? ""}`);
  return found instanceof Promise ? undefined : found;
}

/**
 * Wait for the pixels of a mask (a save needs them).
 * @param {Object} s - the state of the layer.
 * @param {Object} item - the mask.
 * @param {string} url - the address of its PNG.
 * @returns {Promise<Object|null>} the bits, or null when they cannot be had.
 */
async function pixelsOf(s, item, url) {
  if (item.bits) {
    return item.bits;
  }
  return (await s.pixels.get(`${url}|${item.png ?? ""}`)) ?? null;
}

/**
 * Write the PNG of a mask at the size of the image: white where set, black elsewhere.
 * @param {Object} bits - the bits.
 * @returns {Promise<string>} the PNG in base64.
 */
async function encode(bits) {
  const { width, height } = bits.grid.image;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  const image = context.createImageData(width, height);
  // one 32-bit word per pixel (RGBA in memory order): opaque black everywhere, opaque white where set
  const pixels = new Uint32Array(image.data.buffer);
  pixels.fill(BLACK);
  if (bits.grid.width === width && bits.grid.height === height) {
    const own = unpack(bits);  // the grid is the image: only the box of the mask is written
    for (let row = 0; row < bits.h; row += 1) {
      const start = (bits.y + row) * width + bits.x;
      for (let column = 0; column < bits.w; column += 1) {
        if (own[row * bits.w + column]) {
          pixels[start + column] = WHITE;
        }
      }
    }
  } else {
    const values = fullResolution(bits);
    for (let index = 0; index < values.length; index += 1) {
      if (values[index]) {
        pixels[index] = WHITE;
      }
    }
  }
  context.putImageData(image, 0, 0);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  return base64Of(blob);
}

/**
 * Create the layer.
 * @param {Object} options - where it lives.
 * @param {HTMLElement} options.host - the surface of the shapes (the layer goes first, under the SVG).
 * @returns {Object} the layer: `element`, `stroke` (the canvas of the stroke being painted, above the masks),
 *   `setImage`, `grid`, `decode`, `render`, `tinted`, `load`, `stored`, `pixelsOf` and `encode`. `decode(url)` reads
 *   a PNG (a candidate of click-to-segment, as a `data:` address) into bits on the grid of the image now.
 */
export function createMaskLayer({ host }) {
  const s = {
    element: el("canvas", { class: "mask-layer", "aria-hidden": "true" }),
    stroke: el("canvas", { class: "mask-stroke", "aria-hidden": "true" }),
    grid: workSize(1, 1),
    /** The coloured picture of each mask on screen, by `bits key|colour`. */
    tints: new Map(),
    /** The pixels of the stored masks, by `address|png` (so a save of an image left a moment ago still finds them):
     * a promise while the PNG is read, then bits (or null). The oldest go past `KEPT_MASKS`. */
    pixels: new Map(),
  };
  host.prepend(s.element, s.stroke);
  return {
    element: s.element,
    stroke: s.stroke,
    setImage: (width, height) => setImage(s, width, height),
    grid: () => s.grid,
    decode: (url) => read(url, s.grid),
    render: (items) => render(s, items),
    tinted: (bits, color) => tinted(s, bits, color),
    load: (item, url, done) => load(s, item, url, done),
    stored: (item, url) => stored(s, item, url),
    pixelsOf: (item, url) => pixelsOf(s, item, url),
    encode,
  };
}
