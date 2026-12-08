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
 * Create the layer.
 * @param {Object} options - where it lives.
 * @param {HTMLElement} options.host - the surface of the shapes (the layer goes first, under the SVG).
 * @returns {Object} the layer: `element`, `stroke` (the canvas of the stroke being painted, above the masks),
 *   `setImage`, `grid`, `decode`, `render`, `tinted`, `load`, `stored`, `pixelsOf` and `encode`.
 */
export function createMaskLayer({ host }) {
  const element = el("canvas", { class: "mask-layer", "aria-hidden": "true" });
  const stroke = el("canvas", { class: "mask-stroke", "aria-hidden": "true" });
  host.prepend(element, stroke);
  let grid = workSize(1, 1);
  /** The coloured picture of each mask on screen, by `bits key|colour`. */
  let tints = new Map();
  /** The pixels of the stored masks, by `address|png` (so a save of an image left a moment ago still finds them):
   * a promise while the PNG is read, then bits (or null). The oldest go past `KEPT_MASKS`. */
  const pixels = new Map();

  /**
   * Give a canvas the size of the grid, cleared.
   * @param {HTMLCanvasElement} canvas - the canvas.
   */
  function fit(canvas) {
    canvas.width = grid.width;
    canvas.height = grid.height;
  }

  /**
   * Give the coloured picture of a mask (the size of its box), made once while it is on screen.
   * @param {Object} bits - the bits.
   * @param {string} color - the class colour.
   * @returns {HTMLCanvasElement} the picture: the colour where set, transparent elsewhere.
   */
  function tinted(bits, color) {
    const key = `${bits.key}|${color}`;
    let found = tints.get(key);
    if (!found) {
      found = document.createElement("canvas");
      found.width = bits.w;
      found.height = bits.h;
      const context = found.getContext("2d");
      const picture = context.createImageData(bits.w, bits.h);
      const word = new Uint32Array(new Uint8ClampedArray([...channels(color), 255]).buffer)[0];
      const pixels = new Uint32Array(picture.data.buffer);
      const values = unpack(bits);
      for (let index = 0; index < values.length; index += 1) {
        if (values[index]) {
          pixels[index] = word;
        }
      }
      context.putImageData(picture, 0, 0);
      tints.set(key, found);
    }
    return found;
  }

  /**
   * Give the outline of a mask: its edge pixels, `thick` pixels wide, made once while it is on screen.
   * @param {Object} bits - the bits.
   * @param {string} color - the class colour.
   * @param {number} thick - the width of the line in pixels of the grid.
   * @returns {HTMLCanvasElement} the picture: the colour on the edge, transparent elsewhere.
   */
  function outlined(bits, color, thick) {
    const key = `edge${thick}|${bits.key}|${color}`;
    let found = tints.get(key);
    if (!found) {
      found = document.createElement("canvas");
      found.width = bits.w;
      found.height = bits.h;
      const context = found.getContext("2d");
      const picture = context.createImageData(bits.w, bits.h);
      const word = new Uint32Array(new Uint8ClampedArray([...channels(color), 255]).buffer)[0];
      const pixels = new Uint32Array(picture.data.buffer);
      const values = unpack(bits);
      for (let row = 0; row < bits.h; row += 1) {
        for (let column = 0; column < bits.w; column += 1) {
          const index = row * bits.w + column;
          if (values[index] && onEdge(values, bits.w, bits.h, column, row, thick)) {
            pixels[index] = word;
          }
        }
      }
      context.putImageData(picture, 0, 0);
      tints.set(key, found);
    }
    return found;
  }

  /**
   * Read the PNG of a stored mask into bits on the grid.
   * @param {string} url - its address.
   * @param {Object} on - the grid of its image.
   * @returns {Promise<Object|null>} the bits, or null when it cannot be read or is empty.
   */
  async function read(url, on) {
    const picture = new Image();
    picture.decoding = "async";
    picture.src = url;
    try {
      await picture.decode();
    } catch {
      return null;
    }
    const canvas = document.createElement("canvas");
    canvas.width = on.width;
    canvas.height = on.height;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.imageSmoothingEnabled = false;
    context.drawImage(picture, 0, 0, on.width, on.height);
    const values = valuesOf(context.getImageData(0, 0, on.width, on.height).data, 0);
    return bitsFrom(values, { x: 0, y: 0, w: on.width, h: on.height }, on);
  }

  return {
    element,
    stroke,
    /**
     * Give the layer the size of the image: the grid changes and every kept picture is dropped.
     * @param {number} width - the width of the image, pixels.
     * @param {number} height - the height of the image, pixels.
     */
    setImage(width, height) {
      grid = workSize(width, height);
      fit(element);
      fit(stroke);
      tints = new Map();
    },
    grid: () => grid,
    /**
     * Read a PNG (a candidate of click-to-segment, as a `data:` address) into bits on the grid of the image now.
     * @param {string} url - its address.
     * @returns {Promise<Object|null>} the bits, or null when it cannot be read or is empty.
     */
    decode: (url) => read(url, grid),
    /**
     * Draw the masks, in order, each in its colour at its opacity; pictures of masks no longer drawn are let go.
     * @param {Array<{bits: Object, color: string, alpha: number, edge?: number}>} items - what to draw (`edge` is the
     *   opacity of its outline, 0 or missing for none).
     */
    render(items) {
      const context = element.getContext("2d");
      context.clearRect(0, 0, element.width, element.height);
      const kept = new Set();
      const thick = edgeWidth(grid.width, element.getBoundingClientRect().width);
      for (const item of items) {
        kept.add(`${item.bits.key}|${item.color}`);
        context.globalAlpha = Math.max(0, Math.min(1, item.alpha));
        context.drawImage(tinted(item.bits, item.color), item.bits.x, item.bits.y);
        if (item.edge > 0) {
          kept.add(`edge${thick}|${item.bits.key}|${item.color}`);
          context.globalAlpha = Math.min(1, item.edge);  // a thin line, so a mask reads as present as a polygon does
          context.drawImage(outlined(item.bits, item.color, thick), item.bits.x, item.bits.y);
        }
      }
      context.globalAlpha = 1;
      for (const key of [...tints.keys()]) {
        if (!kept.has(key)) {
          tints.delete(key);
        }
      }
    },
    tinted,
    /**
     * Start reading the pixels of a stored mask of the image on screen (once per file).
     * @param {Object} item - the mask (`png`, the stored file).
     * @param {string} url - the address of its PNG.
     * @param {Function} done - called when the pixels are in.
     */
    load(item, url, done) {
      const key = `${url}|${item.png ?? ""}`;
      if (pixels.has(key)) {
        return;
      }
      const reading = read(url, grid).then((bits) => {
        if (pixels.get(key) === reading) {
          pixels.set(key, bits);
          done();
        }
        return bits;
      });
      pixels.set(key, reading);
      while (pixels.size > KEPT_MASKS) {
        pixels.delete(pixels.keys().next().value);
      }
    },
    /**
     * Give the pixels of a mask: its own bits, or those read from its stored PNG.
     * @param {Object} item - the mask.
     * @param {string} url - the address of its PNG.
     * @returns {Object|null|undefined} the bits; undefined while they are not read yet.
     */
    stored(item, url) {
      if (item.bits) {
        return item.bits;
      }
      const found = pixels.get(`${url}|${item.png ?? ""}`);
      return found instanceof Promise ? undefined : found;
    },
    /**
     * Wait for the pixels of a mask (a save needs them).
     * @param {Object} item - the mask.
     * @param {string} url - the address of its PNG.
     * @returns {Promise<Object|null>} the bits, or null when they cannot be had.
     */
    async pixelsOf(item, url) {
      if (item.bits) {
        return item.bits;
      }
      return (await pixels.get(`${url}|${item.png ?? ""}`)) ?? null;
    },
    /**
     * Write the PNG of a mask at the size of the image: white where set, black elsewhere.
     * @param {Object} bits - the bits.
     * @returns {Promise<string>} the PNG in base64.
     */
    async encode(bits) {
      const { width, height } = bits.grid.image;
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext("2d");
      const picture = context.createImageData(width, height);
      // one 32-bit word per pixel (RGBA in memory order): opaque black everywhere, opaque white where set
      const pixels = new Uint32Array(picture.data.buffer);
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
      context.putImageData(picture, 0, 0);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
      return base64Of(blob);
    },
  };
}
